"""Load Qwen once, then generate in a worker so the local API stays responsive.

Only this module knows about Transformers. Browser and API code do not need to
change when a compatible model adapter is added later.
"""

from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from queue import Queue
import threading
import time

from app.prompts import SYSTEM_PROMPT, SYSTEM_PROMPT_VERSION
from app.scope import SCOPE_LABELS, SCOPE_PROMPT_VERSION, SCOPE_REFUSAL, constrained_scope_tokens, medical_answer_messages, resolve_scope_label, scope_messages, scope_recheck_parts
from app.settings import Settings, configure_offline_environment

logger = logging.getLogger(__name__)


class BusyError(Exception):
    pass


class ModelUnavailableError(Exception):
    pass


@dataclass
class Generation:
    request_id: str
    events: Queue = field(default_factory=Queue)
    cancel: threading.Event = field(default_factory=threading.Event)
    done: threading.Event = field(default_factory=threading.Event)


class ModelHarness:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._active = None
        self._model = None
        self._tokenizer = None
        self._state = "not_loaded"
        self._detail = "Model loads when you send the first message."
        self._revision = "local-unrecorded"
        self._load_seconds = None

    @property
    def model_id(self):
        """'fine-tuned' when the model folder's manifest says the project fine-tuned it."""
        manifest = self.settings.model_path / "chatemt-model.json"
        try:
            fine_tuned = json.loads(manifest.read_text(encoding="utf-8")).get("project_fine_tuned")
        except (OSError, ValueError):
            fine_tuned = False
        return "fine-tuned" if fine_tuned else "baseline"

    def available(self):
        path = self.settings.model_path
        return (path / "config.json").is_file() and any(path.glob("*.safetensors"))

    def status(self):
        with self._lock:
            state, detail = self._state, self._detail
            if not self.available():
                state = "unavailable"
                detail = "Model files are missing. Run setup.ps1 to download Qwen first."
            return {
                "state": state,
                "detail": detail,
                "model_id": self.model_id,
                "device": self.settings.device,
                "loaded": self._model is not None,
                "active_request_id": self._active.request_id if self._active else None,
                "max_context_tokens": self.settings.max_context_tokens,
                "max_new_tokens": self.settings.max_new_tokens,
                "system_prompt_version": SYSTEM_PROMPT_VERSION,
                "scope_prompt_version": SCOPE_PROMPT_VERSION,
            }

    def start(self, request_id, messages):
        with self._lock:
            if self._active is not None:
                raise BusyError("A response is still running. Stop it or wait before sending another.")
            if not self.available():
                raise ModelUnavailableError("Qwen files are missing. Run setup.ps1, then restart ChatEMT.")
            generation = Generation(request_id)
            self._active = generation
            self._state = "generating" if self._model is not None else "loading"
            self._detail = "Generating response..." if self._model is not None else "Loading Qwen into GPU memory..."
            threading.Thread(
                target=self._run,
                args=(generation, messages),
                name=f"qwen-{request_id[:8]}",
                daemon=True,
            ).start()
            return generation

    def cancel(self, request_id):
        with self._lock:
            if self._active and self._active.request_id == request_id:
                self._active.cancel.set()
                self._detail = "Stopping generation..."
                return True
            return False

    def shutdown(self):
        with self._lock:
            active = self._active
        if active:
            active.cancel.set()
            active.done.wait(timeout=10)

    def _load(self):
        if self._model is not None:
            return
        configure_offline_environment()
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.settings.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Re-run setup.ps1 with the NVIDIA CUDA PyTorch build.")
        start = time.perf_counter()
        path = str(self.settings.model_path)
        tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
        dtype = torch.bfloat16 if self.settings.device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            path,
            dtype=dtype,
            device_map={"": self.settings.device},
            local_files_only=True,
            trust_remote_code=False,
            attn_implementation="sdpa",
        ).eval()
        manifest = self.settings.model_path / "chatemt-model.json"
        if manifest.exists():
            self._revision = json.loads(manifest.read_text(encoding="utf-8"))["revision"]
        self._tokenizer = tokenizer
        self._model = model
        self._load_seconds = round(time.perf_counter() - start, 3)

    def _run(self, generation, messages):
        started = time.perf_counter()
        text_parts = []
        first_token_at = None
        generation_started = None
        output_tokens = 0
        input_tokens = 0
        scope_label = None
        scope_seconds = 0
        scope_input_tokens = 0
        scope_output_tokens = 0
        scope_check_count = 0
        scope_other_probability = None
        response_source = "model"
        terminal_event = None
        generation.events.put({"type": "start", "request_id": generation.request_id, "model_id": self.model_id})
        try:
            if not generation.cancel.is_set():
                self._load()
            if not generation.cancel.is_set():
                import torch
                from transformers import StoppingCriteria, StoppingCriteriaList, TextStreamer

                class UserStop(StoppingCriteria):
                    def __call__(self, input_ids, scores, **kwargs):
                        return generation.cancel.is_set()

                class BrowserStreamer(TextStreamer):
                    def put(self, value):
                        nonlocal first_token_at
                        if not self.next_tokens_are_prompt and first_token_at is None:
                            first_token_at = time.perf_counter()
                        super().put(value)

                    def on_finalized_text(self, text, stream_end=False):
                        if text:
                            text_parts.append(text)
                            generation.events.put({"type": "token", "text": text})

                answer_messages = medical_answer_messages(messages)
                conversation = [{"role": "system", "content": SYSTEM_PROMPT}, *answer_messages]
                tokenizer = self._tokenizer
                inputs = tokenizer.apply_chat_template(
                    conversation,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_tensors="pt",
                    return_dict=True,
                )
                input_tokens = inputs["input_ids"].shape[-1]
                if input_tokens + self.settings.max_new_tokens > self.settings.max_context_tokens:
                    raise ValueError(
                        "This conversation exceeds the local context limit. Start a new chat or shorten your message."
                    )
                inputs = inputs.to(self._model.device)
                label_tokens = [tokenizer.encode(label, add_special_tokens=False) for label in SCOPE_LABELS]
                scope_limit = max(map(len, label_tokens)) + 1
                # Only rejected multi-part requests need the extra checks. A
                # medical clause must not be discarded because another is off-topic.
                for part in [None, *scope_recheck_parts(messages[-1]["content"])]:
                    if generation.cancel.is_set():
                        break
                    scope_inputs = tokenizer.apply_chat_template(
                        scope_messages(messages, current_part=part),
                        tokenize=True, add_generation_prompt=True, enable_thinking=False,
                        return_tensors="pt", return_dict=True,
                    )
                    pass_input_tokens = scope_inputs["input_ids"].shape[-1]
                    if pass_input_tokens + scope_limit > self.settings.max_context_tokens:
                        raise ValueError("This conversation exceeds the local context limit. Start a new chat or shorten your message.")
                    scope_inputs = scope_inputs.to(self._model.device)
                    scope_started = time.perf_counter()
                    with torch.inference_mode():
                        scope_output = self._model.generate(
                            **scope_inputs, max_new_tokens=scope_limit, do_sample=False,
                            use_cache=True, eos_token_id=tokenizer.eos_token_id,
                            pad_token_id=tokenizer.pad_token_id,
                            prefix_allowed_tokens_fn=constrained_scope_tokens(label_tokens, pass_input_tokens, tokenizer.eos_token_id),
                            stopping_criteria=StoppingCriteriaList([UserStop()]),
                            return_dict_in_generate=True, output_scores=True,
                        )
                    scope_check_count += 1
                    scope_input_tokens += pass_input_tokens
                    scope_output_tokens += scope_output.sequences.shape[-1] - pass_input_tokens
                    if not generation.cancel.is_set():
                        medical_first = label_tokens[SCOPE_LABELS.index("medical")][0]
                        other_first = label_tokens[SCOPE_LABELS.index("other")][0]
                        scope_other_probability = 0.0 if medical_first == other_first else torch.softmax(scope_output.scores[0][0].float(), dim=-1)[other_first].item()
                        scope_label = resolve_scope_label(tokenizer.decode(scope_output.sequences[0, pass_input_tokens:], skip_special_tokens=True), scope_other_probability)
                    scope_seconds += time.perf_counter() - scope_started
                    del scope_output, scope_inputs
                    if scope_label == "medical":
                        break
                with self._lock:
                    self._state = "generating"
                    self._detail = "Generating response..."
                if not generation.cancel.is_set() and scope_label == "other":
                    response_source = "scope_filter"
                    input_tokens = 0  # No answer-generation pass for an unrelated request.
                    text_parts = [SCOPE_REFUSAL]
                    generation.events.put({"type": "token", "text": SCOPE_REFUSAL})
                elif not generation.cancel.is_set():
                    generation_started = time.perf_counter()
                    # Inference mode is thread-local: enter it in this generation worker.
                    with torch.inference_mode():
                        output = self._model.generate(
                            **inputs,
                            streamer=BrowserStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True),
                            max_new_tokens=self.settings.max_new_tokens,
                            do_sample=False,
                            use_cache=True,
                            eos_token_id=tokenizer.eos_token_id,
                            pad_token_id=tokenizer.pad_token_id,
                            stopping_criteria=StoppingCriteriaList([UserStop()]),
                        )
                    output_tokens = output.shape[-1] - input_tokens
                    answer = tokenizer.decode(output[0, input_tokens:], skip_special_tokens=True)
                    text_parts = [answer]
            elapsed = time.perf_counter() - started
            duration = time.perf_counter() - generation_started if generation_started else 0
            terminal_event = {
                "type": "complete",
                "request_id": generation.request_id,
                "model_id": self.model_id,
                "text": "".join(text_parts),
                "stopped": generation.cancel.is_set(),
                "finish_reason": "cancelled" if generation.cancel.is_set() else ("length" if output_tokens >= self.settings.max_new_tokens else "stop"),
                "elapsed_seconds": round(elapsed, 3),
                "generation_seconds": round(duration, 3),
                "first_token_seconds": round(first_token_at - generation_started, 3) if first_token_at else None,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "tokens_per_second": round(output_tokens / duration, 2) if duration else None,
                "model_revision": self._revision,
                "system_prompt_version": SYSTEM_PROMPT_VERSION,
                "scope": scope_label,
                "scope_prompt_version": SCOPE_PROMPT_VERSION,
                "scope_check_seconds": round(scope_seconds, 3),
                "scope_check_count": scope_check_count,
                "scope_check_input_tokens": scope_input_tokens,
                "scope_check_output_tokens": scope_output_tokens,
                "scope_other_probability": round(scope_other_probability, 6) if scope_other_probability is not None else None,
                "response_source": response_source,
                "load_seconds": self._load_seconds,
                "precision": "bfloat16" if self.settings.device.startswith("cuda") else "float32",
            }
        except Exception as exc:
            logger.exception("Qwen generation failed")
            message = str(exc)
            if "out of memory" in message.lower():
                message = "GPU memory is full. Close GPU-heavy applications and restart ChatEMT, or lower the context/output limits."
            terminal_event = {"type": "error", "message": message, "request_id": generation.request_id}
        finally:
            with self._lock:
                self._active = None
                self._state = "ready" if self._model is not None else "error"
                self._detail = "Ready. Model remains loaded locally." if self._model is not None else "Model could not load. Check the error and setup instructions."
                if terminal_event and terminal_event["type"] == "error" and self._model is None:
                    self._detail = terminal_event["message"]
            # Release the busy slot before notifying the browser it can send again.
            generation.done.set()
            if terminal_event:
                generation.events.put(terminal_event)

