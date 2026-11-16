# Following one ChatEMT message through the code

The useful starting point is one action: the user types a message and presses **Send**. The browser, local server, and model harness each perform a different part of that action.

```text
1. User clicks Send
2. app.js gathers the conversation
3. FastAPI validates the request
4. The harness checks limits and Qwen classifies the topic
5. Medical requests get a streamed Qwen answer; unrelated topics get a brief scope reminder
6. FastAPI sends output back
7. app.js displays it and keeps completed context for the next turn
```

## 1. The browser displays the page

`app/static/index.html` defines the page's structure: the header, sidebar, conversation area, composer, and model controls. Think of HTML as the labeled pieces of the interface.

`app/static/styles.css` controls how those pieces look. Its two sets of color variables supply softened dark mode and a subdued light mode. The header switch changes the mode and remembers that preference.

`app/static/app.js` adds behavior. It listens for clicks and keyboard events, manages the visible conversation, sends requests, and updates the page as output arrives. `history.js` handles persisted-chat requests and ordered writes; `formatting.js` turns model text into safe paragraphs and lists.

The browser does not load the model weights or perform Python inference. It sends messages to a program on the same computer.

## 2. JavaScript sends the conversation

The browser assembles messages with roles such as `user` and `assistant`. Each saved answer links to its original question. Only complete question/answer pairs become context; deleting either side means that pair is no longer sent to Qwen. Remaining saved messages can still be reread. A stopped or interrupted answer never becomes completed model context.

The request also identifies the selected model and contains a unique request identifier. That identifier lets the application distinguish an active generation from an older request that finishes late.

The browser calls `POST /api/chat`. `POST` means it is submitting data; `/api/chat` is the address of this application capability. This request stays on the local computer at `127.0.0.1`.

Earlier conversation messages are the model's context. They let a follow-up such as "What about the duration I mentioned?" refer to the preceding turn. This does not mean the model has been trained on the conversation.

## 3. FastAPI checks the request

`app/main.py` connects the incoming HTTP request to the appropriate Python function. `app/schemas.py` defines the expected request shape, including allowed roles and required content.

Validation catches problems such as missing fields or empty input before they reach the model. Model availability, busy state, and conversation/token limits are also checked by the server and harness at the appropriate points.

The server owns the application system instructions in `app/prompts.py`. These instructions guide response style, uncertainty, and clarification behavior. They are distinct from the user's question and should have a version that can be recorded during comparisons.

A system prompt changes the instructions supplied for inference. Fine-tuning changes model parameters through a separate training process. This application initially performs inference only.

## 4. The harness turns messages into model input

`app/model_harness.py` is the bridge between ordinary application data and the model library. Its responsibilities are to load the model, format messages, count/check tokens, generate output, decode output, and support cancellation.

A **tokenizer** converts text into numerical token IDs that the model accepts. Tokens are text fragments; they are not necessarily whole words. The **chat template** arranges role labels and message boundaries in the format expected by this Qwen checkpoint.

Using the checkpoint's actual template matters. Joining messages into an arbitrary string would lose some of the structure the model was trained to recognize.

The first request loads model files locally. The harness then holds the model in memory between requests. A new generation supplies fresh conversation context rather than reloading billions of parameters every time the user presses Send.

Before writing an answer, the same loaded model reads a separate prompt from `app/scope.py`. It receives JSON containing the current user message and up to six earlier user messages. Generated assistant text is excluded from this topic check: changing an earlier answer's length must not change the question's medical scope. Generation is constrained to exactly `medical` or `other`; an incomplete or invalid decision becomes an error, not an automatic refusal. The instructions include indirect follow-ups that do not repeat the disease name.

The gate is conservative about refusing. A raw `other` label is accepted only when its constrained first-token score is at least 0.95; uncertain cases proceed to the medical answer prompt. A rejected multi-part request is rechecked as up to four subject-neutral sentence/clauses. Any medical part admits the medical answer path; every required check must prefer unrelated before the app declines. The decoder score is a routing control, not calibrated confidence, diagnostic probability, or a safety guarantee. The threshold is recorded in the package manifest.

For `medical`, the harness uses the answer instructions in `app/prompts.py`. These contain medical response guidance without unrelated-topic refusal examples. For `other`, the app returns its fixed brief scope reminder instead of asking the model to compose one. Both stages can be cancelled. This is prompting and application routing, not model training or a clinical classifier.

For a follow-up answer, a bounded reminder of up to three earlier user questions is placed beside the current question in model input. The full normal answer history is still available for references such as "your second point." The reminder does not alter displayed or saved user text. The prompt asks for focused clarification and urgency guidance when important details are missing; the baseline can still disregard that guidance or state incorrect medical facts.

The original user text is retained when an earlier assistant message is exactly the stock topic refusal; that assistant refusal alone is omitted from inference input. This avoids teaching the next answer to repeat a prior scope mistake. Displayed history is not changed.

## 5. Qwen generates the answer

The model predicts output tokens, one generation step after another, until it reaches its end marker, output limit, or a cancellation request. The harness decodes those tokens into text.

PyTorch performs the numerical computation. A compatible CUDA installation lets PyTorch use the NVIDIA GPU. Transformers supplies model-loading, chat-template, and generation tools. FastAPI itself does not generate language.

Generation limits protect responsiveness and memory use. Input/context limits apply to the full formatted conversation, including system instructions and room reserved for the response.

The application can request a response style, but the baseline may still be inaccurate, miss important information, or disregard instructions. Its outputs are research material rather than validated diagnoses or clinical severity assessments.

## 6. Output returns to the browser

The chat endpoint uses a stream of newline-delimited JSON events. Each line is a separate JSON object. The browser can handle the events as they arrive rather than waiting for one large final payload.

| Event | Meaning |
| --- | --- |
| `start` | The request has started and identifies the active request/model. |
| `token` | More displayable text has arrived; an event may contain a fragment or several words. |
| `complete` | Generation has ended, with the final text and measured metadata. |
| `error` | The request failed; show a useful explanation instead of pretending an answer succeeded. |

Calling these `token` events does not imply each event corresponds to exactly one tokenizer token. Decoder buffering can combine fragments into readable output.

JavaScript should display output as text rather than inserting untrusted HTML. The model's answer must not become executable page code.

The browser follows new output while the reader is at the bottom. Upward scrolling pauses this behavior, so writing more output does not interrupt reading earlier messages. Jump to latest resumes it. This scroll preference is separate from the conversation sent to the model.

Completion metadata records model, answer-prompt, and scope-prompt versions. Total `elapsed_seconds` includes initial loading and topic checking. `scope_check_seconds` and separate scope input/output token counts aggregate any topic passes; `scope_check_count` records their number. `generation_seconds` measures answer generation, and `first_token_seconds` measures from answer-generation start to its first token. `response_source` identifies model answers versus app scope reminders, which have no answer-generation pass. The browser saves prompt versions and response source with new replies for later debugging. These measurements should not be mixed when comparing models.

## 7. Stop and New Chat coordinate both sides

**Stop** calls the cancellation endpoint with the request identifier. The backend signals the generation loop to finish. Stopping the browser display alone would leave the GPU working, so cancellation belongs in the harness as well.

Cancellation is cooperative. The loop checks a signal between generation steps; a step already running may need to finish first.

**New Chat** begins a new conversation in the current page. If a generation is active, it also requests cancellation. The browser guards against late events from the old request so they cannot appear in the new conversation.

A cancelled partial answer should be clearly identified. It should not quietly become a completed assistant turn used to condition later answers.

Clearing context does not remove or modify trained model weights. The model has not learned a permanent personal memory from ordinary chat inference.

## The small supporting endpoints

Saved conversations use `GET /api/chats`, `GET/PUT/DELETE /api/chats/{id}`, and `DELETE /api/chats/{id}/messages/{message_id}`. `chat_store.py` writes one UTF-8 JSON file per conversation, replacing it atomically after a successful write. Each edit has a revision. An older browser must not overwrite a newer revision, and a delayed write must not recreate deleted content.

The browser saves the user question before generating, then saves the final or stopped answer. This keeps model execution separate from file persistence. The Save control reports success or offers a retry; a failed save is not silently presented as saved.

`GET /api/models` describes the known model options and which are actually available. The interface must not claim that a fine-tuned model is available when its files or integration do not exist.

`GET /api/status` lets the page show loading, ready, generating, and error states without inventing progress. Status feedback is particularly useful during model initialization.

`POST /api/cancel` requests cancellation for the active request. The request identifier prevents a delayed cancellation from accidentally stopping a later generation.

## Why this can work offline

The browser fetches the page from the same local FastAPI application that receives messages. The harness reads a local model directory rather than calling an external inference service. UI assets are local too.

Internet is needed for initial dependency/model acquisition. Runtime loading uses local-only settings. The meaningful acceptance check is a fresh server startup and a real conversation after disconnecting internet access.

Loopback hosting restricts network exposure to this computer. It is not encryption, clinical approval, or proof that every other program on the computer is trusted. Keep privacy statements matched to what the application actually implements.

## Where to make a change

| Desired change | Start here | Check afterward |
| --- | --- | --- |
| Colors, spacing, message width, or text size | `app/static/styles.css` | Refresh at desktop width and browser zoom suitable for projection. |
| A visible label or control | `app/static/index.html` | Confirm related JavaScript selectors still refer to the correct elements. |
| Sending, current conversation behavior, or status display | `app/static/app.js` | Check Send, Stop, follow-up context, and New Chat with an active response. |
| Response instructions | `app/prompts.py` | Restart and inspect several actual outputs; update the prompt version. |
| Model location or generation limits | `config.local.json`, using `config.example.json` as a starting point | Restart, confirm correct model identity, and check resource use. |
| How a model loads or generates | `app/model_harness.py` | Run the real model smoke test before browser testing. |
| The shape of messages sent to the server | `app/schemas.py` and endpoint code | Update the browser request and any meaningful validation tests together. |

Change one responsibility at a time. Trace one real message after a change, explain what each component did, and record what was verified. This makes the code easier to understand and problems easier to locate.

`app/settings.py` reads the optional local configuration and supplies defaults. Its default context limit is 4,096 tokens with up to 512 output tokens. A configured relative model path is resolved from the project directory, and the `CHATEMT_MODEL_PATH` environment variable overrides that path. Runtime offline settings are applied before Transformers is imported.

## Later integration with the teammate's model

The browser should keep using the same application-level chat contract. The integration work belongs mainly in model configuration and the harness.

First identify the delivered artifact: a LoRA adapter needs a compatible base model, a merged checkpoint contains a combined set of weights, and a quantized export may require a different runtime. Record tokenizer/template, baseline revision, precision, and dependency requirements alongside the artifact.

Comparisons need consistent prompts and documented settings. If training, quantization, runtime, and answer length all change, the observed timing/quality difference cannot be attributed to fine-tuning alone.
