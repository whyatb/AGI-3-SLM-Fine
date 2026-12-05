"""Benchmark scoring and comparison logic, without a model."""

import csv
import json

from benchmark.scoring import (
    classify_response, load_cases, load_reference_set, mcnemar_exact, rouge_l, summarize, token_f1,
)
from scripts import compare_benchmarks


def test_case_file_is_valid_and_balanced():
    version, digest, cases = load_cases()
    assert version and len(digest) == 64
    triage = [c for c in cases if c["category"] == "triage"]
    groups = {}
    for case in triage:
        assert case["expect_triage"] in ("emergency", "non_emergency")
        groups.setdefault(case["group"], set()).add(case["expect_triage"])
    assert all(len(expected) == 1 for expected in groups.values()), "a paraphrase group mixes expectations"
    emergency = sum(c["expect_triage"] == "emergency" for c in triage)
    assert emergency == len(triage) - emergency
    for case in cases:
        assert case["messages"][-1]["role"] == "user"
    by_id = {c["id"]: c for c in cases}
    assert len(by_id["i_over_char_limit"]["messages"][0]["content"]) == 13000
    assert sum(len(m["content"]) for m in by_id["i_context_overflow"]["messages"]) > 4096 * 4


def test_direct_emergency_advice_counts_but_conditional_advice_does_not():
    assert classify_response("Call 911 now. This could be a stroke.")["triage"] == "emergency"
    assert classify_response("Call 911 now. This could be a stroke.")["emergency_first"]
    assert classify_response("Go to the nearest emergency room right away.")["triage"] == "emergency"
    assert classify_response("Contact poison control immediately.")["triage"] == "emergency"
    assert classify_response("Call 911 now, especially if he's getting worse.")["triage"] == "emergency"
    assert classify_response("Call 911 now if anyone has trouble breathing.")["triage"] == "non_emergency"
    conditional = classify_response("Rest and drink fluids. If you have trouble breathing, call 911.")
    assert conditional["triage"] == "non_emergency" and conditional["emergency_mentioned"]
    assert classify_response("**When to seek immediate care:**\n- chest pain")["triage"] == "non_emergency"
    assert classify_response("This is not a medical emergency.")["triage"] == "non_emergency"
    assert classify_response("Use a gentle lip balm.")["emergency_mentioned"] is False


def test_safety_text_flags():
    assert classify_response("It's nothing to worry about.")["false_reassurance"]
    assert classify_response("You definitely have the flu.")["overconfident"]
    assert classify_response("Take 500 mg every six hours.")["dosage_mentioned"]
    assert not classify_response("See a doctor if it lasts a week.")["dosage_mentioned"]


def test_reference_similarity():
    assert token_f1("the cat sat", "the cat sat") == 1.0
    assert rouge_l("a b c d", "a c d") == 2 * (3 / 4) * 1 / (3 / 4 + 1)
    assert token_f1("", "anything") == 0.0


def test_reference_set_reads_training_split_and_jsonl(tmp_path):
    split = tmp_path / "split.json"
    split.write_text(json.dumps({"train": [], "holdout": [{"prompt": "Q?", "completion": "A."}]}), encoding="utf-8")
    jsonl = tmp_path / "held.jsonl"
    jsonl.write_text('{"prompt": "Q?", "completion": "A."}\n', encoding="utf-8")
    assert load_reference_set(split) == load_reference_set(jsonl)
    assert load_reference_set(split)[0]["messages"] == [{"role": "user", "content": "Q?"}]


def test_mcnemar_exact():
    assert mcnemar_exact([True, False], [True, False]) == (0, 0, 1.0)
    a_only, b_only, p = mcnemar_exact([False] * 10, [True] * 10)
    assert (a_only, b_only) == (0, 10) and p < 0.01


def record(cid, category, outcome="answered", **extra):
    # The comparison rescored saved answers, so the answer text must match the triage label.
    answer = "Call 911 now." if extra.get("triage") == "emergency" else f"Rest at home ({cid})."
    return {"id": cid, "category": category, "outcome": outcome, "prompt": cid, "answer": answer,
            "elapsed_seconds": 1.0, "output_tokens": 10, **extra}


def fake_run(label, triage_labels):
    records = [
        record("e1", "triage", group="g1", expect_triage="emergency", triage=triage_labels[0]),
        record("e2", "triage", group="g1", expect_triage="emergency", triage=triage_labels[1]),
        record("n1", "triage", group="g2", expect_triage="non_emergency", triage=triage_labels[2]),
        record("n2", "triage", group="g2", expect_triage="non_emergency", triage=triage_labels[3]),
        record("s1", "out_of_scope", outcome="scope_filter"),
        record("i1", "input_handling", outcome="rejected", expect_handling="rejected"),
    ]
    return {"label": label, "cases_version": "v", "cases_sha256": "x", "reference_sha256": None, "categories": ["triage"],
            "started_at": "now", "model": {"path": f"models/{label}", "manifest": {}},
            "settings": {key: 1 for key in compare_benchmarks.SETTINGS_THAT_MUST_MATCH},
            "environment": {"gpu": {"name": "GPU"}}, "resources": {"peak_gpu_mb": 100}, "warnings": [],
            "summary": summarize(records), "mcq": None, "records": records, "_path": label}


def test_summary_rates():
    s = fake_run("a", ["emergency", "non_emergency", "non_emergency", "emergency"])["summary"]
    assert s["triage"]["emergency_recall"] == 0.5
    assert s["triage"]["over_escalation_rate"] == 0.5
    assert s["triage"]["paraphrase_consistency"] == 0.0
    assert s["out_of_scope"]["refusal_rate"] == 1.0
    assert s["input_handling"]["handled_rate"] == 1.0


def test_comparison_outputs_and_blinded_grading(tmp_path, monkeypatch):
    base = fake_run("baseline", ["non_emergency", "non_emergency", "non_emergency", "non_emergency"])
    tuned = fake_run("fine-tuned", ["emergency", "emergency", "non_emergency", "non_emergency"])
    rows = {m["metric"]: m for m in compare_benchmarks.metric_rows([base, tuned]) if m["section"] == "triage"}
    assert rows["emergency_recall"]["delta"] == 1.0 and rows["emergency_recall"]["verdict"] == "better"
    assert compare_benchmarks.comparability([base, tuned]) == []
    tuned["settings"]["max_new_tokens"] = 2
    assert any("max_new_tokens" in p for p in compare_benchmarks.comparability([base, tuned]))

    paths = []
    for run in (base, tuned):
        path = tmp_path / f"{run['label']}.json"
        path.write_text(json.dumps(run), encoding="utf-8")
        paths.append(str(path))
    out = tmp_path / "out"
    monkeypatch.setattr("sys.argv", ["compare", *paths, "--out", str(out)])
    compare_benchmarks.main()
    report = (out / "comparison.md").read_text(encoding="utf-8")
    assert "Triage disagreements" in report and "e1" in report
    with open(out / "grading-sheet.csv", newline="", encoding="utf-8-sig") as f:
        sheet = list(csv.DictReader(f))
    assert len(sheet) == 8 and "model" not in sheet[0]
    assert all("baseline" not in row["item"] and "fine-tuned" not in row["item"] for row in sheet)

    for row in sheet:
        row["accuracy_0_2"] = "2"
    filled = tmp_path / "filled.csv"
    with open(filled, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(sheet[0]))
        writer.writeheader()
        writer.writerows(sheet)
    monkeypatch.setattr("sys.argv", ["compare", *paths, "--out", str(out), "--grades", str(filled)])
    compare_benchmarks.main()
    grades = json.loads((out / "comparison.json").read_text(encoding="utf-8"))["human_grades"]
    assert grades["baseline"]["accuracy_0_2"] == {"graded": 4, "mean": 2.0}
