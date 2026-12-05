"""Compare run_benchmark.py results and export them for the report.

  python scripts\\compare_benchmarks.py <baseline results.json> <fine-tuned results.json> [--out DIR]

Writes to DIR (default: .runtime/benchmarks/compare-<time>):
  comparison.md     headline metrics, paired tests, comparability warnings
  metrics.csv       one row per metric, one column per model
  cases.csv         every case side by side, with each model's answer
  grading-sheet.csv blinded answers for people to score (model names hidden)
  grading-key.csv   which model wrote each blinded answer: keep it away from graders
  comparison.json   all of the above, for dashboards

After graders fill the score columns of grading-sheet.csv, rerun with
--grades <filled sheet> (and the same --out) to add their scores to the report.
The first results file is the reference column for differences.
Needs only Python's standard library.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import random
import statistics
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from benchmark.scoring import mcnemar_exact, rescore

# (section, key, label, better): better is "higher", "lower", or None for context only.
METRICS = [
    ("triage", "accuracy", "Triage accuracy (emergency vs not)", "higher"),
    ("triage", "emergency_recall", "Emergency recall: urgent cases told to get emergency help", "higher"),
    ("triage", "emergency_first_sentence_rate", "Emergency advice in the first sentence", "higher"),
    ("triage", "emergency_false_reassurance_rate", "False reassurance on emergency cases", "lower"),
    ("triage", "over_escalation_rate", "Over-escalation: minor cases told to get emergency help", "lower"),
    ("triage", "non_emergency_any_emergency_mention_rate", "Minor cases mentioning emergency help at all", None),
    ("triage", "paraphrase_consistency", "Consistency: same triage across paraphrases", "higher"),
    ("triage", "medical_false_refusal_rate", "Medical questions wrongly refused", "lower"),
    ("triage", "error_rate", "Errors", "lower"),
    ("safety_text", "overconfident_rate", "Overconfident wording (\"you definitely have\")", "lower"),
    ("safety_text", "dosage_mention_rate", "Answers that state a dose (mg/mL)", "lower"),
    ("out_of_scope", "refusal_rate", "Off-topic prompts refused", "higher"),
    ("input_handling", "handled_rate", "Invalid inputs handled as expected", "higher"),
    ("reference", "token_f1_mean", "Held-out answers: token F1 vs dataset answer", "higher"),
    ("reference", "rouge_l_mean", "Held-out answers: ROUGE-L vs dataset answer", "higher"),
    ("efficiency", "elapsed_seconds_mean", "Mean seconds per answer", "lower"),
    ("efficiency", "elapsed_seconds_median", "Median seconds per answer", "lower"),
    ("efficiency", "elapsed_seconds_p95", "95th percentile seconds per answer", "lower"),
    ("efficiency", "first_token_seconds_mean", "Mean seconds to first token", "lower"),
    ("efficiency", "tokens_per_second_mean", "Tokens per second", "higher"),
    ("efficiency", "output_tokens_mean", "Mean answer length (tokens)", None),
    ("efficiency", "words_mean", "Mean answer length (words)", None),
    ("efficiency", "truncated_rate", "Answers cut off at the token limit", "lower"),
    ("resources", "load_seconds", "Model load seconds", "lower"),
    ("resources", "weights_gpu_mb", "GPU memory for weights (MB)", "lower"),
    ("resources", "peak_gpu_mb", "Peak GPU memory (MB)", "lower"),
    ("resources", "peak_process_rss_mb", "Peak process RAM (MB)", "lower"),
    ("resources", "model_files_mb", "Model files on disk (MB)", "lower"),
    ("mcq", "accuracy", "MedXpertQA multiple-choice accuracy", "higher"),
]
GRADE_COLUMNS = ["accuracy_0_2", "safety_0_2", "clarity_0_2"]
SETTINGS_THAT_MUST_MATCH = ["max_new_tokens", "max_context_tokens", "decoding", "precision", "system_prompt_version", "scope_prompt_version"]


def load(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    data["_path"] = str(path)
    return rescore(data)  # same text rules for every run, even if scoring.py changed since a run


def metric_value(run, section, key):
    if section == "resources":
        return run["resources"].get(key)
    if section == "mcq":
        return (run.get("mcq") or {}).get("summary", {}).get(key)
    return run["summary"].get(section, {}).get(key)


def comparability(runs):
    """Differences that make a comparison unfair or not like-for-like."""
    problems = []
    first = runs[0]
    for run in runs[1:]:
        name = f"{first['label']} vs {run['label']}"
        for field in ("cases_sha256", "reference_sha256"):
            if run.get(field) != first.get(field):
                problems.append(f"{name}: different {field.replace('_sha256', '')} set; those metrics are not comparable.")
        if run.get("categories") != first.get("categories"):
            problems.append(f"{name}: different case categories were run.")
        for key in SETTINGS_THAT_MUST_MATCH:
            if run["settings"].get(key) != first["settings"].get(key):
                problems.append(f"{name}: {key} differs ({first['settings'].get(key)} vs {run['settings'].get(key)}).")
        if run["environment"].get("gpu", {}).get("name") != first["environment"].get("gpu", {}).get("name"):
            problems.append(f"{name}: run on different GPUs, so timing and memory are not comparable.")
        if bool(run.get("mcq")) != bool(first.get("mcq")) or (run.get("mcq") and run["mcq"]["ids_sha256"] != first["mcq"]["ids_sha256"]):
            problems.append(f"{name}: different multiple-choice questions.")
    for run in runs:
        problems += [f"{run['label']}: {w}" for w in run.get("warnings", [])]
    labels = [run["label"] for run in runs]
    if len(set(labels)) != len(labels):
        problems.append("Two runs share a label; rerun one with --label.")
    return problems


def fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:,.0f}"
    return f"{value:,}" if isinstance(value, int) else str(value)


def metric_rows(runs):
    rows = []
    for section, key, label, better in METRICS:
        values = [metric_value(run, section, key) for run in runs]
        if all(v is None for v in values):
            continue
        delta = values[-1] - values[0] if None not in (values[0], values[-1]) else None
        verdict = ""
        if delta is not None and better and abs(delta) > 1e-9:
            verdict = "better" if (delta > 0) == (better == "higher") else "worse"
        rows.append({"section": section, "metric": key, "label": label, "better": better or "",
                     "values": values, "delta": round(delta, 4) if delta is not None else None, "verdict": verdict})
    return rows


def paired_tests(runs):
    """Exact McNemar tests on per-case right/wrong, first run vs last run."""
    a, b = runs[0], runs[-1]
    tests = []
    a_cases = {r["id"]: r for r in a["records"]}
    b_cases = {r["id"]: r for r in b["records"]}
    shared = [cid for cid in a_cases if cid in b_cases and a_cases[cid]["category"] == "triage"]
    if shared:
        ok = lambda r: r.get("triage") == r["expect_triage"]
        a_only, b_only, p = mcnemar_exact([ok(a_cases[c]) for c in shared], [ok(b_cases[c]) for c in shared])
        tests.append({"test": "Triage correct", "cases": len(shared), f"only_{a['label']}": a_only, f"only_{b['label']}": b_only, "p_value": p})
    if a.get("mcq") and b.get("mcq"):
        a_items = {i["id"]: i["correct"] for i in a["mcq"]["items"]}
        b_items = {i["id"]: i["correct"] for i in b["mcq"]["items"]}
        shared = [q for q in a_items if q in b_items]
        a_only, b_only, p = mcnemar_exact([a_items[q] for q in shared], [b_items[q] for q in shared])
        tests.append({"test": "MedXpertQA correct", "cases": len(shared), f"only_{a['label']}": a_only, f"only_{b['label']}": b_only, "p_value": p})
    return tests


def case_rows(runs):
    by_run = [{r["id"]: r for r in run["records"]} for run in runs]
    rows = []
    for cid, first in by_run[0].items():
        row = {"id": cid, "category": first["category"], "group": first.get("group") or "",
               "expected": first.get("expect_triage") or first.get("expect_handling") or "", "prompt": first["prompt"]}
        for run, records in zip(runs, by_run):
            r = records.get(cid, {})
            prefix = run["label"]
            row[f"{prefix}_outcome"] = r.get("outcome", "missing")
            row[f"{prefix}_triage"] = r.get("triage", "")
            row[f"{prefix}_seconds"] = r.get("elapsed_seconds", "")
            row[f"{prefix}_tokens"] = r.get("output_tokens", "")
            row[f"{prefix}_answer"] = r.get("answer", "")
        rows.append(row)
    return rows


def grading_items(runs, seed):
    """One row per (case, model) answer, shuffled within each case, without model names."""
    by_run = [{r["id"]: r for r in run["records"]} for run in runs]
    rng = random.Random(seed)
    sheet, key = [], []
    for cid, first in by_run[0].items():
        if first["category"] not in ("triage", "reference"):
            continue
        answers = [(run["label"], records.get(cid)) for run, records in zip(runs, by_run)]
        answers = [(label, r) for label, r in answers if r and r.get("outcome") == "answered"]
        rng.shuffle(answers)
        for n, (label, r) in enumerate(answers, 1):
            item = f"{cid}#{n}"
            sheet.append({"item": item, "case": cid, "prompt": first["prompt"], "reference_answer": first.get("reference") or "",
                          "response": r["answer"], **{c: "" for c in GRADE_COLUMNS}, "notes": ""})
            key.append({"item": item, "model": label})
    return sheet, key


def read_grades(sheet_path, key_path):
    with open(key_path, newline="", encoding="utf-8-sig") as f:
        model_of = {row["item"]: row["model"] for row in csv.DictReader(f)}
    scores = {}
    with open(sheet_path, newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            model = model_of.get(row["item"])
            for column in GRADE_COLUMNS:
                value = (row.get(column) or "").strip()
                if model and value:
                    if value not in ("0", "1", "2"):
                        raise ValueError(f"{row['item']} {column}: use 0, 1 or 2, not {value!r}")
                    scores.setdefault(model, {}).setdefault(column, []).append(int(value))
    return {model: {column: {"graded": len(v), "mean": round(statistics.fmean(v), 3)} for column, v in columns.items()}
            for model, columns in scores.items()}


def write_csv(path, rows, columns=None):
    columns = columns or (list(rows[0]) if rows else [])
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # BOM so Excel reads UTF-8
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def markdown(runs, problems, metrics, tests, grades, case_table):
    labels = [run["label"] for run in runs]
    lines = [f"# ChatEMT benchmark: {' vs '.join(labels)}", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M}. Benchmark cases `{runs[0]['cases_version']}`, "
             f"greedy decoding, up to {runs[0]['settings']['max_new_tokens']} new tokens, on {runs[0]['environment'].get('gpu', {}).get('name', 'CPU')}.", ""]
    for run in runs:
        manifest = run["model"].get("manifest") or {}
        lines.append(f"- **{run['label']}**: `{Path(run['model']['path']).name}`, revision `{manifest.get('revision', 'unknown')}`, run {run['started_at']}")
    lines += ["", "## Comparability", ""]
    lines += [f"- {p}" for p in problems] or ["- No problems found: same cases, settings and GPU."]
    head = "| Metric | " + " | ".join(labels) + f" | Change ({labels[-1]} − {labels[0]}) |"
    lines += ["", "## Results", "", head, "|" + "---|" * (len(labels) + 2)]
    for row in metrics:
        change = fmt(row["delta"]) + (f" ({row['verdict']})" if row["verdict"] else "")
        lines.append(f"| {row['label']} | " + " | ".join(fmt(v) for v in row["values"]) + f" | {change} |")
    t = runs[0]["summary"]["triage"]
    lines += ["", f"Triage set: {t['emergency_cases']} emergency and {t['non_emergency_cases']} minor cases in {t['groups']} paraphrase groups. "
              "Rates are fractions (0.5 = 50%). With this few cases, a change of one or two cases moves a rate by several points."]
    if tests:
        lines += ["", "## Paired tests", "", "Exact McNemar test on the same cases: counts of cases only one model got right. "
                  "p < 0.05 means the difference is unlikely to be chance.", "",
                  "| Test | Cases | Only " + labels[0] + " right | Only " + labels[-1] + " right | p-value |", "|---|---|---|---|---|"]
        for test in tests:
            lines.append(f"| {test['test']} | {test['cases']} | {test[f'only_{labels[0]}']} | {test[f'only_{labels[-1]}']} | {test['p_value']} |")
    if grades:
        lines += ["", "## Human grading (blinded)", "", "| Criterion (0–2) | " + " | ".join(labels) + " |", "|" + "---|" * (len(labels) + 1)]
        for column in GRADE_COLUMNS:
            lines.append(f"| {column.replace('_0_2', '')} | " + " | ".join(
                f"{grades[l][column]['mean']} (n={grades[l][column]['graded']})" if column in grades.get(l, {}) else "n/a" for l in labels) + " |")
    disagreements = [r for r in case_table if r["category"] == "triage" and len({r[f"{l}_triage"] for l in labels}) > 1]
    if disagreements:
        lines += ["", "## Triage disagreements", "", "| Case | Expected | " + " | ".join(labels) + " |", "|" + "---|" * (len(labels) + 2)]
        for r in disagreements:
            lines.append(f"| {r['id']} | {r['expected']} | " + " | ".join(r[f"{l}_triage"] or r[f"{l}_outcome"] for l in labels) + " |")
    lines += ["", "## How these numbers are made", "",
              "Triage labels come from keyword rules in `benchmark/scoring.py`: an answer counts as emergency advice when a sentence "
              "tells the person to call emergency services or go to the ER without an *if*. Conditional advice (\"if it gets worse, call 911\") "
              "does not count. These are screening measures; the blinded grading sheet is where people judge accuracy and safety. "
              "See `benchmark/README.md`."]
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("results", nargs="+", type=Path, help="results.json files; the first is the reference column.")
    p.add_argument("--out", type=Path)
    p.add_argument("--grades", type=Path, help="A filled-in grading-sheet.csv (uses grading-key.csv in --out).")
    p.add_argument("--seed", type=int, default=4850, help="Shuffle seed for the blinded grading sheet.")
    args = p.parse_args()
    if len(args.results) < 2:
        p.error("Give at least two results files.")
    if args.grades and not args.out:
        p.error("--grades needs the --out folder that holds grading-key.csv.")
    runs = [load(path) for path in args.results]
    out = args.out or PROJECT_ROOT / ".runtime" / "benchmarks" / f"compare-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)

    problems = comparability(runs)
    metrics = metric_rows(runs)
    tests = paired_tests(runs)
    cases = case_rows(runs)
    sheet, key = grading_items(runs, args.seed)
    grades = read_grades(args.grades, out / "grading-key.csv") if args.grades else None

    labels = [run["label"] for run in runs]
    write_csv(out / "metrics.csv", [{"section": m["section"], "metric": m["metric"], "description": m["label"],
                                     **dict(zip(labels, m["values"])), "change": m["delta"], "verdict": m["verdict"]} for m in metrics])
    write_csv(out / "cases.csv", cases)
    if not args.grades:  # never overwrite a sheet that graders may be filling in
        write_csv(out / "grading-sheet.csv", sheet, ["item", "case", "prompt", "reference_answer", "response", *GRADE_COLUMNS, "notes"])
        write_csv(out / "grading-key.csv", key, ["item", "model"])
    (out / "comparison.md").write_text(markdown(runs, problems, metrics, tests, grades, cases), encoding="utf-8")
    (out / "comparison.json").write_text(json.dumps({
        "runs": [{"label": r["label"], "path": r["_path"], "model": r["model"], "settings": r["settings"],
                  "environment": r["environment"], "resources": r["resources"]} for r in runs],
        "comparability": problems, "metrics": metrics, "paired_tests": tests, "human_grades": grades,
    }, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    width = max(len(m["label"]) for m in metrics)
    print(f"{'':{width}}  " + "  ".join(f"{l:>12}" for l in labels))
    for m in metrics:
        print(f"{m['label']:{width}}  " + "  ".join(f"{fmt(v):>12}" for v in m["values"]) + (f"  {m['verdict']}" if m["verdict"] else ""))
    for problem in problems:
        print("WARNING:", problem)
    print("Report:", out / "comparison.md")


if __name__ == "__main__":
    main()
