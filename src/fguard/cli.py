"""fguard: hallucination detection for RAG answers.

fguard eval-all                 lexical, full-context NLI and windowed NLI (small and base models) -> results/*.json
fguard eval --method windowed --model base
fguard judge --limit 100        Gemini as judge on the first 100 test responses (optional, uses API quota)
fguard report                   tables -> results/summary.md, plots -> docs/detection.png
fguard check --context source.txt --answer "..."   guard one answer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

RUNS = [("lexical", None), ("full", "small"), ("windowed", "small"), ("full", "base"), ("windowed", "base")]


def name_of(method: str, model: str | None) -> str:
    return "lexical" if method == "lexical" else f"{method}-{model}"


def run_one(method, model, a, calib=None, test=None):
    from .detect import Detector
    from .evaluate import evaluate, samples, save
    from .nli import NLIScorer

    name = name_of(method, model)
    out = Path(f"results/{name}.json")
    if out.exists() and not a.force:
        print(f"{name}: {out} exists, skipping (--force to redo)")
        return calib, test
    if calib is None:
        print(f"loading RAGTruth samples: {a.n_calib} calibration (train split), {a.n_test} test")
        calib, test = samples(a.n_calib, a.n_test, a.seed)
    scorer = None if method == "lexical" else NLIScorer(model, batch_size=a.batch_size)
    print(f"{name}: scoring ...")
    rep = evaluate(name, Detector(method, scorer, k=a.k), calib, test)
    rep["settings"] = {"n_calib": a.n_calib, "n_test": a.n_test, "seed": a.seed}
    save(rep, out)
    r, s = rep["response"], rep["sentence"]
    print(f"{name}: response AUROC {r['auroc']:.3f}, F1 {r['f1']:.3f} | sentence AUROC {s['auroc']:.3f}, F1 {s['f1']:.3f} -> {out}")
    return calib, test


def cmd_eval(a):
    run_one(a.method, None if a.method == "lexical" else a.model, a)


def cmd_eval_all(a):
    calib = test = None
    for method, model in RUNS:
        calib, test = run_one(method, model, a, calib, test)


def cmd_judge(a):
    from dotenv import load_dotenv

    from .data import load
    from .judge import DailyQuotaExhausted, GeminiJudge

    load_dotenv(".env")
    test = load("test", a.n_test, a.seed)[: a.limit]  # the same sample the detectors were tested on
    judge = GeminiJudge(a.model)
    rows = []
    for i, ex in enumerate(test):
        try:
            flags, secs, tokens = judge.judge(ex)
        except DailyQuotaExhausted:
            print(f"daily quota used up after {i} responses: run `fguard judge` again after the reset; answers so far are cached")
            break
        rows.append({"id": ex.id, "task": ex.task, "label": ex.label, "flag": int(any(flags)), "sentence_flags": flags,
                     "sentence_labels": ex.sent_labels, "seconds": round(secs, 2), "tokens": tokens})  # fmt: skip
        if (i + 1) % 10 == 0:
            print(f"  {i + 1}/{len(test)}")
    rep = {"model": a.model, "responses": len(rows), "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 2),
           "mean_tokens": round(sum(r["tokens"] for r in rows) / max(len(rows), 1)), "examples": rows}  # fmt: skip
    Path("results").mkdir(exist_ok=True)
    Path("results/judge.json").write_text(json.dumps(rep, indent=1))
    print(f"judged {len(rows)} responses -> results/judge.json")


def cmd_report(a):
    from .report import conformal_table, judge_comparison, load_results, plot, table, task_auroc_table, task_table

    reps = load_results()
    if not reps:
        raise SystemExit("no results yet: run `fguard eval-all` first")
    best = max(reps, key=lambda r: r["sentence"]["auroc"])  # the guard acts on sentences
    parts = [f"## Detectors ({reps[0]['test']['responses']} test responses, {reps[0]['test']['hallucinated_responses']} hallucinated)\n", table(reps),
             "\n## Response-level AUROC by task\n", task_auroc_table(reps),
             f"\n## {best['name']} (best sentence-level detector) by task\n", task_table(best),
             f"\n## {best['name']}: conformal recall guarantee (sentence level)\n", conformal_table(best)]  # fmt: skip
    jp = Path("results/judge.json")
    if jp.exists():
        judge = json.loads(jp.read_text())
        parts += [f"\n## LLM judge vs detectors on the same {judge['responses']} responses "
                  f"(judge: {judge['mean_seconds']} s and {judge['mean_tokens']} tokens per response)\n", judge_comparison(judge, reps)]  # fmt: skip
    text = "\n".join(parts) + "\n"
    print(text)
    Path("results/summary.md").write_text(text)
    plot(reps, Path("docs/detection.png"))
    print("wrote results/summary.md and docs/detection.png")


def cmd_check(a):
    from .guard import Guard

    g = Guard.from_results(a.results, alpha=a.alpha, policy=a.policy)
    out = g.check(Path(a.context).read_text(), a.answer, question=a.question or "")
    print(json.dumps(out, indent=1, ensure_ascii=False))


def main(argv=None):
    p = argparse.ArgumentParser(prog="fguard", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(s):
        s.add_argument("--n-calib", type=int, default=300)
        s.add_argument("--n-test", type=int, default=450)
        s.add_argument("--seed", type=int, default=13)
        s.add_argument("--k", type=int, default=3, help="evidence windows per sentence")
        s.add_argument("--batch-size", type=int, default=16)
        s.add_argument("--force", action="store_true")

    s = sub.add_parser("eval")
    s.add_argument("--method", choices=["windowed", "full", "lexical"], default="windowed")
    s.add_argument("--model", default="base", help="small, base, or a Hugging Face NLI model id")
    common(s)
    s.set_defaults(fn=cmd_eval)
    s = sub.add_parser("eval-all")
    common(s)
    s.set_defaults(fn=cmd_eval_all)
    s = sub.add_parser("judge")
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--model", default="gemini-3.5-flash-lite")
    common(s)
    s.set_defaults(fn=cmd_judge)
    sub.add_parser("report").set_defaults(fn=cmd_report)
    s = sub.add_parser("check")
    s.add_argument("--context", required=True, help="text file with the source material")
    s.add_argument("--answer", required=True)
    s.add_argument("--question")
    s.add_argument("--results", default="results/windowed-base.json")
    s.add_argument("--alpha", type=float, default=0.1)
    s.add_argument("--policy", choices=["annotate", "redact", "abstain"], default="annotate")
    s.set_defaults(fn=cmd_check)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
