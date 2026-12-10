"""Comparison tables and plots across evaluated detectors (and the LLM judge)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .metrics import prf

ORDER = ["lexical", "full-small", "full-base", "windowed-small", "windowed-base"]


def load_results(folder: Path = Path("results")) -> list[dict]:
    reps = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json")) if p.name not in ("judge.json", "summary.json")]
    reps = [r for r in reps if "response" in r]
    return sorted(reps, key=lambda r: ORDER.index(r["name"]) if r["name"] in ORDER else len(ORDER))


def table(reps: list[dict]) -> str:
    lines = [
        "| Detector | Response AUROC [95% CI] | Response AUPRC | Response F1 (P / R) | Sentence AUROC | Sentence F1 | ms / response |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in reps:
        a, s = r["response"], r["sentence"]
        lines.append(
            f"| {r['name']} | {a['auroc']:.3f} [{a['auroc_ci95'][0]:.3f}, {a['auroc_ci95'][1]:.3f}] | {a['auprc']:.3f} | "
            f"{a['f1']:.3f} ({a['precision']:.2f} / {a['recall']:.2f}) | {s['auroc']:.3f} | {s['f1']:.3f} | {r['ms_per_response']:.0f} |"
        )
    return "\n".join(lines)


def task_auroc_table(reps: list[dict]) -> str:
    tasks = list(reps[0]["by_task"])
    lines = ["| Detector | " + " | ".join(f"{t} ({reps[0]['by_task'][t]['hallucinated']}/{reps[0]['by_task'][t]['responses']} hallucinated)" for t in tasks) + " |",
             "|---|" + "---|" * len(tasks)]  # fmt: skip
    for r in reps:
        lines.append(f"| {r['name']} | " + " | ".join(f"{r['by_task'][t]['auroc']:.3f}" for t in tasks) + " |")
    return "\n".join(lines)


def task_table(r: dict) -> str:
    lines = ["| Task | Responses | Hallucinated | AUROC | F1 | Precision | Recall |", "|---|---|---|---|---|---|---|"]
    for t, v in r["by_task"].items():
        lines.append(
            f"| {t} | {v['responses']} | {v['hallucinated']} | {v['auroc']:.3f} | {v['f1']:.3f} | {v['precision']:.2f} | {v['recall']:.2f} |"
        )
    return "\n".join(lines)


def conformal_table(r: dict) -> str:
    lines = ["| Target recall | Test recall | False alarms on supported sentences | Precision |", "|---|---|---|---|"]
    for c in r["conformal"]:
        lines.append(f"| {c['target_recall']:.0%} | {c['test_recall']:.1%} | {c['false_alarm_rate']:.1%} | {c['precision']:.2f} |")
    return "\n".join(lines)


def judge_comparison(judge: dict, reps: list[dict]) -> str:
    """The judge against every detector on exactly the responses the judge saw, at each detector's calibrated threshold."""
    ids = {e["id"]: e for e in judge["examples"]}
    lines = ["| Detector | Responses | Response F1 (P / R) | Sentence F1 (P / R) |", "|---|---|---|---|"]
    j_resp = [e["flag"] for e in judge["examples"]]
    y_resp = [e["label"] for e in judge["examples"]]
    j_sent = [f for e in judge["examples"] for f in e["sentence_flags"]]
    y_sent = [lab for e in judge["examples"] for lab in e["sentence_labels"]]
    a, b = prf(y_resp, j_resp), prf(y_sent, j_sent)
    lines.append(f"| LLM judge ({judge['model']}) | {len(j_resp)} | {a['f1']:.3f} ({a['precision']:.2f} / {a['recall']:.2f}) | "
                 f"{b['f1']:.3f} ({b['precision']:.2f} / {b['recall']:.2f}) |")  # fmt: skip
    for r in reps:
        ex = [e for e in r["examples"] if e["id"] in ids]
        if len(ex) != len(ids):
            continue
        rt, st = r["response"]["threshold"], r["sentence"]["threshold"]
        a = prf([e["label"] for e in ex], [e["score"] >= rt for e in ex])
        b = prf([lab for e in ex for _, lab in e["sentences"]], [s >= st for e in ex for s, _ in e["sentences"]])
        lines.append(
            f"| {r['name']} | {len(ex)} | {a['f1']:.3f} ({a['precision']:.2f} / {a['recall']:.2f}) | {b['f1']:.3f} ({b['precision']:.2f} / {b['recall']:.2f}) |"
        )
    return "\n".join(lines)


def plot(reps: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    colors = dict(zip(ORDER, ["#9aa0a6", "#f29900", "#b06000", "#4285f4", "#0b57d0"]))
    for r in reps:
        y = np.array([e["label"] for e in r["examples"]])
        s = np.array([e["score"] for e in r["examples"]])
        c = colors.get(r["name"])
        fpr, tpr, _ = roc_curve(y, s)
        axes[0].plot(fpr, tpr, color=c, lw=2, label=f"{r['name']} ({r['response']['auroc']:.3f})")
        p, rc, _ = precision_recall_curve(y, s)
        axes[1].plot(rc, p, color=c, lw=2, label=f"{r['name']} ({r['response']['auprc']:.3f})")
        tr = [x["target_recall"] for x in r["conformal"]]
        axes[2].plot(tr, [x["test_recall"] for x in r["conformal"]], "o-", color=c, lw=2, label=r["name"])
    axes[0].plot([0, 1], [0, 1], color="#ddd", ls="--")
    axes[2].plot([0.6, 1], [0.6, 1], color="#bbb", ls="--", label="guarantee")
    axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title="Response level: ROC (AUROC)")
    axes[1].set(xlabel="recall", ylabel="precision", title="Response level: precision-recall (AUPRC)")
    axes[2].set(xlabel="target recall (1 - alpha)", ylabel="recall achieved on test", title="Sentence level: conformal recall guarantee")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
