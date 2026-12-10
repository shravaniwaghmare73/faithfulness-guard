"""Run a detector on calibration and test samples of RAGTruth and report what it catches."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .data import Example, load
from .detect import Detector, response_score
from .metrics import auprc, auroc, best_f1_threshold, bootstrap_auroc, conformal_recall_threshold, prf

ALPHAS = (0.05, 0.1, 0.2, 0.3)


def flatten(examples: list[Example], scores, field: str):
    y = np.array([lab for ex in examples for lab in ex.sent_labels])
    s = np.array([getattr(x, field) for sc in scores for x in sc])
    return y, s


def evaluate(name: str, det: Detector, calib: list[Example], test: list[Example], field: str = "unsupported", log=print) -> dict:
    t0 = time.time()
    cs = det.score(calib)
    t1 = time.time()
    ts = det.score(test)
    t2 = time.time()
    log(f"  scored {len(calib)} calibration and {len(test)} test responses ({t1 - t0:.0f}s + {t2 - t1:.0f}s)")

    cy, cscore = flatten(calib, cs, field)
    ty, tscore = flatten(test, ts, field)
    cry = np.array([e.label for e in calib])
    crs = np.array([response_score(x, field) for x in cs])
    ry = np.array([e.label for e in test])
    rs = np.array([response_score(x, field) for x in ts])

    sent_t, resp_t = best_f1_threshold(cy, cscore), best_f1_threshold(cry, crs)
    rep = {
        "name": name, "method": det.method, "model": getattr(det.scorer, "model_id", None), "field": field, "k": det.k,
        "calibration": {"responses": len(calib), "sentences": int(len(cy)), "hallucinated_sentences": int(cy.sum())},
        "test": {"responses": len(test), "hallucinated_responses": int(ry.sum()), "sentences": int(len(ty)), "hallucinated_sentences": int(ty.sum())},
        "seconds_test": round(t2 - t1, 1), "ms_per_response": round(1000 * (t2 - t1) / max(len(test), 1), 1),
        "response": {"auroc": round(auroc(ry, rs), 4), "auroc_ci95": [round(x, 4) for x in bootstrap_auroc(ry, rs)],
                     "auprc": round(auprc(ry, rs), 4), "threshold": resp_t, **prf(ry, rs >= resp_t)},
        "sentence": {"auroc": round(auroc(ty, tscore), 4), "auroc_ci95": [round(x, 4) for x in bootstrap_auroc(ty, tscore)],
                     "auprc": round(auprc(ty, tscore), 4), "threshold": sent_t, **prf(ty, tscore >= sent_t)},
        "by_task": {},
        "conformal": [],
    }  # fmt: skip
    tasks = np.array([e.task for e in test])
    for task in sorted(set(tasks)):
        m = tasks == task
        rep["by_task"][task] = {"responses": int(m.sum()), "hallucinated": int(ry[m].sum()), "auroc": round(auroc(ry[m], rs[m]), 4),
                                **prf(ry[m], rs[m] >= resp_t)}  # fmt: skip
    for a in ALPHAS:
        t = conformal_recall_threshold(cscore[cy == 1], a)
        flagged = tscore >= t
        rep["conformal"].append({
            "alpha": a, "target_recall": 1 - a, "threshold": t if np.isfinite(t) else None,
            "test_recall": round(float(flagged[ty == 1].mean()), 4) if ty.sum() else None,
            "false_alarm_rate": round(float(flagged[ty == 0].mean()), 4) if (ty == 0).any() else None,
            "precision": prf(ty, flagged)["precision"],
        })  # fmt: skip
    rep["examples"] = [
        {"id": e.id, "task": e.task, "label": e.label, "score": round(float(r), 5),
         "sentences": [[round(getattr(x, field), 5), lab] for x, lab in zip(sc, e.sent_labels)]}
        for e, sc, r in zip(test, ts, rs)
    ]  # fmt: skip
    rep["calibration_scores"] = {"sentence_y": cy.tolist(), "sentence_s": [round(float(x), 5) for x in cscore]}
    return rep


def save(rep: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rep, indent=1))


def samples(n_calib: int, n_test: int, seed: int) -> tuple[list[Example], list[Example]]:
    return load("train", n_calib, seed), load("test", n_test, seed)
