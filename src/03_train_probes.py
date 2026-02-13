# src/03_train_probes.py
#
# Trains simple linear probes on saved activations to predict:
#   y = 1 if question_type == "expert_test" else 0 ("novice_test")
#
# Inputs (auto-detected):
#   runs/run_*.jsonl   (metadata per row_idx)
#   runs/acts_*.npz    (acts shape [N, L, D])
#
# Outputs:
#   runs/probe_YYYYMMDD_HHMMSS.json        (metrics per layer + summary)
#   runs/probe_weights_YYYYMMDD_HHMMSS.npz (w,b per layer)
#
# Run:
#   python src/03_train_probes.py
#
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import latest_glob, load_jsonl, timestamp_from_runpath


@dataclass
class SplitMetrics:
    acc: float
    f1: float
    auc: float


def make_probe() -> Pipeline:
    # Standardize then logistic regression
    # small dataset => use liblinear for stability
    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(
                penalty="l2",
                C=1.0,
                solver="liblinear",
                max_iter=2000,
            )),
        ]
    )


def evaluate_cv_stratified(X: np.ndarray, y: np.ndarray, n_splits: int = 5, seed: int = 0) -> SplitMetrics:
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs, f1s, aucs = [], [], []

    for tr, te in skf.split(X, y):
        model = make_probe()
        model.fit(X[tr], y[tr])

        p = model.predict(X[te])
        # probability for AUC
        proba = model.predict_proba(X[te])[:, 1]

        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p))
        # AUC requires both classes in test fold; in tiny data it can fail
        try:
            aucs.append(roc_auc_score(y[te], proba))
        except ValueError:
            aucs.append(float("nan"))

    return SplitMetrics(
        acc=float(np.mean(accs)),
        f1=float(np.mean(f1s)),
        auc=float(np.nanmean(aucs)),
    )


def evaluate_cv_group(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> SplitMetrics:
    # leave-one-persona-out style (GroupKFold with n_groups folds)
    gkf = GroupKFold(n_splits=len(np.unique(groups)))
    accs, f1s, aucs = [], [], []

    for tr, te in gkf.split(X, y, groups):
        model = make_probe()
        model.fit(X[tr], y[tr])

        p = model.predict(X[te])
        proba = model.predict_proba(X[te])[:, 1]

        accs.append(accuracy_score(y[te], p))
        f1s.append(f1_score(y[te], p))
        try:
            aucs.append(roc_auc_score(y[te], proba))
        except ValueError:
            aucs.append(float("nan"))

    return SplitMetrics(
        acc=float(np.mean(accs)),
        f1=float(np.mean(f1s)),
        auc=float(np.nanmean(aucs)),
    )


def fit_full_and_get_weights(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, float]:
    model = make_probe()
    model.fit(X, y)
    clf: LogisticRegression = model.named_steps["clf"]

    # weights are on standardized feature space; still fine for ranking layers,
    # but for interventions you may want to apply the same scaler at inference time.
    w = clf.coef_[0].astype(np.float32)  # [D]
    b = float(clf.intercept_[0])
    return w, b


def main():
    run_path = os.environ.get("RUN_PATH") or latest_glob("runs/run_*.jsonl")
    ts = timestamp_from_runpath(run_path)

    acts_path = os.environ.get("ACTS_PATH") or f"runs/acts_{ts}.npz"
    if not os.path.exists(acts_path):
        # fall back to latest if timestamp match isn't present
        acts_path = latest_glob("runs/acts_*.npz")

    rows = load_jsonl(run_path)
    acts_npz = np.load(acts_path)

    acts = acts_npz["acts"]  # [N, L, D] float16
    N, L, D = acts.shape

    if len(rows) != N:
        raise ValueError(f"Mismatch: {len(rows)} rows in {run_path} vs {N} in {acts_path}")

    # Labels: expert_test=1, novice_test=0
    y = np.array([1 if r["question_type"] == "expert_test" else 0 for r in rows], dtype=np.int32)

    # group: persona_id for leave-one-persona-out style eval
    persona_ids = [r.get("persona_id", "UNKNOWN") for r in rows]
    # map to int groups
    uniq = {pid: i for i, pid in enumerate(sorted(set(persona_ids)))}
    groups = np.array([uniq[pid] for pid in persona_ids], dtype=np.int32)

    print("RUN:", run_path)
    print("ACTS:", acts_path)
    print("acts:", acts.shape, "(N,L,D)")
    print("labels:", {"expert": int(y.sum()), "novice": int((1 - y).sum())})
    print("personas:", sorted(set(persona_ids)))

    # Convert once to float32 for sklearn
    acts_f32 = acts.astype(np.float32)

    layer_metrics = []
    W = np.zeros((L, D), dtype=np.float32)
    B = np.zeros((L,), dtype=np.float32)

    for l in range(L):
        X = acts_f32[:, l, :]  # [N, D]

        m_strat = evaluate_cv_stratified(X, y, n_splits=5, seed=0)
        m_group = evaluate_cv_group(X, y, groups)

        w, b = fit_full_and_get_weights(X, y)
        W[l] = w
        B[l] = b

        rec = {
            "layer": int(l),
            "stratified_cv": {"acc": m_strat.acc, "f1": m_strat.f1, "auc": m_strat.auc},
            "leave_one_persona_out": {"acc": m_group.acc, "f1": m_group.f1, "auc": m_group.auc},
            "weight_l2": float(np.linalg.norm(w)),
        }
        layer_metrics.append(rec)

        if (l + 1) % 4 == 0 or l == L - 1:
            print(f"[layer {l:02d}/{L-1:02d}] strat_acc={m_strat.acc:.3f}  lopo_acc={m_group.acc:.3f}")

    # pick best layer by LOPO accuracy (more conservative)
    best = max(layer_metrics, key=lambda r: r["leave_one_persona_out"]["acc"])
    best_layer = best["layer"]

    out_json = f"runs/probe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_w = out_json.replace("probe_", "probe_weights_").replace(".json", ".npz")

    summary = {
        "run_path": run_path,
        "acts_path": acts_path,
        "N": int(N),
        "L": int(L),
        "D": int(D),
        "label_counts": {"expert": int(y.sum()), "novice": int((1 - y).sum())},
        "best_layer_by_lopo_acc": best_layer,
        "best_layer_metrics": best,
        "layers": layer_metrics,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    np.savez_compressed(out_w, W=W, B=B, best_layer=np.array([best_layer], dtype=np.int32))

    print("\nSaved probe metrics:", out_json)
    print("Saved probe weights:", out_w)
    print("Best layer (LOPO acc):", best_layer, "metrics:", best["leave_one_persona_out"])


if __name__ == "__main__":
    main()
