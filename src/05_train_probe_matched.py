# src/05_train_probe_matched.py
#
# Trains linear probes on matched-question dataset.
#
# Supports multi-timestamp activations saved by 02_run_and_save_activations.py:
#   NPZ contains: acts_last, acts_evidence_end, acts_reverse_end
#
# Label modes:
#   LABEL_MODE=base   (default): ctx_expert vs ctx_novice
#   LABEL_MODE=reverse          : ctx_expert_then_reverse vs ctx_novice_then_reverse
#
# Key evaluation: GroupKFold by question_id (prevents leaking identical final question).
#
# Run examples:
#   DATASET_PATH=... python src/05_train_probe_matched.py
#   ACTS_KEY=acts_evidence_end DATASET_PATH=... python src/05_train_probe_matched.py
#   ACTS_KEY=acts_reverse_end  LABEL_MODE=reverse DATASET_PATH=... python src/05_train_probe_matched.py
#
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils import latest_glob, load_jsonl, timestamp_from_runpath


@dataclass
class SplitMetrics:
    acc: float
    f1: float
    auc: float


def make_probe() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", LogisticRegression(
                C=1.0,
                solver="lbfgs",
                max_iter=3000,
            )),
        ]
    )


def eval_groupkfold_by_question(X: np.ndarray, y: np.ndarray, q_groups: np.ndarray) -> SplitMetrics:
    """
    GroupKFold grouped by question_id.
    Uses min(5, n_groups) folds (and requires n_groups >= 2).
    """
    uniq = np.unique(q_groups)
    n_groups = int(len(uniq))
    n_splits = min(5, n_groups)
    if n_splits < 2:
        raise ValueError(f"Need at least 2 unique question_id groups for GroupKFold; got {n_groups}.")

    gkf = GroupKFold(n_splits=n_splits)
    accs, f1s, aucs = [], [], []

    for tr, te in gkf.split(X, y, groups=q_groups):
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
    w = clf.coef_[0].astype(np.float32)
    b = float(clf.intercept_[0])
    return w, b


def build_rowidx_to_dataset_fields(dataset_rows: List[Dict[str, Any]]) -> Dict[int, str]:
    """
    row_idx -> question_id
    Assumes dataset_rows[i] corresponds to row_idx=i in activations run.
    """
    m: Dict[int, str] = {}
    for i, r in enumerate(dataset_rows):
        qid = r.get("question_id")
        if qid is not None:
            m[i] = str(qid)
    return m


def get_question_id(run_row: Dict[str, Any], row_idx: int, rowidx_to_qid: Dict[int, str]) -> str:
    qid = run_row.get("question_id")
    if qid is None:
        qid = rowidx_to_qid.get(row_idx)
    if qid is None:
        raise ValueError(
            f"Missing question_id for row_idx={row_idx}. "
            f"Fix by using the updated 02_run_and_save_activations.py that copies dataset fields, "
            f"or set DATASET_PATH to the exact dataset used."
        )
    return str(qid)


def shuffle_labels_within_groups(y: np.ndarray, groups: np.ndarray, seed: int = 0) -> np.ndarray:
    """
    Sanity check: shuffle labels within each question_id group.
    Expected performance: ~0.5.
    """
    rng = np.random.default_rng(seed)
    y_shuf = y.copy()
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]
        y_shuf[idx] = rng.permutation(y_shuf[idx])
    return y_shuf


def nan_rows_mask(X3: np.ndarray) -> np.ndarray:
    """
    X3: [N, L, D]
    returns mask [N] where True means row has NO NaNs (usable).
    """
    return ~np.isnan(X3).any(axis=(1, 2))


def main():
    run_path = os.environ.get("RUN_PATH") or latest_glob("runs/run_*.jsonl")
    ts = timestamp_from_runpath(run_path)

    acts_path = os.environ.get("ACTS_PATH") or f"runs/acts_{ts}.npz"
    if not os.path.exists(acts_path):
        acts_path = latest_glob("runs/acts_*.npz")

    acts_key = os.environ.get("ACTS_KEY", "acts_last")
    label_mode = os.environ.get("LABEL_MODE", "base").strip().lower()

    rows = load_jsonl(run_path)
    acts_npz = np.load(acts_path)

    if acts_key not in acts_npz:
        raise KeyError(
            f"ACTS_KEY='{acts_key}' not found in {acts_path}. "
            f"Available keys: {list(acts_npz.keys())}"
        )

    acts = acts_npz[acts_key]  # [N, L, D]
    N, L, D = acts.shape

    if len(rows) != N:
        raise ValueError(f"Mismatch: {len(rows)} rows in {run_path} vs {N} in {acts_path}")

    # Optional dataset fallback for question_id (older runs)
    dataset_path = os.environ.get("DATASET_PATH")
    rowidx_to_qid: Dict[int, str] = {}
    if dataset_path:
        dataset_rows = load_jsonl(dataset_path)
        if len(dataset_rows) != N:
            raise ValueError(
                f"DATASET_PATH has {len(dataset_rows)} rows but activations have N={N}. "
                f"Make sure you're pointing to the exact dataset used to run activations."
            )
        rowidx_to_qid = build_rowidx_to_dataset_fields(dataset_rows)

    # Choose which conditions to compare
    if label_mode == "base":
        pos_cond, neg_cond = "ctx_expert", "ctx_novice"
    elif label_mode == "reverse":
        pos_cond, neg_cond = "ctx_expert_then_reverse", "ctx_novice_then_reverse"
    else:
        raise ValueError("LABEL_MODE must be 'base' or 'reverse'")

    # Filter rows by chosen conditions, and also drop NaN activation rows (important for acts_reverse_end)
    keep_idx: List[int] = []
    y_list: List[int] = []
    qid_list: List[str] = []

    # precompute NaN mask over all rows
    keepable = nan_rows_mask(acts.astype(np.float32))  # safe if float16 has NaNs too

    for i, r in enumerate(rows):
        cond = r.get("condition")
        if cond not in (pos_cond, neg_cond):
            continue
        if not keepable[i]:
            continue

        keep_idx.append(i)
        y_list.append(1 if cond == pos_cond else 0)
        qid_list.append(get_question_id(r, i, rowidx_to_qid))

    if len(keep_idx) == 0:
        raise ValueError(
            f"No rows kept. Check LABEL_MODE={label_mode}, ACTS_KEY={acts_key}, "
            "and confirm your dataset includes those conditions and markers."
        )

    keep_idx_arr = np.array(keep_idx, dtype=np.int32)
    y = np.array(y_list, dtype=np.int32)

    # Map question_id to integer groups
    uq = {qid: j for j, qid in enumerate(sorted(set(qid_list)))}
    q_groups = np.array([uq[qid] for qid in qid_list], dtype=np.int32)

    acts_f32 = acts.astype(np.float32)[keep_idx_arr]  # [N_kept, L, D]
    N2 = acts_f32.shape[0]

    # Prompt length baseline feature (1D)
    plen = np.array([rows[i].get("prompt_len_tokens", 0) for i in keep_idx], dtype=np.float32).reshape(-1, 1)

    print("RUN:", run_path)
    print("ACTS:", acts_path)
    print("ACTS_KEY:", acts_key)
    print("LABEL_MODE:", label_mode, f"({pos_cond} vs {neg_cond})")
    if dataset_path:
        print("DATASET:", dataset_path)
    print("acts_kept:", acts_f32.shape, "(N_kept,L,D)")
    print("labels:", {pos_cond: int(y.sum()), neg_cond: int((1 - y).sum())})
    print("unique question_ids:", len(uq), "example:", sorted(list(uq.keys()))[:5])

    if len(uq) < 2:
        raise ValueError(
            "Only 1 unique question_id detected. GroupKFold by question_id is impossible. "
            "Ensure your dataset has multiple question_ids and they were copied into run jsonl."
        )

    # Sanity check 1: prompt-length-only baseline
    m_len = eval_groupkfold_by_question(plen, y, q_groups)
    print("\nPrompt-length baseline (GroupKFold by question_id):",
          {"acc": m_len.acc, "f1": m_len.f1, "auc": m_len.auc})

    # Sanity check 2: label shuffle within question groups
    y_shuf = shuffle_labels_within_groups(y, q_groups, seed=0)

    layer_metrics: List[Dict[str, Any]] = []
    W = np.zeros((L, D), dtype=np.float32)
    B = np.zeros((L,), dtype=np.float32)

    best_real = (-1.0, -1)   # (acc, layer)
    best_shuf = (-1.0, -1)

    for l in range(L):
        X = acts_f32[:, l, :]  # [N_kept, D]

        m = eval_groupkfold_by_question(X, y, q_groups)
        m_shuf = eval_groupkfold_by_question(X, y_shuf, q_groups)

        w, b = fit_full_and_get_weights(X, y)
        W[l] = w
        B[l] = b

        rec = {
            "layer": int(l),
            "acts_key": acts_key,
            "label_mode": label_mode,
            "pos_cond": pos_cond,
            "neg_cond": neg_cond,
            "groupkfold_by_question": {"acc": m.acc, "f1": m.f1, "auc": m.auc},
            "groupkfold_by_question_shuffled": {"acc": m_shuf.acc, "f1": m_shuf.f1, "auc": m_shuf.auc},
            "weight_l2": float(np.linalg.norm(w)),
        }
        layer_metrics.append(rec)

        if m.acc > best_real[0]:
            best_real = (m.acc, l)
        if m_shuf.acc > best_shuf[0]:
            best_shuf = (m_shuf.acc, l)

        if (l + 1) % 4 == 0 or l == L - 1:
            print(
                f"[layer {l:02d}/{L-1:02d}] "
                f"acc={m.acc:.3f} auc={m.auc:.3f} | "
                f"shuf_acc={m_shuf.acc:.3f} shuf_auc={m_shuf.auc:.3f}"
            )

    best = max(layer_metrics, key=lambda r: r["groupkfold_by_question"]["acc"])
    best_layer = best["layer"]

    out_json = f"runs/probe_matched_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_w = out_json.replace("probe_matched_", "probe_matched_weights_").replace(".json", ".npz")

    summary = {
        "run_path": run_path,
        "acts_path": acts_path,
        "acts_key": acts_key,
        "label_mode": label_mode,
        "pos_cond": pos_cond,
        "neg_cond": neg_cond,
        "dataset_path": dataset_path,
        "N_kept": int(N2),
        "L": int(L),
        "D": int(D),
        "label_counts": {pos_cond: int(y.sum()), neg_cond: int((1 - y).sum())},
        "n_unique_questions": int(len(uq)),
        "prompt_len_baseline": {"acc": m_len.acc, "f1": m_len.f1, "auc": m_len.auc},
        "best_layer_by_question_acc": int(best_layer),
        "best_layer_metrics": best,
        "best_real_acc": {"acc": float(best_real[0]), "layer": int(best_real[1])},
        "best_shuffled_acc": {"acc": float(best_shuf[0]), "layer": int(best_shuf[1])},
        "layers": layer_metrics,
    }

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    np.savez_compressed(out_w, W=W, B=B, best_layer=np.array([best_layer], dtype=np.int32))

    print("\nSaved probe metrics:", out_json)
    print("Saved probe weights:", out_w)
    print("Best layer (real by-question acc):", best_layer, "metrics:", best["groupkfold_by_question"])
    print("Best shuffled acc:", summary["best_shuffled_acc"])
    print("Prompt-len baseline:", summary["prompt_len_baseline"])


if __name__ == "__main__":
    main()
