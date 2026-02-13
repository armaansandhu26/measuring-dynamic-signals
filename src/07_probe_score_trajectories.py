# src/07_probe_score_trajectories.py
#
# Compute probe-score trajectories across multiple activation "timepoints"
# (acts_evidence_end, acts_reverse_end, acts_last) for one or more layers,
# and also compute delta plots (P_last - P_evidence_end) to visualize learning.
#
# ✅ Defaults:
#   - picks latest runs/run_*.jsonl, runs/acts_*.npz, runs/probe_matched_weights_*.npz
#   - writes everything into outputs/
#
# Inputs (optional env):
#   RUN_PATH=...
#   ACTS_PATH=...
#   PROBE_WEIGHTS_PATH=...
#   ACT_KEYS=acts_evidence_end,acts_reverse_end,acts_last
#   LAYERS=best,2,8,16          # can include "best"
#   FILTER_DOMAIN=calculus
#   FILTER_QID=calculus_q0
#
# Outputs (in outputs/):
#   - trajectories_<ts>.csv                      (per-row scores for all requested layers/timepoints)
#   - trajectories_summary_<ts>.csv              (mean +/- stderr by condition x act_key x layer)
#   - trajectories_delta_summary_<ts>.csv        (mean +/- stderr for delta=P_last-P_evidence_end)
#   - trajectories_layers_<ts>.png               (subplots: trajectories per layer)
#   - trajectories_delta_<ts>.png                (delta vs layer for each condition)
#
import csv
import os
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from utils import latest_glob, load_jsonl, parse_csv_env, stderr, is_all_nan_vec, ensure_dir


def sigmoid_scalar(x: float) -> float:
    """Stable sigmoid for scalar values."""
    if x > 50:
        return 1.0
    if x < -50:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-x)))


def resolve_layers(layers_spec: List[str], best_layer: int) -> List[int]:
    out: List[int] = []
    for s in layers_spec:
        if s.lower() == "best":
            out.append(int(best_layer))
        else:
            out.append(int(s))
    # de-dup, preserve order
    seen = set()
    dedup = []
    for l in out:
        if l not in seen:
            seen.add(l)
            dedup.append(l)
    return dedup


def main():
    # pick latest by default (no hardcoding)
    run_path = os.environ.get("RUN_PATH") or latest_glob("runs/run_*.jsonl")
    acts_path = os.environ.get("ACTS_PATH") or latest_glob("runs/acts_*.npz")
    probe_w_path = os.environ.get("PROBE_WEIGHTS_PATH") or latest_glob("runs/probe_matched_weights_*.npz")

    # act keys + layers
    act_keys = parse_csv_env("ACT_KEYS", "acts_evidence_end,acts_reverse_end,acts_last")
    layers_spec = parse_csv_env("LAYERS", "best,2,8,16")

    # optional filters
    filter_domain = os.environ.get("FILTER_DOMAIN")
    filter_qid = os.environ.get("FILTER_QID")

    # outputs folder
    out_dir = os.environ.get("OUT_DIR", "outputs")
    ensure_dir(out_dir)

    rows = load_jsonl(run_path)
    npz = np.load(acts_path)

    missing = [k for k in act_keys if k not in npz.files]
    if missing:
        raise ValueError(
            f"Missing ACT_KEYS in {acts_path}: {missing}. Available keys: {list(npz.files)}"
        )

    # Load probe weights
    p = np.load(probe_w_path)
    if "W" not in p.files or "B" not in p.files:
        raise ValueError(f"{probe_w_path} must contain W and B. Found: {list(p.files)}")
    W = p["W"].astype(np.float32)  # [L_probe, D]
    B = p["B"].astype(np.float32)  # [L_probe]
    best_layer = int(p["best_layer"][0]) if "best_layer" in p.files else 0

    layers = resolve_layers(layers_spec, best_layer)

    # Infer shapes
    acts0 = npz[act_keys[0]]
    if acts0.ndim != 3:
        raise ValueError(f"Expected acts array [N,L,D], got {act_keys[0]} shape {acts0.shape}")
    N, L_acts, D_acts = acts0.shape

    if len(rows) != N:
        raise ValueError(f"Row count mismatch: run has {len(rows)} rows, acts has N={N}")

    if W.shape[1] != D_acts:
        raise ValueError(f"Probe D mismatch: W has D={W.shape[1]}, acts has D={D_acts}")

    for l in layers:
        if l < 0 or l >= L_acts:
            raise ValueError(f"Requested layer={l}, but acts has L={L_acts}")
        if l >= W.shape[0]:
            raise ValueError(f"Requested layer={l}, but probe has L={W.shape[0]}")

    # Load acts arrays once (speed)
    acts_by_key: Dict[str, np.ndarray] = {k: npz[k] for k in act_keys}

    # Per-row scores for all requested layers/timepoints
    out_rows: List[Dict[str, Any]] = []

    # also collect summary stats
    # (condition, act_key, layer) -> list of prob
    agg_probs: Dict[Tuple[str, str, int], List[float]] = {}
    agg_valid: Dict[Tuple[str, str, int], Tuple[int, int]] = {}  # (n_total, n_valid)

    # delta stats (condition, layer) -> list of delta
    delta_probs: Dict[Tuple[str, int], List[float]] = {}
    delta_valid: Dict[Tuple[str, int], Tuple[int, int]] = {}

    # Need evidence_end + last for delta
    need_delta = ("acts_evidence_end" in act_keys) and ("acts_last" in act_keys)

    for i, meta in enumerate(rows):
        cond = meta.get("condition", "UNKNOWN")
        qid = meta.get("question_id", "UNKNOWN_Q")
        dom = meta.get("target_domain", "UNKNOWN_DOM")
        pid = meta.get("persona_id", "UNKNOWN_P")
        rep = meta.get("rep", -1)
        plen = int(meta.get("prompt_len_tokens", 0))

        if filter_domain and dom != filter_domain:
            continue
        if filter_qid and qid != filter_qid:
            continue

        for layer in layers:
            # per-timepoint
            for k in act_keys:
                x = acts_by_key[k][i, layer, :].astype(np.float32)  # [D]

                is_valid = 1
                nan_reason = ""
                if is_all_nan_vec(x):
                    is_valid = 0
                    nan_reason = "all_nan_vector"

                if is_valid:
                    score = float(np.dot(W[layer], x) + B[layer])
                    prob = sigmoid_scalar(score)
                else:
                    score = float("nan")
                    prob = float("nan")

                out_rows.append(
                    {
                        "row_idx": i,
                        "persona_id": pid,
                        "rep": rep,
                        "condition": cond,
                        "target_domain": dom,
                        "question_id": qid,
                        "act_key": k,
                        "layer": layer,
                        "score_logit": score,
                        "score_prob_expert": prob,
                        "prompt_len_tokens": plen,
                        "is_valid": is_valid,
                        "nan_reason": nan_reason,
                    }
                )

                key = (cond, k, layer)
                n_total, n_valid = agg_valid.get(key, (0, 0))
                n_total += 1
                if is_valid:
                    n_valid += 1
                    agg_probs.setdefault(key, []).append(prob)
                agg_valid[key] = (n_total, n_valid)

            # delta = last - evidence_end (only if both keys exist)
            if need_delta:
                x_e = acts_by_key["acts_evidence_end"][i, layer, :].astype(np.float32)
                x_l = acts_by_key["acts_last"][i, layer, :].astype(np.float32)

                is_valid_delta = 1
                nan_reason_delta = ""
                if is_all_nan_vec(x_e):
                    is_valid_delta = 0
                    nan_reason_delta = "evidence_end_all_nan"
                if is_all_nan_vec(x_l):
                    is_valid_delta = 0
                    nan_reason_delta = (nan_reason_delta + "|last_all_nan").strip("|")

                if is_valid_delta:
                    s_e = float(np.dot(W[layer], x_e) + B[layer])
                    s_l = float(np.dot(W[layer], x_l) + B[layer])
                    p_e = sigmoid_scalar(s_e)
                    p_l = sigmoid_scalar(s_l)
                    d = float(p_l - p_e)
                else:
                    d = float("nan")

                dkey = (cond, layer)
                dt, dv = delta_valid.get(dkey, (0, 0))
                dt += 1
                if is_valid_delta:
                    dv += 1
                    delta_probs.setdefault(dkey, []).append(d)
                delta_valid[dkey] = (dt, dv)

    if not out_rows:
        raise ValueError("No rows selected (check FILTER_DOMAIN / FILTER_QID).")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_csv = os.environ.get("OUT_CSV") or os.path.join(out_dir, f"trajectories_{ts}.csv")
    out_sum = os.environ.get("OUT_SUMMARY_CSV") or os.path.join(out_dir, f"trajectories_summary_{ts}.csv")
    out_delta_sum = os.environ.get("OUT_DELTA_SUMMARY_CSV") or os.path.join(out_dir, f"trajectories_delta_summary_{ts}.csv")
    out_layers_png = os.environ.get("OUT_LAYERS_PNG") or os.path.join(out_dir, f"trajectories_layers_{ts}.png")
    out_delta_png = os.environ.get("OUT_DELTA_PNG") or os.path.join(out_dir, f"trajectories_delta_{ts}.png")

    # Write per-row CSV
    fieldnames = list(out_rows[0].keys())
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=fieldnames)
        wcsv.writeheader()
        for r in out_rows:
            wcsv.writerow(r)

    # Summary CSV: mean +/- stderr by (condition, act_key, layer)
    summary_rows = []
    for (cond, k, layer) in sorted(agg_valid.keys(), key=lambda x: (x[2], x[0], x[1])):
        n_total, n_valid = agg_valid[(cond, k, layer)]
        vals = np.array(agg_probs.get((cond, k, layer), []), dtype=np.float32)
        summary_rows.append(
            {
                "condition": cond,
                "act_key": k,
                "layer": int(layer),
                "n_total": int(n_total),
                "n_valid": int(n_valid),
                "mean_prob_expert": float(np.mean(vals)) if len(vals) else float("nan"),
                "stderr_prob_expert": stderr(vals) if len(vals) else float("nan"),
            }
        )

    with open(out_sum, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        wcsv.writeheader()
        for r in summary_rows:
            wcsv.writerow(r)

    # Delta summary CSV (if possible)
    delta_summary_rows = []
    if need_delta:
        for (cond, layer) in sorted(delta_valid.keys(), key=lambda x: (x[1], x[0])):
            n_total, n_valid = delta_valid[(cond, layer)]
            vals = np.array(delta_probs.get((cond, layer), []), dtype=np.float32)
            delta_summary_rows.append(
                {
                    "condition": cond,
                    "layer": int(layer),
                    "n_total": int(n_total),
                    "n_valid": int(n_valid),
                    "mean_delta_prob_expert": float(np.mean(vals)) if len(vals) else float("nan"),
                    "stderr_delta_prob_expert": stderr(vals) if len(vals) else float("nan"),
                }
            )

        with open(out_delta_sum, "w", newline="", encoding="utf-8") as f:
            wcsv = csv.DictWriter(f, fieldnames=list(delta_summary_rows[0].keys()))
            wcsv.writeheader()
            for r in delta_summary_rows:
                wcsv.writerow(r)

    # ---------- Plot 1: trajectories per layer (subplots) ----------
    # Build lookup (condition, act_key, layer) -> (mean, stderr)
    mean_lookup = {(r["condition"], r["act_key"], int(r["layer"])): r for r in summary_rows}

    # list of conditions appearing
    conds = sorted({r["condition"] for r in summary_rows})

    x = np.arange(len(act_keys))
    n_layers_plot = len(layers)
    # choose a reasonable grid
    ncols = 2 if n_layers_plot > 1 else 1
    nrows = int(np.ceil(n_layers_plot / ncols))

    fig = plt.figure(figsize=(6 * ncols, 4.5 * nrows))
    for idx, layer in enumerate(layers):
        ax = fig.add_subplot(nrows, ncols, idx + 1)
        for cond in conds:
            means = []
            errs = []
            for k in act_keys:
                r = mean_lookup.get((cond, k, layer))
                if r is None:
                    means.append(np.nan)
                    errs.append(np.nan)
                else:
                    means.append(r["mean_prob_expert"])
                    errs.append(r["stderr_prob_expert"])
            ax.errorbar(x, means, yerr=errs, marker="o", capsize=3, label=cond)
        ax.set_xticks(x)
        ax.set_xticklabels(act_keys, rotation=20, ha="right")
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel("Probe score (P(expert))")
        ax.set_title(f"layer={layer}")
        ax.legend()

    fig.suptitle("Probe score trajectories (per layer)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_layers_png, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # ---------- Plot 2: delta vs layer ----------
    if need_delta and delta_summary_rows:
        # lookup (cond, layer) -> (mean_delta, stderr)
        d_lookup = {(r["condition"], int(r["layer"])): r for r in delta_summary_rows}

        fig2 = plt.figure(figsize=(7, 4.5))
        ax2 = fig2.add_subplot(1, 1, 1)
        xs = np.array(layers, dtype=np.int32)

        for cond in sorted({r["condition"] for r in delta_summary_rows}):
            ys = []
            es = []
            for layer in layers:
                r = d_lookup.get((cond, layer))
                ys.append(r["mean_delta_prob_expert"] if r else np.nan)
                es.append(r["stderr_delta_prob_expert"] if r else np.nan)
            ax2.errorbar(xs, ys, yerr=es, marker="o", capsize=3, label=cond)

        ax2.axhline(0.0, linewidth=1)
        ax2.set_xlabel("Layer")
        ax2.set_ylabel("Δ Probe score = P_last - P_evidence_end")
        ax2.set_title("Learning signal (delta) vs layer")
        ax2.legend()
        fig2.tight_layout()
        fig2.savefig(out_delta_png, dpi=200, bbox_inches="tight")
        plt.close(fig2)

    print("RUN:", run_path)
    print("ACTS:", acts_path)
    print("PROBE:", probe_w_path)
    print("ACT_KEYS:", act_keys)
    print("LAYERS:", layers_spec, "=> resolved:", layers, "| best_layer:", best_layer)
    if filter_domain:
        print("FILTER_DOMAIN:", filter_domain)
    if filter_qid:
        print("FILTER_QID:", filter_qid)

    print("\nWrote per-row trajectories:", out_csv)
    print("Wrote summary:", out_sum)
    if need_delta:
        print("Wrote delta summary:", out_delta_sum)
        print("Wrote delta plot:", out_delta_png)
    print("Wrote trajectories plot:", out_layers_png)


if __name__ == "__main__":
    main()
