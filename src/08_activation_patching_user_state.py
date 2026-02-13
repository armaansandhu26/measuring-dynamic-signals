# src/08_activation_patching_user_state.py
#
# Activation patching test: does the "user expertise" representation causally matter?
#
# We find matched expert/novice pairs by question_id, then:
# 1) Run expert forward pass, capture hidden states
# 2) Run novice forward pass, capture hidden states (baseline)
# 3) Run novice forward pass WITH PATCH:
#       at patch_layer Lp, token t = CAPTURE_TOKEN_SITE,
#       replace hidden[t] with expert hidden[t] from same layer
# 4) Compute probe P(expert) across layers at token t (same token index)
#
# Outputs:
#  - outputs/patching_rows_<ts>.csv
#  - outputs/patching_summary_<ts>.csv
#  - outputs/patching_effect_lastlayer_<ts>.png
#  - outputs/patching_effect_patchlayer_<ts>.png
#
# Env knobs:
#   LOCAL_MODEL_ID=meta-llama/Llama-3.1-8B-Instruct
#   RUN_PATH=runs/run_*.jsonl
#   PROBE_WEIGHTS_PATH=runs/probe_matched_weights_*.npz
#   DATASET_PATH=data/dataset_matched_*.jsonl   # required (run jsonl has no messages)
#   N_PAIRS=20
#   PATCH_LAYERS=3,5,8,16
#   CAPTURE_TOKEN=evidence_end_start   # recommended; or evidence_end_pre / last
#   POS_COND=ctx_expert
#   NEG_COND=ctx_novice
#   DEBUG=1                            # prints hook + diff diagnostics
#
# Notes:
# - Uses HF forward hook on model.model.layers[patch_layer] (Llama-like models).
# - Summarizes Δ at:
#     (a) patched layer Lp (sanity; should be non-zero if patch applied AND probe reads that token),
#     (b) last layer (propagation),
#     (c) best_layer (kept for reference).
#
# Recommended first run:
#   DATASET_PATH=... N_PAIRS=1 PATCH_LAYERS=5 CAPTURE_TOKEN=evidence_end_start DEBUG=1 \
#   python src/08_activation_patching_user_state.py

import csv
import os
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt
from transformers import AutoModelForCausalLM, AutoTokenizer

from utils import latest_glob, load_jsonl, parse_csv_env, ensure_dir, stderr


# ---- Marker logic compatible with your 02_run_and_save_activations.py ----
MARK_EVIDENCE_END = os.environ.get("MARK_EVIDENCE_END")
MARK_REVERSE_END = os.environ.get("MARK_REVERSE_END")
MARK_FINAL_Q = os.environ.get("MARK_FINAL_Q")  # optional


def to_prompt(tokenizer, messages: List[dict]) -> str:
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def find_subsequence(haystack: List[int], needle: List[int]) -> Optional[int]:
    n = len(needle)
    if n == 0:
        return None
    for i in range(0, len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i
    return None


def find_marker_span(input_ids_1d: List[int], tokenizer, marker_text: str) -> Optional[Tuple[int, int]]:
    variants = [marker_text, " " + marker_text, "\n" + marker_text]
    for v in variants:
        mid = tokenizer(v, add_special_tokens=False).input_ids
        start = find_subsequence(input_ids_1d, mid)
        if start is not None:
            end = start + len(mid) - 1
            return start, end
    return None


def detect_marker_in_messages(messages: List[dict], marker_name: str) -> Optional[str]:
    patterns = [
        f"[[{marker_name}]]",
        f"<{marker_name}>",
        f"[{marker_name}]",
    ]
    for msg in messages:
        content = str(msg.get("content", ""))
        for pattern in patterns:
            if pattern in content:
                return pattern
    return None


def marker_positions(
    input_ids_1d: List[int],
    tokenizer,
    mark_evidence_end: str,
    mark_reverse_end: Optional[str] = None,
    mark_final_q: Optional[str] = None,
) -> Dict[str, int]:
    specs = {
        "evidence_end": mark_evidence_end,
        "reverse_end": mark_reverse_end,
        "final_q": mark_final_q,
    }
    out: Dict[str, int] = {}
    for name, text in specs.items():
        if text is None:
            continue
        span = find_marker_span(input_ids_1d, tokenizer, text)
        if span is None:
            continue
        start, end = span
        out[f"{name}_start"] = int(start)
        out[f"{name}_end"] = int(end)
        out[f"{name}_pre"] = int(max(0, start - 1))
    return out


# ---- Probe utils (matches your 07_probe_score_trajectories) ----
def sigmoid_scalar(x: float) -> float:
    if x > 50:
        return 1.0
    if x < -50:
        return 0.0
    return float(1.0 / (1.0 + np.exp(-x)))


def probe_probs_for_all_layers(
    hidden_states: Tuple[torch.Tensor, ...],
    token_idx: int,
    W: np.ndarray,
    B: np.ndarray,
) -> np.ndarray:
    """
    hidden_states: tuple length (L+1): embeddings + per-layer
    returns probs [L] for transformer layers only.
    """
    layers = hidden_states[1:]  # drop embeddings
    L = len(layers)
    token_idx = int(max(0, min(token_idx, layers[-1].shape[1] - 1)))

    probs = np.zeros((L,), dtype=np.float32)
    for l in range(L):
        x = layers[l][0, token_idx, :].detach().to("cpu", dtype=torch.float32).numpy()
        logit = float(np.dot(W[l], x) + B[l])
        probs[l] = sigmoid_scalar(logit)
    return probs


# ---- Activation patching ----
@torch.no_grad()
def forward_hidden_states_with_optional_patch(
    model,
    tokenizer,
    prompt: str,
    patch_layer: Optional[int] = None,
    patch_token: Optional[int] = None,
    patch_vec: Optional[torch.Tensor] = None,
    debug: bool = False,
):
    """
    Returns (input_ids, hidden_states) where hidden_states includes the effect of the patch.
    Patch: replace hidden state at (patch_layer, patch_token) with patch_vec.
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    hook_handle = None
    hook_called = {"ok": False}

    if patch_layer is not None and patch_token is not None and patch_vec is not None:
        try:
            layer_mod = model.model.layers[int(patch_layer)]
        except Exception as e:
            raise RuntimeError(
                "Could not access model.model.layers[patch_layer]. "
                "If your architecture differs, adjust hook target."
            ) from e

        t = int(patch_token)

        def hook_fn(module, inputs_, output):
            hook_called["ok"] = True

            # LlamaDecoderLayer can return either a tensor or a tuple depending on context
            # When called directly, it returns just the hidden states tensor
            # When called through the model wrapper, it may return a tuple
            if isinstance(output, tuple):
                h = output[0]
                rest = output[1:]
            elif isinstance(output, torch.Tensor):
                h = output
                rest = ()
            else:
                raise TypeError(f"Unexpected layer output type: {type(output)}")

            tt = max(0, min(t, h.shape[1] - 1))

            pv = patch_vec
            if pv.ndim == 1:
                pv2 = pv.view(1, 1, -1)
            elif pv.ndim == 3:
                pv2 = pv
            else:
                raise ValueError(f"patch_vec has unexpected ndim={pv.ndim}")

            # Replace
            h2 = h.clone()
            h2[:, tt : tt + 1, :] = pv2.to(h2.device, dtype=h2.dtype)

            # Return in the same format as input
            if isinstance(output, tuple):
                return (h2, *rest)
            else:
                return h2

        hook_handle = layer_mod.register_forward_hook(hook_fn)

    out = model(**inputs, output_hidden_states=True, use_cache=False)

    if hook_handle is not None:
        hook_handle.remove()
        if not hook_called["ok"]:
            raise RuntimeError(
                "Patch hook never fired. model.model.layers[...] is likely not the correct hook target "
                "for this model architecture."
            )
        if debug:
            print("      [debug] hook fired ✅", flush=True)

    return inputs["input_ids"], out.hidden_states


@dataclass
class Pair:
    qid: str
    expert_idx: int
    novice_idx: int


def find_matched_pairs(rows: List[dict], pos_cond: str, neg_cond: str) -> List[Pair]:
    by_qid: Dict[str, Dict[str, int]] = {}
    for i, r in enumerate(rows):
        qid = r.get("question_id")
        cond = r.get("condition")
        if qid is None or cond is None:
            continue
        if cond not in (pos_cond, neg_cond):
            continue
        by_qid.setdefault(str(qid), {})[cond] = i

    pairs: List[Pair] = []
    for qid, m in by_qid.items():
        if pos_cond in m and neg_cond in m:
            pairs.append(Pair(qid=qid, expert_idx=m[pos_cond], novice_idx=m[neg_cond]))
    return pairs


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    model_id = os.environ.get("LOCAL_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
    run_path = os.environ.get("RUN_PATH") or latest_glob("runs/run_*.jsonl")
    probe_w_path = os.environ.get("PROBE_WEIGHTS_PATH") or latest_glob("runs/probe_matched_weights_*.npz")

    # Dataset needed to rebuild prompts (run jsonl has no 'messages')
    dataset_path = os.environ.get("DATASET_PATH")
    if not dataset_path:
        dataset_path = latest_glob("data/dataset_matched_*.jsonl")
        if not os.path.exists(dataset_path):
            dataset_path = latest_glob("data/dataset_learning_*.jsonl")

    pos_cond = os.environ.get("POS_COND", "ctx_expert")
    neg_cond = os.environ.get("NEG_COND", "ctx_novice")

    n_pairs = int(os.environ.get("N_PAIRS", "20"))
    patch_layers = [int(x) for x in parse_csv_env("PATCH_LAYERS", "3,5,8,16")]
    capture_token_mode = os.environ.get("CAPTURE_TOKEN", "evidence_end_start").strip().lower()  # recommended
    debug = bool(int(os.environ.get("DEBUG", "0")))

    out_dir = os.environ.get("OUT_DIR", "outputs")
    ensure_dir(out_dir)

    rows = load_jsonl(run_path)
    dataset_rows = load_jsonl(dataset_path)

    # Build mapping run_idx -> messages by matching metadata
    dataset_by_key: Dict[Tuple[str, str, str, int], List[dict]] = {}
    for drow in dataset_rows:
        if "messages" not in drow:
            continue
        key = (
            str(drow.get("persona_id", "")),
            str(drow.get("condition", "")),
            str(drow.get("question_id", "")),
            int(drow.get("rep", -1)),
        )
        dataset_by_key[key] = drow["messages"]

    dataset_by_idx: Dict[int, List[dict]] = {}
    for i, rrow in enumerate(rows):
        key = (
            str(rrow.get("persona_id", "")),
            str(rrow.get("condition", "")),
            str(rrow.get("question_id", "")),
            int(rrow.get("rep", -1)),
        )
        if key in dataset_by_key:
            dataset_by_idx[i] = dataset_by_key[key]

    if len(dataset_by_idx) == 0:
        raise ValueError(
            f"Could not map any run rows to dataset messages.\n"
            f"RUN={run_path}\nDATASET={dataset_path}\n"
            "Check that dataset file is the exact one used to produce this run (same persona_id/condition/qid/rep)."
        )

    # Load probe weights
    p = np.load(probe_w_path)
    W = p["W"].astype(np.float32)
    B = p["B"].astype(np.float32)
    best_layer = int(p["best_layer"][0]) if "best_layer" in p.files else 0

    print("MODEL:", model_id)
    print("RUN:", run_path)
    print("DATASET:", dataset_path)
    print("PROBE:", probe_w_path, "| best_layer:", best_layer)
    print("CONDS:", pos_cond, "vs", neg_cond)
    print("PATCH_LAYERS:", patch_layers)
    print("CAPTURE_TOKEN:", capture_token_mode)
    print("DEBUG:", int(debug))

    # Auto-detect marker format if not set via env
    if MARK_EVIDENCE_END is None:
        sample_msgs = None
        for msgs in dataset_by_idx.values():
            if msgs:
                sample_msgs = msgs
                break
        if sample_msgs:
            detected = detect_marker_in_messages(sample_msgs, "EVIDENCE_END")
            if detected:
                mark_evidence_end = detected
                print(f"Auto-detected MARK_EVIDENCE_END: {mark_evidence_end}")
            else:
                mark_evidence_end = "<EVIDENCE_END>"
                print(f"Could not detect marker, using default: {mark_evidence_end}")
        else:
            mark_evidence_end = "<EVIDENCE_END>"
    else:
        mark_evidence_end = MARK_EVIDENCE_END

    mark_reverse_end = MARK_REVERSE_END if MARK_REVERSE_END is not None else "[[REVERSE_END]]"
    mark_final_q = MARK_FINAL_Q if MARK_FINAL_Q is not None else "[[FINAL_Q]]"

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map=None,
    )
    model.to("mps")
    model.eval()

    pairs = find_matched_pairs(rows, pos_cond=pos_cond, neg_cond=neg_cond)
    if not pairs:
        raise ValueError(f"No matched pairs found for {pos_cond} vs {neg_cond} by question_id.")

    pairs = sorted(pairs, key=lambda x: x.qid)[:n_pairs]
    print(f"Found {len(pairs)} pairs (using {len(pairs)}). Example qids:", [pp.qid for pp in pairs[:5]])

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_rows_csv = os.path.join(out_dir, f"patching_rows_{ts}.csv")
    out_sum_csv = os.path.join(out_dir, f"patching_summary_{ts}.csv")
    out_png_last = os.path.join(out_dir, f"patching_effect_lastlayer_{ts}.png")
    out_png_patch = os.path.join(out_dir, f"patching_effect_patchlayer_{ts}.png")

    records: List[dict] = []

    total_passes = len(pairs) * (2 + len(patch_layers))
    print(f"\nProcessing {len(pairs)} pairs × {len(patch_layers)} patch layers = {total_passes} forward passes...")
    print("(This may take a while - each forward pass takes time on MPS)\n")

    for pair_idx, pair in enumerate(pairs):
        print(f"  Pair {pair_idx + 1}/{len(pairs)}: {pair.qid}...", flush=True)

        msgsE = dataset_by_idx.get(pair.expert_idx)
        msgsN = dataset_by_idx.get(pair.novice_idx)
        if msgsE is None:
            raise ValueError(f"Missing messages for expert row_idx={pair.expert_idx}")
        if msgsN is None:
            raise ValueError(f"Missing messages for novice row_idx={pair.novice_idx}")

        promptE = to_prompt(tokenizer, msgsE)
        promptN = to_prompt(tokenizer, msgsN)

        idsE = tokenizer(promptE, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        idsN = tokenizer(promptN, return_tensors="pt", add_special_tokens=False)["input_ids"][0].tolist()
        mE = marker_positions(idsE, tokenizer, mark_evidence_end, mark_reverse_end, mark_final_q)
        mN = marker_positions(idsN, tokenizer, mark_evidence_end, mark_reverse_end, mark_final_q)

        if capture_token_mode == "last":
            tE = len(idsE) - 1
            tN = len(idsN) - 1
        else:
            # pick a stable site: evidence_end_start recommended
            key_map = {
                "evidence_end_start": "evidence_end_start",
                "evidence_end_pre": "evidence_end_pre",
                "evidence_end_end": "evidence_end_end",
            }
            if capture_token_mode not in key_map:
                raise ValueError("CAPTURE_TOKEN must be one of: evidence_end_start, evidence_end_pre, last")

            wanted = key_map[capture_token_mode]
            if wanted not in mE or wanted not in mN:
                print(f"    WARNING: Skipping pair {pair.qid} - missing {wanted} marker", flush=True)
                print(f"      mE keys: {list(mE.keys())}, mN keys: {list(mN.keys())}", flush=True)
                continue
            tE = mE[wanted]
            tN = mN[wanted]

        # 1) Expert run (no patch)
        t0 = time.time()
        _, hsE = forward_hidden_states_with_optional_patch(model, tokenizer, promptE, debug=debug)
        dt = time.time() - t0
        probsE = probe_probs_for_all_layers(hsE, tE, W, B)
        L_total = len(probsE)
        last_layer = L_total - 1
        print(f"    Expert forward: {dt:.2f}s (L={L_total})", flush=True)

        # 2) Novice baseline (no patch)
        t0 = time.time()
        _, hsN = forward_hidden_states_with_optional_patch(model, tokenizer, promptN, debug=debug)
        dt = time.time() - t0
        probsN = probe_probs_for_all_layers(hsN, tN, W, B)
        print(f"    Novice forward: {dt:.2f}s", flush=True)

        # 3) Patched novice runs
        for Lp in patch_layers:
            if (1 + Lp) >= len(hsE) or (1 + Lp) >= len(hsN):
                print(f"    WARNING: skipping patch layer {Lp} (out of range)", flush=True)
                continue

            tE_clamped = int(max(0, min(tE, hsE[1 + Lp].shape[1] - 1)))
            tN_clamped = int(max(0, min(tN, hsN[1 + Lp].shape[1] - 1)))

            # Debug: is there any difference to patch?
            if debug:
                diff = torch.norm(
                    hsE[1 + Lp][0, tE_clamped, :] - hsN[1 + Lp][0, tN_clamped, :]
                ).item()
                print(f"      [debug] pre-patch ||E-N|| at layer {Lp}: {diff:.6f}", flush=True)

            patch_vec = hsE[1 + Lp][0, tE_clamped, :].detach()

            t0 = time.time()
            _, hsNp = forward_hidden_states_with_optional_patch(
                model,
                tokenizer,
                promptN,
                patch_layer=Lp,
                patch_token=tN_clamped,
                patch_vec=patch_vec,
                debug=debug,
            )
            dt = time.time() - t0
            probsNp = probe_probs_for_all_layers(hsNp, tN, W, B)

            delta_best = float(probsNp[best_layer] - probsN[best_layer]) if best_layer < L_total else float("nan")
            delta_patch = float(probsNp[Lp] - probsN[Lp]) if Lp < L_total else float("nan")
            delta_last = float(probsNp[last_layer] - probsN[last_layer])

            print(f"    Patch L={Lp:02d}: {dt:.2f}s | Δpatch={delta_patch:.6f} Δlast={delta_last:.6f}", flush=True)

            rec = {
                "question_id": pair.qid,
                "expert_row_idx": pair.expert_idx,
                "novice_row_idx": pair.novice_idx,
                "capture_token_mode": capture_token_mode,
                "patch_layer": int(Lp),
                "best_layer": int(best_layer),
                "last_layer": int(last_layer),

                "p_expert_best": float(probsE[best_layer]),
                "p_novice_best": float(probsN[best_layer]),
                "p_patched_best": float(probsNp[best_layer]),
                "delta_best": delta_best,

                "p_expert_patchlayer": float(probsE[Lp]),
                "p_novice_patchlayer": float(probsN[Lp]),
                "p_patched_patchlayer": float(probsNp[Lp]),
                "delta_patch_layer": delta_patch,

                "p_expert_last": float(probsE[last_layer]),
                "p_novice_last": float(probsN[last_layer]),
                "p_patched_last": float(probsNp[last_layer]),
                "delta_last_layer": delta_last,

                "delta_by_layer": ",".join([f"{x:.6f}" for x in (probsNp - probsN)]),
                "novice_by_layer": ",".join([f"{x:.6f}" for x in probsN]),
                "patched_by_layer": ",".join([f"{x:.6f}" for x in probsNp]),
                "expert_by_layer": ",".join([f"{x:.6f}" for x in probsE]),
            }
            if debug:
                rec["debug_prepatch_norm_E_minus_N_at_Lp"] = float(
                    torch.norm(hsE[1 + Lp][0, tE_clamped, :] - hsN[1 + Lp][0, tN_clamped, :]).item()
                )

            records.append(rec)

        print(f"    Pair complete ({len(records)} records total)\n", flush=True)

    if not records:
        raise ValueError("No records produced. Likely missing markers or token indexing mismatch.")

    # Write per-example CSV
    with open(out_rows_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        wcsv.writeheader()
        for r in records:
            wcsv.writerow(r)

    # Summaries
    def summarize(field: str) -> List[dict]:
        by_layer: Dict[int, List[float]] = {}
        for r in records:
            by_layer.setdefault(int(r["patch_layer"]), []).append(float(r[field]))
        out = []
        for Lp, vals in sorted(by_layer.items()):
            arr = np.array(vals, dtype=np.float32)
            out.append(
                {
                    "metric": field,
                    "patch_layer": int(Lp),
                    "n": int(len(arr)),
                    "mean": float(np.mean(arr)),
                    "stderr": float(stderr(arr)),
                }
            )
        return out

    sum_rows = []
    sum_rows.extend(summarize("delta_patch_layer"))
    sum_rows.extend(summarize("delta_last_layer"))
    sum_rows.extend(summarize("delta_best"))

    with open(out_sum_csv, "w", newline="", encoding="utf-8") as f:
        wcsv = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        wcsv.writeheader()
        for r in sum_rows:
            wcsv.writerow(r)

    # Plots
    def plot_metric(metric: str, out_png: str, title: str, ylabel: str):
        rows_m = [r for r in sum_rows if r["metric"] == metric]
        xs = [r["patch_layer"] for r in rows_m]
        ys = [r["mean"] for r in rows_m]
        es = [r["stderr"] for r in rows_m]

        fig = plt.figure(figsize=(7, 4.5))
        ax = fig.add_subplot(1, 1, 1)
        ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3)
        ax.axhline(0.0, linewidth=1)
        ax.set_xlabel("Patch layer (Lp)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        fig.tight_layout()
        fig.savefig(out_png, dpi=200, bbox_inches="tight")
        plt.close(fig)

    plot_metric(
        "delta_last_layer",
        out_png_last,
        title=f"Patching effect at LAST layer (capture={capture_token_mode}, best_layer={best_layer})",
        ylabel="Δ last-layer probe = P_patched(last) - P_novice(last)",
    )
    plot_metric(
        "delta_patch_layer",
        out_png_patch,
        title=f"Patching effect at PATCHED layer (sanity check)",
        ylabel="Δ patched-layer probe = P_patched(Lp) - P_novice(Lp)",
    )

    print("Wrote:", out_rows_csv)
    print("Wrote:", out_sum_csv)
    print("Wrote:", out_png_last)
    print("Wrote:", out_png_patch)
    print("\nSummary (mean ± stderr):")
    for r in sum_rows:
        if r["metric"] in ("delta_last_layer", "delta_patch_layer"):
            print(r)


if __name__ == "__main__":
    main()
