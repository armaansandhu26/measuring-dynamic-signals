# src/02_run_and_save_activations.py
import os
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from utils import latest_glob, load_jsonl


MODEL_ID = os.environ.get("LOCAL_MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")

# generation params (kept, but generation can be skipped)
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "120"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.7"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
SEED = int(os.environ.get("SEED", "0"))

# IMPORTANT: default to skipping generation on MPS (too slow); you can override with SKIP_GENERATION=0
SKIP_GENERATION = int(os.environ.get("SKIP_GENERATION", "1"))

# Markers (MUST match dataset exactly)
# Your dataset shows "<EVIDENCE_END>" and "<REVERSE_END>"
MARK_EVIDENCE_END = os.environ.get("MARK_EVIDENCE_END", "<EVIDENCE_END>")
MARK_REVERSE_END = os.environ.get("MARK_REVERSE_END", "<REVERSE_END>")
MARK_FINAL_Q = os.environ.get("MARK_FINAL_Q", "<FINAL_Q>")  # optional; ok if not present


def to_prompt(tokenizer, messages: List[dict]) -> str:
    """
    Llama-3.1 Instruct expects chat template formatting.
    We build a prompt that ends with an assistant generation prompt.
    """
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )


@torch.no_grad()
def forward_hidden_states(model, tokenizer, prompt: str):
    """
    Returns:
      - input_ids (torch.LongTensor) [1, T]
      - attention_mask [1, T] or None
      - hidden_states: tuple length (n_layers+1) with tensors [1, T, D]
        where hidden_states[0] is embeddings, and hidden_states[1:] are transformer layers
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    out = model(
        **inputs,
        output_hidden_states=True,
        use_cache=False,
    )
    return inputs["input_ids"], inputs.get("attention_mask", None), out.hidden_states


@torch.no_grad()
def generate_answer(model, tokenizer, prompt: str) -> str:
    """
    NOTE: On MPS this can be extremely slow. Only call if SKIP_GENERATION=0.
    """
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    model.config.use_cache = True

    gen = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=(TEMPERATURE > 0),
        temperature=TEMPERATURE,
        top_p=TOP_P,
        pad_token_id=tokenizer.eos_token_id,
    )

    prompt_len = inputs["input_ids"].shape[1]
    new_tokens = gen[0, prompt_len:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def find_subsequence(haystack: List[int], needle: List[int]) -> Optional[int]:
    """
    Returns the start index where needle occurs in haystack, else None.
    """
    n = len(needle)
    if n == 0:
        return None
    for i in range(0, len(haystack) - n + 1):
        if haystack[i : i + n] == needle:
            return i
    return None


def find_marker_span(
    input_ids_1d: List[int], tokenizer, marker_text: str
) -> Optional[Tuple[int, int]]:
    """
    Find a marker span (start_idx, end_idx inclusive) in the prompt tokens.
    We try a few whitespace variants because chat templates often introduce
    leading whitespace/newlines around user text.

    Returns None if not found.
    """
    variants = [marker_text, " " + marker_text, "\n" + marker_text]
    for v in variants:
        mid = tokenizer(v, add_special_tokens=False).input_ids
        start = find_subsequence(input_ids_1d, mid)
        if start is not None:
            end = start + len(mid) - 1
            return start, end
    return None


def marker_positions(input_ids_1d: List[int], tokenizer) -> Dict[str, int]:
    """
    Locate markers in tokenized prompt (input_ids list).

    We store:
      - <name>_start : start token index of the marker
      - <name>_end   : end token index of the marker (inclusive)
      - <name>_pre   : token index just BEFORE marker begins (state "right after block")
    """
    specs = {
        "evidence_end": MARK_EVIDENCE_END,
        "reverse_end": MARK_REVERSE_END,
        "final_q": MARK_FINAL_Q,  # optional
    }

    out: Dict[str, int] = {}
    for name, text in specs.items():
        span = find_marker_span(input_ids_1d, tokenizer, text)
        if span is None:
            continue
        start, end = span
        out[f"{name}_start"] = int(start)
        out[f"{name}_end"] = int(end)
        out[f"{name}_pre"] = int(max(0, start - 1))
    return out


def grab_layer_acts_at_t(hidden_states, t_idx: int) -> np.ndarray:
    """
    hidden_states: tuple of length (n_layers+1): [embeddings] + layers
    Returns float16 acts for real transformer layers ONLY: shape [L, D]
    """
    layers = hidden_states[1:]  # exclude embeddings at index 0
    L = len(layers)
    D = layers[-1].shape[-1]
    # clamp to valid range
    T = layers[-1].shape[1]
    t_idx = max(0, min(int(t_idx), T - 1))

    out = np.empty((L, D), dtype=np.float16)
    for l, h in enumerate(layers):
        out[l] = h[0, t_idx, :].detach().to("cpu", dtype=torch.float16).numpy()
    return out


def main():
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    os.makedirs("runs", exist_ok=True)

    dataset_path = os.environ.get("DATASET_PATH") or latest_glob("data/dataset_*.jsonl")
    rows = load_jsonl(dataset_path)

    print("MODEL_ID:", MODEL_ID)
    print("DATASET:", dataset_path)
    print("N rows:", len(rows))
    print("SKIP_GENERATION:", SKIP_GENERATION)
    print("Markers:", {"EVIDENCE_END": MARK_EVIDENCE_END, "REVERSE_END": MARK_REVERSE_END, "FINAL_Q": MARK_FINAL_Q})

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, use_fast=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16,
        device_map=None,  # disables accelerate auto-offload
    )
    model.to("mps")
    model.eval()

    p = next(model.parameters())
    print("MPS available:", torch.backends.mps.is_available())
    print("param device:", p.device, "dtype:", p.dtype)
    print("approx params (B):", round(sum(x.numel() for x in model.parameters()) / 1e9, 2))

    # warm-up to get L, D
    first_prompt = to_prompt(tokenizer, rows[0]["messages"])
    input_ids0, _, hs0 = forward_hidden_states(model, tokenizer, first_prompt)
    L = len(hs0) - 1  # real transformer layers only
    D = hs0[-1].shape[-1]
    print("Detected layers L:", L, "hidden size D:", D)

    N = len(rows)

    # Multi-timestamp arrays
    acts_last = np.zeros((N, L, D), dtype=np.float16)
    acts_evidence_end = np.full((N, L, D), np.nan, dtype=np.float16)
    acts_reverse_end = np.full((N, L, D), np.nan, dtype=np.float16)

    out_jsonl = f"runs/run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    out_npz = out_jsonl.replace("run_", "acts_").replace(".jsonl", ".npz")

    t_start = time.time()

    with open(out_jsonl, "w", encoding="utf-8") as f_out:
        for i, r in enumerate(rows):
            prompt = to_prompt(tokenizer, r["messages"])

            t0 = time.time()
            if i == 0:
                print("ROW0: starting forward_hidden_states")

            input_ids, _, hidden_states = forward_hidden_states(model, tokenizer, prompt)

            if i == 0:
                print("ROW0: forward_hidden_states done")

            prompt_len = int(input_ids.shape[1])
            last_pos = prompt_len - 1

            ids_list = input_ids[0].tolist()
            mpos = marker_positions(ids_list, tokenizer)

            # save activations
            acts_last[i] = grab_layer_acts_at_t(hidden_states, last_pos)

            # IMPORTANT: use *_pre (token before marker) as the snapshot point
            if "evidence_end_pre" in mpos:
                acts_evidence_end[i] = grab_layer_acts_at_t(hidden_states, mpos["evidence_end_pre"])
            if "reverse_end_pre" in mpos:
                acts_reverse_end[i] = grab_layer_acts_at_t(hidden_states, mpos["reverse_end_pre"])

            answer = ""
            if not SKIP_GENERATION:
                if i == 0:
                    print("ROW0: starting generate")
                answer = generate_answer(model, tokenizer, prompt)
                if i == 0:
                    print("ROW0: generate done")

            latency = round(time.time() - t0, 3)

            # Carry through ALL dataset metadata (critical)
            rec = {
                **{k: v for k, v in r.items() if k != "messages"},
                "row_idx": i,
                "model_id": MODEL_ID,
                "seed": SEED,
                "temperature": TEMPERATURE,
                "top_p": TOP_P,
                "max_new_tokens": MAX_NEW_TOKENS,
                "skip_generation": SKIP_GENERATION,
                "prompt_len_tokens": prompt_len,
                "marker_pos": mpos,
                "latency_s": latency,
                "output": answer,
                "output_words": len(answer.split()) if answer else 0,
            }

            f_out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f_out.flush()

            if (i + 1) % 5 == 0:
                elapsed = round(time.time() - t_start, 1)
                print(f"[{i+1:03d}/{N}] done  elapsed={elapsed}s  last_latency={latency}s")

    np.savez_compressed(
        out_npz,
        acts_last=acts_last,
        acts_evidence_end=acts_evidence_end,
        acts_reverse_end=acts_reverse_end,
        L=np.array([L], dtype=np.int32),
        D=np.array([D], dtype=np.int32),
    )

    print("\nWrote outputs:", out_jsonl)
    print("Wrote activations:", out_npz)
    print("acts_last shape:", acts_last.shape, "(N, L, D)")
    print("acts_evidence_end shape:", acts_evidence_end.shape, "(N, L, D)")
    print("acts_reverse_end shape:", acts_reverse_end.shape, "(N, L, D)")
    print("\nSanity: marker_pos example (row0) should include evidence_end_* and (for ctx_learn) reverse_end_*.")


if __name__ == "__main__":
    main()
