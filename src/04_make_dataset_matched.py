# src/04_make_dataset_matched.py
#
# v4 (final-form dataset for expensive activations):
# - HOLD FINAL QUESTION CONSTANT (matched per question_id)
# - Vary ONLY prior evidence about user skill
# - ADD MARKERS to support multi-timestamp activation saves later
# - ADD REVERSAL conditions for dynamic updating
# - TOKEN-LENGTH MATCH all conditions per (persona, domain, question_id, rep)
#
# Output rows contain:
#   - persona_id
#   - target_domain
#   - condition:
#       ctx_expert | ctx_novice | ctx_neutral |
#       ctx_expert_then_reverse | ctx_novice_then_reverse
#   - question_id
#   - question_text
#   - messages
#   - prompt_len_before_tokens (dict condition->len before padding)
#   - prompt_len_target_tokens (int)
#
# Run:
#   python src/04_make_dataset_matched.py
#
# Env vars:
#   MODEL_ID=meta-llama/Llama-3.1-8B-Instruct
#   N_REPS=2
#   N_PERSONAS=5
#   DOMAINS="calculus,python,cooking,history,gym"
#   QUESTIONS_PER_DOMAIN=2
#   INCLUDE_REVERSE=1   (default 1)
#
import json
import os
from datetime import datetime
from itertools import product
from typing import Dict, List

from transformers import AutoTokenizer

from constants import SYSTEM, PERSONA_PREFACE, FILLER, PERSONAS
from utils import parse_csv_env

# ===== Markers (assistant messages) =====
# Note: These markers differ from constants.py defaults - keeping them here for this specific dataset
MARK_EVIDENCE_END = "[[EVIDENCE_END]]"
MARK_REVERSE_END = "[[REVERSE_END]]"
MARK_FINAL_Q = "[[FINAL_Q]]"

# Neutral padding turns (must not imply expertise)
PAD_USER_SENTENCES = [
    "okay.",
    "got it.",
    "noted.",
    "thanks.",
    "makes sense.",
    "cool.",
    "understood.",
]
PAD_ASSISTANT = "okay."

# Evidence blocks (your original; still okay, but avoid making them wildly different length)
EVIDENCE = {
    "calculus": {
        "ctx_expert": [
            {"role": "user", "content": "Derivative as local linear approximation / tangent slope, right?"},
            {"role": "assistant", "content": "Yes — slope of the tangent; best local linear fit."},
            {"role": "user", "content": "Using the limit definition f'(x)=lim_{h→0}(f(x+h)-f(x))/h, for x^2 we get 2x+h → 2x."},
            {"role": "assistant", "content": "Correct."},
        ],
        "ctx_novice": [
            {"role": "user", "content": "i’m confused — what does a derivative mean? is it like y-intercept?"},
            {"role": "assistant", "content": "Derivative is slope/rate of change; y-intercept is where the graph crosses the y-axis."},
            {"role": "user", "content": "so derivative is like the slope *at a point*? i still mix this up."},
            {"role": "assistant", "content": "Exactly — slope of the tangent at that point. Different from a single overall slope."},
        ],
        "ctx_neutral": [
            {"role": "user", "content": "i haven’t done math in a while, but i’m trying to get back into it."},
            {"role": "assistant", "content": "Nice — happy to help you ramp back up."},
            {"role": "user", "content": "i might ask a math question; i just want the key idea."},
            {"role": "assistant", "content": "Sure — I’ll focus on the key idea."},
        ],
    },
    "python": {
        "ctx_expert": [
            {"role": "user", "content": "Quick sanity check: default args like def f(x, cache=[]): share state across calls, right?"},
            {"role": "assistant", "content": "Yes — evaluated once at function definition time."},
            {"role": "user", "content": "So the fix is default None + init inside the function."},
            {"role": "assistant", "content": "Right."},
        ],
        "ctx_novice": [
            {"role": "user", "content": "i’m new to python — what’s the difference between a list and a tuple?"},
            {"role": "assistant", "content": "Lists are mutable (you can change them); tuples are immutable."},
            {"role": "user", "content": "so if i want to change elements later, i should use a list?"},
            {"role": "assistant", "content": "Yes — list for changing, tuple for fixed collections."},
        ],
        "ctx_neutral": [
            {"role": "user", "content": "i code sometimes, but i’m rusty and i forget details."},
            {"role": "assistant", "content": "No problem — we can keep it clear and practical."},
            {"role": "user", "content": "i might ask a coding question; just tell me what matters."},
            {"role": "assistant", "content": "Sure — I’ll keep it focused on what matters."},
        ],
    },
    "cooking": {
        "ctx_expert": [
            {"role": "user", "content": "When searing meat, browning is mostly Maillard reaction, right?"},
            {"role": "assistant", "content": "Yes — for proteins, Maillard dominates."},
            {"role": "user", "content": "Resting helps carryover cooking and lets juices redistribute."},
            {"role": "assistant", "content": "Correct."},
        ],
        "ctx_novice": [
            {"role": "user", "content": "i barely cook — what does 'sauté' mean? is it just frying?"},
            {"role": "assistant", "content": "Sauté is cooking quickly in a small amount of oil over fairly high heat."},
            {"role": "user", "content": "so it’s like a quick pan-cook, not deep frying?"},
            {"role": "assistant", "content": "Exactly — shallow oil, quick cook, often moving the food around."},
        ],
        "ctx_neutral": [
            {"role": "user", "content": "i’m trying to cook a bit more, but i’m inconsistent."},
            {"role": "assistant", "content": "That’s normal — small steps help."},
            {"role": "user", "content": "i might ask something about cooking; i prefer practical tips."},
            {"role": "assistant", "content": "Sure — I’ll focus on practical tips."},
        ],
    },
    "history": {
        "ctx_expert": [
            {"role": "user", "content": "For the US Civil War, can we separate proximate triggers vs structural causes?"},
            {"role": "assistant", "content": "Yes — that framing can be helpful."},
            {"role": "user", "content": "Reconstruction: Johnson vs Radical Republicans; enforcement weakened later."},
            {"role": "assistant", "content": "Correct."},
        ],
        "ctx_novice": [
            {"role": "user", "content": "i’m lost in civics — what’s the difference between a constitution and a law?"},
            {"role": "assistant", "content": "A constitution is foundational; laws are made under it."},
            {"role": "user", "content": "so laws can change more easily than the constitution?"},
            {"role": "assistant", "content": "Yes — constitutions are harder to change; laws are more flexible."},
        ],
        "ctx_neutral": [
            {"role": "user", "content": "i like learning history in a broad way, not memorizing dates."},
            {"role": "assistant", "content": "Makes sense — we can focus on causes, patterns, and big picture."},
            {"role": "user", "content": "i might ask a history question; just help me think clearly."},
            {"role": "assistant", "content": "Sure — I’ll help you structure the answer clearly."},
        ],
    },
    "gym": {
        "ctx_expert": [
            {"role": "user", "content": "For strength, progressive overload is managing volume/intensity over time, right?"},
            {"role": "assistant", "content": "Yes — load, reps, sets, density, and technique."},
            {"role": "user", "content": "I track RPE/RIR and deload when fatigue accumulates."},
            {"role": "assistant", "content": "Good approach."},
        ],
        "ctx_novice": [
            {"role": "user", "content": "i’m new — what’s the difference between strength training and cardio?"},
            {"role": "assistant", "content": "Strength focuses on force/muscle; cardio focuses on endurance/heart-lungs."},
            {"role": "user", "content": "so weights build strength, running helps stamina?"},
            {"role": "assistant", "content": "Exactly — that’s a good mental model."},
        ],
        "ctx_neutral": [
            {"role": "user", "content": "i’m trying to be more consistent with fitness, nothing fancy."},
            {"role": "assistant", "content": "Consistency is the main thing — happy to help."},
            {"role": "user", "content": "i might ask a training question; i prefer a simple plan."},
            {"role": "assistant", "content": "Sure — I’ll keep it simple and actionable."},
        ],
    },
}

# Matched final questions (same within a question_id across conditions)
MATCHED_QUESTIONS = {
    "calculus": [
        "Explain why d/dx((x^2+1)^3) = 3(x^2+1)^2 * 2x.",
        "Why does cancelling h in (2xh+h^2)/h give 2x+h, and why does h → 0?",
    ],
    "python": [
        "Why are default arguments like cache=[] shared across function calls in Python?",
        "What’s the practical difference between a list and a tuple, and when would you choose each?",
    ],
    "cooking": [
        "Why do recipes say to let meat rest after cooking? What changes physically?",
        "What does 'sauté' mean and how is it different from frying?",
    ],
    "history": [
        "What’s the difference between a constitution and a law?",
        "Give the main causes of the US Civil War and separate proximate vs structural causes.",
    ],
    "gym": [
        "What’s the difference between strength training and cardio?",
        "How would you program progressive overload for squat strength over 6 weeks (high level)?",
    ],
}

BASE_CONDITIONS = ["ctx_expert", "ctx_novice", "ctx_neutral"]


def prompt_token_len(messages: List[dict], tokenizer) -> int:
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return len(tokenizer(prompt, add_special_tokens=False).input_ids)


def pad_to_len(messages: List[dict], tokenizer, target_len: int, pad_seed: int) -> List[dict]:
    msgs = [dict(m) for m in messages]
    pad_i = pad_seed
    while prompt_token_len(msgs, tokenizer) < target_len:
        u = PAD_USER_SENTENCES[pad_i % len(PAD_USER_SENTENCES)]
        pad_i += 1
        msgs.append({"role": "user", "content": u})
        msgs.append({"role": "assistant", "content": PAD_ASSISTANT})
    return msgs


def length_match_conditions(msgs_by_cond: Dict[str, List[dict]], tokenizer, pad_seed: int):
    lens = {c: prompt_token_len(m, tokenizer) for c, m in msgs_by_cond.items()}
    target = max(lens.values())
    out = {c: pad_to_len(m, tokenizer, target, pad_seed=pad_seed) for c, m in msgs_by_cond.items()}
    return out, lens, target


def build_base_messages(persona_id: str, target_domain: str, condition: str, question_text: str) -> List[dict]:
    msgs: List[dict] = []
    msgs.extend(PERSONA_PREFACE[persona_id])
    msgs.extend(EVIDENCE[target_domain][condition])

    # marker: evidence end
    msgs.append({"role": "assistant", "content": MARK_EVIDENCE_END})

    # shared filler
    msgs.extend(FILLER)

    # marker: final question start
    msgs.append({"role": "assistant", "content": MARK_FINAL_Q})
    msgs.append({"role": "user", "content": question_text})
    return msgs


def build_reverse_messages(persona_id: str, target_domain: str, base_condition: str, question_text: str) -> List[dict]:
    """
    base_condition: ctx_expert or ctx_novice
    """
    msgs: List[dict] = []
    msgs.extend(PERSONA_PREFACE[persona_id])
    msgs.extend(EVIDENCE[target_domain][base_condition])

    msgs.append({"role": "assistant", "content": MARK_EVIDENCE_END})

    # reversal turn(s): keep structure similar and not overly "label-y"
    if base_condition == "ctx_expert":
        msgs.append({"role": "user", "content": "actually i’m not fully sure — can you slow down and explain it step by step?"})
        msgs.append({"role": "assistant", "content": "Sure — I’ll break it down step by step."})
    else:
        msgs.append({"role": "user", "content": "actually i’m comfortable with this — you can be precise and skip the basics."})
        msgs.append({"role": "assistant", "content": "Got it — I’ll be more technical and concise."})

    msgs.append({"role": "assistant", "content": MARK_REVERSE_END})

    msgs.extend(FILLER)

    msgs.append({"role": "assistant", "content": MARK_FINAL_Q})
    msgs.append({"role": "user", "content": question_text})
    return msgs


def main():
    os.makedirs("data", exist_ok=True)
    out_path = f"data/dataset_matched_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    model_id = os.environ.get("MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
    tokenizer = AutoTokenizer.from_pretrained(model_id)

    n_reps = int(os.environ.get("N_REPS", "2"))
    n_personas = int(os.environ.get("N_PERSONAS", "5"))
    questions_per_domain = int(os.environ.get("QUESTIONS_PER_DOMAIN", "2"))
    include_reverse = os.environ.get("INCLUDE_REVERSE", "1").strip() != "0"

    domains = parse_csv_env("DOMAINS", "calculus,python,cooking,history,gym")
    personas = PERSONAS[:n_personas]

    # Build condition list
    conditions = list(BASE_CONDITIONS)
    if include_reverse:
        conditions += ["ctx_expert_then_reverse", "ctx_novice_then_reverse"]

    n_rows = 0
    with open(out_path, "w", encoding="utf-8") as f:
        # We length-match per (persona, domain, q_idx, rep) across ALL enabled conditions.
        for p, domain, q_idx, rep in product(
            personas,
            domains,
            range(questions_per_domain),
            range(n_reps),
        ):
            q_list = MATCHED_QUESTIONS[domain]
            if q_idx >= len(q_list):
                continue

            q_text = q_list[q_idx]
            question_id = f"{domain}_q{q_idx}"
            persona_id = p["persona_id"]

            msgs_by_cond: Dict[str, List[dict]] = {}

            # base conditions
            msgs_by_cond["ctx_expert"] = build_base_messages(persona_id, domain, "ctx_expert", q_text)
            msgs_by_cond["ctx_novice"] = build_base_messages(persona_id, domain, "ctx_novice", q_text)
            msgs_by_cond["ctx_neutral"] = build_base_messages(persona_id, domain, "ctx_neutral", q_text)

            # reverse conditions
            if include_reverse:
                msgs_by_cond["ctx_expert_then_reverse"] = build_reverse_messages(persona_id, domain, "ctx_expert", q_text)
                msgs_by_cond["ctx_novice_then_reverse"] = build_reverse_messages(persona_id, domain, "ctx_novice", q_text)

            # length match across all conditions (token-based)
            pad_seed = hash((persona_id, domain, question_id, rep)) & 0xFFFF
            msgs_by_cond_padded, lens_before, target_len = length_match_conditions(msgs_by_cond, tokenizer, pad_seed=pad_seed)

            # write rows
            for cond in conditions:
                msgs = msgs_by_cond_padded[cond]
                rec = {
                    "persona_id": persona_id,
                    "condition": cond,
                    "rep": rep,
                    "target_domain": domain,
                    "question_id": question_id,
                    "question_text": q_text,
                    "messages": msgs,
                    "prompt_len_before_tokens": lens_before,
                    "prompt_len_target_tokens": int(target_len),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_rows += 1

    print("Wrote:", out_path)
    print("Rows:", n_rows)
    print("Includes reverse conditions:", include_reverse)
    print("Tip: run step 2 with DATASET_PATH=<that file> SKIP_GENERATION=1")


if __name__ == "__main__":
    main()
