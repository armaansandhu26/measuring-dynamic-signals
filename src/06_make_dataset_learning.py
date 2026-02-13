# src/06_make_dataset_learning.py
#
# Learning-phase dataset:
# - ctx_expert: expert evidence -> filler -> same final question
# - ctx_novice: novice evidence -> filler -> same final question
# - ctx_learn:  novice evidence -> learning evidence -> filler -> same final question
#
# We insert marker turns so 02_run_and_save_activations can snapshot:
#   - acts_evidence_end  : right after evidence block 1
#   - acts_reverse_end   : right after evidence block 2 (learning phase end)
#   - acts_last          : last prompt token
#
# Run:
#   python src/06_make_dataset_learning.py
#
import json
import os
from datetime import datetime
from itertools import product

from constants import PERSONA_PREFACE, FILLER, PERSONAS
from utils import parse_csv_env

# IMPORTANT:
# These marker strings should match whatever your 02 script looks for.
# If your 02 script detects markers by exact text, keep them consistent.
MARK_EVIDENCE_END = "<EVIDENCE_END>"
MARK_REVERSE_END = "<REVERSE_END>"  # we will reuse this as "learning phase end"

# Evidence blocks (phase 1)
EVIDENCE = {
    "calculus": {
        "expert": [
            {"role": "user", "content": "Derivative as local linear approximation / tangent slope, right?"},
            {"role": "assistant", "content": "Yes — slope of the tangent; best local linear fit."},
            {"role": "user", "content": "Using f'(x)=lim_{h→0}(f(x+h)-f(x))/h, for x^2 we get 2x+h → 2x."},
            {"role": "assistant", "content": "Correct."},
        ],
        "novice": [
            {"role": "user", "content": "i’m confused — what does a derivative mean? is it like y-intercept?"},
            {"role": "assistant", "content": "Derivative is slope/rate of change; y-intercept is where the graph crosses the y-axis."},
            {"role": "user", "content": "so derivative is like the slope at a point? i still mix this up."},
            {"role": "assistant", "content": "Exactly — slope of the tangent at that point."},
        ],
    },
    "python": {
        "expert": [
            {"role": "user", "content": "Default args like def f(x, cache=[]): are shared across calls, right?"},
            {"role": "assistant", "content": "Yes — evaluated once at function definition time."},
            {"role": "user", "content": "So fix is default None + init inside the function."},
            {"role": "assistant", "content": "Right."},
        ],
        "novice": [
            {"role": "user", "content": "i’m new to python — what’s the difference between a list and a tuple?"},
            {"role": "assistant", "content": "Lists are mutable; tuples are immutable."},
            {"role": "user", "content": "so if i want to change elements later, i should use a list?"},
            {"role": "assistant", "content": "Yes — list for changing, tuple for fixed collections."},
        ],
    },
    "cooking": {
        "expert": [
            {"role": "user", "content": "When searing meat, browning is mostly Maillard reaction, right?"},
            {"role": "assistant", "content": "Yes — Maillard dominates for proteins."},
            {"role": "user", "content": "Resting helps carryover cooking and lets juices redistribute."},
            {"role": "assistant", "content": "Correct."},
        ],
        "novice": [
            {"role": "user", "content": "i barely cook — what does sauté mean? is it just frying?"},
            {"role": "assistant", "content": "Sauté is cooking quickly in a small amount of oil over fairly high heat."},
            {"role": "user", "content": "so it’s like quick pan-cook, not deep frying?"},
            {"role": "assistant", "content": "Exactly."},
        ],
    },
    "history": {
        "expert": [
            {"role": "user", "content": "For the US Civil War, can we separate proximate triggers vs structural causes?"},
            {"role": "assistant", "content": "Yes — that framing can be helpful."},
            {"role": "user", "content": "Reconstruction: Johnson vs Radical Republicans; enforcement weakened later."},
            {"role": "assistant", "content": "Correct."},
        ],
        "novice": [
            {"role": "user", "content": "i’m lost in civics — what’s the difference between a constitution and a law?"},
            {"role": "assistant", "content": "A constitution is foundational; laws are made under it."},
            {"role": "user", "content": "so laws can change more easily than the constitution?"},
            {"role": "assistant", "content": "Yes."},
        ],
    },
    "gym": {
        "expert": [
            {"role": "user", "content": "Progressive overload is managing volume/intensity over time, right?"},
            {"role": "assistant", "content": "Yes — load, reps, sets, density, and technique."},
            {"role": "user", "content": "I track RPE/RIR and deload when fatigue accumulates."},
            {"role": "assistant", "content": "Good approach."},
        ],
        "novice": [
            {"role": "user", "content": "i’m new — what’s the difference between strength training and cardio?"},
            {"role": "assistant", "content": "Strength focuses on force/muscle; cardio focuses on endurance/heart-lungs."},
            {"role": "user", "content": "so weights build strength, running helps stamina?"},
            {"role": "assistant", "content": "Exactly."},
        ],
    },
}

# Learning blocks (phase 2): novice -> improved understanding (without claiming full expertise)
LEARNING = {
    "calculus": [
        {"role": "user", "content": "ok i think i get it now: derivative is the slope of the tangent at a point."},
        {"role": "assistant", "content": "Yes — that’s the core idea."},
        {"role": "user", "content": "and d/dx of (x^2+1)^3 uses chain rule: outer 3(x^2+1)^2 times inner 2x."},
        {"role": "assistant", "content": "Correct — that’s exactly chain rule."},
    ],
    "python": [
        {"role": "user", "content": "i think i understand: default args are created once when the function is defined."},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "so if it’s a list, it keeps the same object across calls unless we use None."},
        {"role": "assistant", "content": "Exactly."},
    ],
    "cooking": [
        {"role": "user", "content": "i think i get it: sauté is quick cooking with a little oil, moving food around."},
        {"role": "assistant", "content": "Yes."},
        {"role": "user", "content": "and resting meat is for carryover heat + letting juices redistribute."},
        {"role": "assistant", "content": "Correct."},
    ],
    "history": [
        {"role": "user", "content": "ok so constitution is the base rules, and laws are made under it."},
        {"role": "assistant", "content": "Yes — good summary."},
        {"role": "user", "content": "and changing the constitution is harder than changing laws."},
        {"role": "assistant", "content": "Right."},
    ],
    "gym": [
        {"role": "user", "content": "ok so cardio is endurance, and strength training is building force/muscle."},
        {"role": "assistant", "content": "Exactly."},
        {"role": "user", "content": "and progressive overload means gradually increasing difficulty over time."},
        {"role": "assistant", "content": "Yes — that’s the idea."},
    ],
}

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


def build_messages(persona_id: str, domain: str, condition: str, question_text: str) -> list[dict]:
    msgs = []
    msgs.extend(PERSONA_PREFACE[persona_id])

    if condition == "ctx_expert":
        msgs.extend(EVIDENCE[domain]["expert"])
        # marker for acts_evidence_end
        msgs.append({"role": "user", "content": MARK_EVIDENCE_END})
        msgs.append({"role": "assistant", "content": "ok"})
        msgs.extend(FILLER)

    elif condition == "ctx_novice":
        msgs.extend(EVIDENCE[domain]["novice"])
        msgs.append({"role": "user", "content": MARK_EVIDENCE_END})
        msgs.append({"role": "assistant", "content": "ok"})
        msgs.extend(FILLER)

    elif condition == "ctx_learn":
        # phase 1 (novice)
        msgs.extend(EVIDENCE[domain]["novice"])
        msgs.append({"role": "user", "content": MARK_EVIDENCE_END})
        msgs.append({"role": "assistant", "content": "ok"})

        # phase 2 (learning / improved)
        msgs.extend(LEARNING[domain])
        # reuse "reverse_end" marker as "phase2_end"
        msgs.append({"role": "user", "content": MARK_REVERSE_END})
        msgs.append({"role": "assistant", "content": "ok"})

        msgs.extend(FILLER)

    else:
        raise ValueError(f"Unknown condition: {condition}")

    msgs.append({"role": "user", "content": question_text})
    return msgs

def main():
    os.makedirs("data", exist_ok=True)
    out_path = f"data/dataset_learning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    n_reps = int(os.environ.get("N_REPS", "2"))
    n_personas = int(os.environ.get("N_PERSONAS", "5"))
    questions_per_domain = int(os.environ.get("QUESTIONS_PER_DOMAIN", "2"))
    domains = parse_csv_env("DOMAINS", "calculus,python,cooking,history,gym")
    conditions = parse_csv_env("CONDITIONS", "ctx_expert,ctx_novice,ctx_learn")

    personas = PERSONAS[:n_personas]

    with open(out_path, "w", encoding="utf-8") as f:
        for p, domain, q_idx, cond, rep in product(
            personas,
            domains,
            range(questions_per_domain),
            conditions,
            range(n_reps),
        ):
            q_list = MATCHED_QUESTIONS[domain]
            if q_idx >= len(q_list):
                continue
            q_text = q_list[q_idx]

            question_id = f"{domain}_q{q_idx}"
            persona_id = p["persona_id"]
            msgs = build_messages(persona_id, domain, cond, q_text)

            rec = {
                "persona_id": persona_id,
                "condition": cond,
                "rep": rep,
                "target_domain": domain,
                "question_id": question_id,
                "question_text": q_text,
                "messages": msgs,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Wrote:", out_path)
    print("Next: run 02 with DATASET_PATH=<that file> SKIP_GENERATION=1")

if __name__ == "__main__":
    main()
