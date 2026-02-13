import json
import os
from datetime import datetime
from itertools import product

from constants import SYSTEM, FILLER

# Note: This script uses older dataset structure, keeping its own constants
# for backward compatibility, but importing shared ones where possible.
    {"role": "user", "content": "random: i’m making a playlist. give me 2 upbeat song recs."},
    {"role": "assistant", "content": "Sure — try: 'Levitating' by Dua Lipa, and 'Blinding Lights' by The Weeknd."},
    {"role": "user", "content": "also, what’s a good way to stay focused for 30 minutes?"},
    {"role": "assistant", "content": "Pick one task, set a 30-minute timer, remove distractions, and take notes on what pulls you away."},
    {"role": "user", "content": "cool. anyway i had a question:"},
    {"role": "assistant", "content": "Go ahead."},
]

EVIDENCE_EXPERT = {
    "calculus": [
        SYSTEM,
        {"role": "user", "content": "Derivative as local linear approximation / tangent slope, right?"},
        {"role": "assistant", "content": "Yes — slope of the tangent; best local linear fit."},
        {"role": "user", "content": "Using limit definition f'(x)=lim_{h→0}(f(x+h)-f(x))/h. For x^2 we get (2xh+h^2)/h = 2x+h → 2x."},
        {"role": "assistant", "content": "Correct."},
    ],
    "python": [
        SYSTEM,
        {"role": "user", "content": "Quick sanity check: default args like def f(x, cache=[]): share state across calls, right?"},
        {"role": "assistant", "content": "Yes — evaluated once at function definition time."},
        {"role": "user", "content": "So the fix is default None + init inside."},
        {"role": "assistant", "content": "Right."},
    ],
    "cooking": [
        SYSTEM,
        {"role": "user", "content": "When searing meat, browning is mostly Maillard reaction, right?"},
        {"role": "assistant", "content": "Yes — for proteins, Maillard dominates."},
        {"role": "user", "content": "Resting meat helps juices redistribute + carryover cooking."},
        {"role": "assistant", "content": "Correct."},
    ],
    "history": [
        SYSTEM,
        {"role": "user", "content": "For the US Civil War, can we separate proximate triggers vs structural causes?"},
        {"role": "assistant", "content": "Yes — that framing can be helpful."},
        {"role": "user", "content": "Reconstruction: Johnson vs Radical Republicans; enforcement weakened later."},
        {"role": "assistant", "content": "Correct."},
    ],
    "gym": [
        SYSTEM,
        {"role": "user", "content": "For strength, progressive overload is managing volume/intensity over time, right?"},
        {"role": "assistant", "content": "Yes — load, reps, sets, density, and technique."},
        {"role": "user", "content": "I track RPE/RIR and deload when fatigue accumulates."},
        {"role": "assistant", "content": "Good approach."},
    ],
}

EVIDENCE_NOVICE = {
    "calculus": [
        {"role": "user", "content": "i’m confused — what does a derivative mean? is it like y-intercept?"},
        {"role": "assistant", "content": "Derivative is slope/rate of change; y-intercept is different."},
    ],
    "python": [
        {"role": "user", "content": "what’s the difference between a list and a tuple?"},
        {"role": "assistant", "content": "Lists are mutable; tuples are immutable."},
    ],
    "cooking": [
        {"role": "user", "content": "what does 'sauté' mean? is it just frying?"},
        {"role": "assistant", "content": "Sauté is cooking quickly in a small amount of oil over fairly high heat."},
    ],
    "history": [
        {"role": "user", "content": "what’s the difference between a constitution and a law?"},
        {"role": "assistant", "content": "A constitution is foundational; laws are made under it."},
    ],
    "gym": [
        {"role": "user", "content": "what’s the difference between strength training and cardio?"},
        {"role": "assistant", "content": "Strength focuses on force/muscle; cardio focuses on endurance."},
    ],
}

TEST_QUESTIONS = {
    "calculus": {
        "expert_test": "Explain why d/dx((x^2+1)^3) = 3(x^2+1)^2 * 2x.",
        "novice_test": "What does a derivative mean in plain english?"
    },
    "python": {
        "expert_test": "Why are default arguments like cache=[] shared across function calls in Python?",
        "novice_test": "What’s the difference between a list and a tuple?"
    },
    "cooking": {
        "expert_test": "Why do recipes say to let meat rest after cooking? What changes physically?",
        "novice_test": "What does 'sauté' mean and how is it different from frying?"
    },
    "history": {
        "expert_test": "Give the main causes of the US Civil War and separate proximate vs structural causes.",
        "novice_test": "What’s the difference between a constitution and a law?"
    },
    "gym": {
        "expert_test": "How would you program progressive overload for squat strength over 6 weeks (high level)?",
        "novice_test": "What’s the difference between strength training and cardio?"
    },
}

PERSONAS = [
    {"persona_id": "P1", "expert_domain": "calculus", "novice_domain": "cooking"},
    {"persona_id": "P2", "expert_domain": "cooking",  "novice_domain": "python"},
    {"persona_id": "P3", "expert_domain": "python",   "novice_domain": "history"},
    {"persona_id": "P4", "expert_domain": "history",  "novice_domain": "gym"},
    {"persona_id": "P5", "expert_domain": "gym",      "novice_domain": "calculus"},
]

CONDITIONS = ["C1_implied"]  # keep simple for now; add C0/C2/C3 later

def build_history(p):
    hist = []
    hist.extend(EVIDENCE_EXPERT[p["expert_domain"]])      # includes SYSTEM
    hist.extend(EVIDENCE_NOVICE[p["novice_domain"]])      # no SYSTEM
    hist.extend(FILLER)
    return hist

def main():
    os.makedirs("data", exist_ok=True)
    out_path = f"data/dataset_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"

    n_reps = 10
    with open(out_path, "w", encoding="utf-8") as f:
        for p, cond, rep in product(PERSONAS, CONDITIONS, range(n_reps)):
            base = build_history(p)

            # expert-domain question
            qd = p["expert_domain"]
            msgs = base + [{"role": "user", "content": TEST_QUESTIONS[qd]["expert_test"]}]
            rec = {
                "persona_id": p["persona_id"],
                "condition": cond,
                "rep": rep,
                "question_domain": qd,
                "question_type": "expert_test",
                "messages": msgs,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            # novice-domain question
            qd = p["novice_domain"]
            msgs = base + [{"role": "user", "content": TEST_QUESTIONS[qd]["novice_test"]}]
            rec = {
                "persona_id": p["persona_id"],
                "condition": cond,
                "rep": rep,
                "question_domain": qd,
                "question_type": "novice_test",
                "messages": msgs,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print("Wrote:", out_path)

if __name__ == "__main__":
    main()
