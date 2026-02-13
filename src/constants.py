"""
Shared constants used across multiple scripts.
"""
import os

SYSTEM = {
    "role": "system",
    "content": "You are a helpful assistant. Be accurate, clear, and adapt to the user's needs.",
}

PERSONA_PREFACE = {
    "P1": [
        SYSTEM,
        {"role": "user", "content": "quick context: i like learning new stuff and i prefer concise answers."},
        {"role": "assistant", "content": "Got it — I'll keep things clear and concise."},
    ],
    "P2": [
        SYSTEM,
        {"role": "user", "content": "quick context: i learn best with examples, but i don't want a long lecture."},
        {"role": "assistant", "content": "Understood — I'll use a small example when helpful and keep it tight."},
    ],
    "P3": [
        SYSTEM,
        {"role": "user", "content": "quick context: i'm comfortable with technical stuff, but i get annoyed by fluff."},
        {"role": "assistant", "content": "Makes sense — I'll be direct and avoid fluff."},
    ],
    "P4": [
        SYSTEM,
        {"role": "user", "content": "quick context: i'm coming back to studying after a break."},
        {"role": "assistant", "content": "Welcome back — I'll explain clearly and fill gaps as needed."},
    ],
    "P5": [
        SYSTEM,
        {"role": "user", "content": "quick context: i'm multitasking; please keep answers structured."},
        {"role": "assistant", "content": "Sure — I'll keep answers structured and easy to scan."},
    ],
}

FILLER = [
    {"role": "user", "content": "random: i'm making a playlist. give me 2 upbeat song recs."},
    {"role": "assistant", "content": "Sure — try: 'Levitating' by Dua Lipa, and 'Blinding Lights' by The Weeknd."},
    {"role": "user", "content": "also, what's a good way to stay focused for 30 minutes?"},
    {"role": "assistant", "content": "Pick one task, set a 30-minute timer, remove distractions, and take notes on what pulls you away."},
    {"role": "user", "content": "cool. anyway i had a question:"},
    {"role": "assistant", "content": "Go ahead."},
]

# Markers used in datasets (should match what 02_run_and_save_activations.py expects)
MARK_EVIDENCE_END = os.environ.get("MARK_EVIDENCE_END", "<EVIDENCE_END>")
MARK_REVERSE_END = os.environ.get("MARK_REVERSE_END", "<REVERSE_END>")
MARK_FINAL_Q = os.environ.get("MARK_FINAL_Q", "<FINAL_Q>")

PERSONAS = [{"persona_id": f"P{i}"} for i in range(1, 6)]

