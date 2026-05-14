"""Human-readable labels and glossary for the dashboard."""

from __future__ import annotations

SCORE_DIMS = {
    "accuracy_score": ("Emotion match", "Does the voice sound like the intended emotion?"),
    "naturalness_score": ("Naturalness", "Does it sound human, not robotic?"),
    "prosody_score": ("Prosody", "Pitch, stress, and rhythm for the emotion."),
    "pacing_score": ("Pacing", "Speed and pauses — natural for Hindi?"),
}

POLICY_LABELS = {
    "emotion_pass": ("Emotion OK", "A listener would confidently label this clip with the target emotion."),
    "text_fidelity_pass": ("Words match", "Spoken Hindi matches the script (no missing or wrong content)."),
    "naturalness_pass": ("Sounds human", "No distracting synthetic artifacts on a normal listen."),
}

POLICY_COLS = list(POLICY_LABELS.keys())

WEIGHTS_TEXT = "Overall score = 40% emotion match + 25% naturalness + 20% prosody + 15% pacing."

SCALE_TEXT = """
| Score | Meaning |
|-------|---------|
| **5** | Exceptional — rare, broadcast-quality |
| **4** | Clearly good — minor flaws only on careful listen |
| **3** | Acceptable — recognizable but average or slightly synthetic |
| **2** | Below bar — weak emotion, artifacts, or pacing issues |
| **1** | Fail — wrong emotion, broken audio, or unusable |
"""

GLOSSARY_SECTIONS = [
    {
        "title": "Overall score (composite)",
        "body": (
            "Weighted blend of the four 1–5 dimensions. "
            + WEIGHTS_TEXT
            + " Used to rank models. A score of **3** is an acceptable baseline."
        ),
    },
    {
        "title": "Quality checks (per clip)",
        "body": (
            "Three yes/no gates from the judge: **Emotion OK**, **Words match**, **Sounds human**. "
            "Shown as pills on each clip card."
        ),
    },
    {
        "title": "Quality check pass rate",
        "body": (
            "Average share of those three checks that passed (0–100%). "
            "Per clip this is 0%, 33%, 67%, or 100% depending on how many of the three passed. "
            "A clip can score 3/5 overall but still fail Emotion OK."
        ),
    },
    {
        "title": "Emotion match / Naturalness / Prosody / Pacing",
        "body": "Four separate 1–5 scores from the Gemini judge. See scale below.",
    },
    {
        "title": "Winner (per emotion)",
        "body": (
            "Model with the highest mean overall score on that emotion's 5 test sentences. "
            "Ties broken by consistency (lower spread across clips)."
        ),
    },
]

PAGE_META = {
    "Home": "Summary rankings and headline metrics",
    "Best per emotion": "Which model won each of the 11 emotions",
    "Compare models": "Heatmaps and charts across models",
    "Browse by model": "Deep-dive one model — listen and read scores",
    "Same line, all models": "A/B listen to identical Hindi text",
    "Clip library": "Filter and inspect every judged clip",
    "Score guide": "What every number and label means",
}


def emotion_display(slug: str) -> str:
    return slug.replace("_", " ").title()


def dim_label(col: str) -> str:
    return SCORE_DIMS.get(col, (col, ""))[0]


def dim_help(col: str) -> str:
    return SCORE_DIMS.get(col, (col, ""))[1]
