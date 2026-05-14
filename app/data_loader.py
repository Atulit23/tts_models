"""Load v3 judge results and model metadata for the dashboard."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

PKG = Path(__file__).resolve().parents[1]
RESULTS_JSONL = PKG / "output" / "judge_v3_strict_results.jsonl"
WINNERS_CSV = PKG / "output" / "judge_v3_strict_results" / "winners.csv"
SUMMARY_CSV = PKG / "output" / "judge_v3_strict_results" / "summary_by_model_emotion.csv"
MODELS_JSON = PKG / "config" / "models.json"
AUDIO_ROOT = PKG / "output" / "audio"

WEIGHTS = {
    "accuracy_score": 0.40,
    "naturalness_score": 0.25,
    "prosody_score": 0.20,
    "pacing_score": 0.15,
}

POLICY_COLS = [
    "emotion_pass",
    "text_fidelity_pass",
    "naturalness_pass",
    "production_ready_pass",
]

SCORE_COLS = [
    "accuracy_score",
    "naturalness_score",
    "prosody_score",
    "pacing_score",
]

EMOTION_ORDER = [
    "affectionate",
    "angry",
    "calm",
    "disgusted",
    "excited",
    "fear",
    "happy",
    "neutral",
    "sad",
    "sarcastic",
    "surprised",
]


@lru_cache(maxsize=1)
def load_model_labels() -> dict[str, str]:
    cfg = json.loads(MODELS_JSON.read_text(encoding="utf-8"))
    return {m["id"]: m["name"] for m in cfg["models"]}


@lru_cache(maxsize=1)
def load_clips() -> pd.DataFrame:
    rows = []
    for line in RESULTS_JSONL.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    df = pd.DataFrame(rows)
    df["composite"] = sum(df[k] * w for k, w in WEIGHTS.items())
    df["policy_pass_rate"] = (
        df[["emotion_pass", "text_fidelity_pass", "naturalness_pass"]].astype(int).sum(axis=1) / 3
    )
    labels = load_model_labels()
    df["model_label"] = df["model_id"].map(labels).fillna(df["model_name"])
    df["audio_resolved"] = df["audio_path"].map(lambda p: str(resolve_audio(p)))
    df["length"] = df["clip_stem"].str.extract(r"_(short|long)_")[0]
    return df


@lru_cache(maxsize=1)
def load_winners() -> pd.DataFrame:
    df = pd.read_csv(WINNERS_CSV)
    labels = load_model_labels()
    df["winner_label"] = df["winning_model_id"].map(labels).fillna(df["winning_model_id"])
    return df


@lru_cache(maxsize=1)
def load_summary() -> pd.DataFrame:
    df = pd.read_csv(SUMMARY_CSV)
    labels = load_model_labels()
    df["model_label"] = df["model_id"].map(labels).fillna(df["model_id"])
    return df


def resolve_audio(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    # manifest may store absolute paths from another machine
    parts = p.parts
    if "audio" in parts:
        idx = parts.index("audio")
        rel = Path(*parts[idx:])
        candidate = PKG / "output" / rel
        if candidate.is_file():
            return candidate
    # model_id/emotion/file.wav under audio root
    if len(p.parts) >= 3:
        candidate = AUDIO_ROOT / p.parts[-3] / p.parts[-2] / p.parts[-1]
        if candidate.is_file():
            return candidate
    return p


def model_ranking(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby(["model_id", "model_label"], as_index=False).agg(
        mean_composite=("composite", "mean"),
        std_composite=("composite", "std"),
        clips=("clip_key", "count"),
        production_ready=("production_ready_pass", "sum"),
        mean_policy=("policy_pass_rate", "mean"),
    )
    g["production_ready_rate"] = g["production_ready"] / g["clips"]
    return g.sort_values("mean_composite", ascending=False).reset_index(drop=True)


def pivot_composite(summary: pd.DataFrame) -> pd.DataFrame:
    p = summary.pivot(index="model_label", columns="emotion", values="mean_composite")
    cols = [e for e in EMOTION_ORDER if e in p.columns]
    return p[cols]


def pivot_policy_pass(summary: pd.DataFrame) -> pd.DataFrame:
    p = summary.pivot(index="model_label", columns="emotion", values="mean_policy_pass_rate")
    cols = [e for e in EMOTION_ORDER if e in p.columns]
    return p[cols]
