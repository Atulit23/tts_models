"""Shared UI helpers for the Streamlit dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from glossary import POLICY_LABELS, dim_help, dim_label
from data_loader import SCORE_COLS, resolve_audio

CHART_COLORS = ["#6366f1", "#22d3ee", "#a78bfa", "#34d399", "#f472b6"]

PLOT_LAYOUT = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="DM Sans, sans-serif", color="#cbd5e1"),
    margin=dict(l=0, r=0, t=36, b=0),
)

CUSTOM_CSS = """
<link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap" rel="stylesheet">
<style>
  html, body, [class*="css"] { font-family: 'DM Sans', system-ui, sans-serif; }
  .block-container { padding-top: 1rem; max-width: 1280px; }
  .hero-wrap {
    background: linear-gradient(135deg, #1e1b4b 0%, #312e81 45%, #0f172a 100%);
    border: 1px solid #4338ca44;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
  }
  .hero-wrap h1 { margin: 0; font-size: 1.75rem; color: #f8fafc; font-weight: 700; }
  .hero-wrap p { margin: 0.5rem 0 0; color: #c7d2fe; font-size: 0.95rem; line-height: 1.5; }
  div[data-testid="stMetric"] {
    background: linear-gradient(180deg, #1e293b 0%, #0f172a 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 14px 18px;
  }
  div[data-testid="stMetric"] label { color: #94a3b8 !important; font-size: 0.8rem !important; }
  section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
    border-right: 1px solid #334155;
  }
  .pill {
    display: inline-block; padding: 0.2rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600; margin: 0.15rem 0.25rem 0.15rem 0;
  }
  .pill-ok  { background: #064e3b; color: #6ee7b7; border: 1px solid #10b98155; }
  .pill-bad { background: #450a0a; color: #fca5a5; border: 1px solid #ef444455; }
  .score-label { color: #94a3b8; font-size: 0.82rem; }
</style>
"""


def hero(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="hero-wrap"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def policy_pills(row: pd.Series) -> str:
    parts = []
    for col in ("emotion_pass", "text_fidelity_pass", "naturalness_pass"):
        label = POLICY_LABELS[col][0]
        ok = bool(row.get(col))
        cls = "pill-ok" if ok else "pill-bad"
        sym = "pass" if ok else "fail"
        parts.append(f'<span class="pill {cls}">{label}: {sym}</span>')
    return "".join(parts)


def score_bars(row: pd.Series) -> None:
    for col in SCORE_COLS:
        val = int(row[col])
        c1, c2 = st.columns([2, 5])
        with c1:
            st.markdown(
                f'<span class="score-label" title="{dim_help(col)}">{dim_label(col)}</span>',
                unsafe_allow_html=True,
            )
        with c2:
            st.progress(val / 5.0)
        st.caption(f"{val} / 5")


def render_clip_card(row: pd.Series, *, show_text: bool = True) -> None:
    with st.container(border=True):
        c1, c2 = st.columns([1, 1.6])
        with c1:
            audio = resolve_audio(row["audio_resolved"])
            if audio.is_file():
                st.audio(str(audio))
            else:
                st.warning("Audio file not found.")
            st.caption(f"{row['clip_stem']} · {row.get('length') or 'clip'}")
        with c2:
            st.markdown(f"#### Overall score: **{row['composite']:.2f}** / 5")
            score_bars(row)
            st.markdown("**Quality checks**")
            st.markdown(policy_pills(row), unsafe_allow_html=True)
            if show_text:
                st.markdown("**Hindi script**")
                st.info(row["text_hindi"])
            st.markdown("**Judge notes**")
            st.caption(row.get("justification", ""))


def bar_chart(df, x, y, **kwargs):
    fig = px.bar(df, x=x, y=y, **kwargs)
    fig.update_layout(**PLOT_LAYOUT)
    return fig


def rename_summary_table(sdf: pd.DataFrame) -> pd.DataFrame:
    cols = {
        "model_label": "Model",
        "emotion": "Emotion",
        "n_clips": "Clips",
        "mean_composite": "Overall score (avg)",
        "std_composite": "Score spread",
        "mean_policy_pass_rate": "Quality check pass rate",
    }
    return sdf.rename(columns={k: v for k, v in cols.items() if k in sdf.columns})
