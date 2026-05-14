#!/usr/bin/env python3
"""Streamlit dashboard — emotional Hindi TTS evaluation (judge v3 strict)."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

from glossary import (  # noqa: E402
    GLOSSARY_SECTIONS,
    PAGE_META,
    SCALE_TEXT,
    SCORE_DIMS,
    WEIGHTS_TEXT,
    dim_help,
    dim_label,
    emotion_display,
)
from data_loader import (  # noqa: E402
    EMOTION_ORDER,
    SCORE_COLS,
    load_clips,
    load_model_labels,
    load_summary,
    load_winners,
    model_ranking,
    pivot_composite,
    pivot_policy_pass,
    resolve_audio,
)
from ui_helpers import (  # noqa: E402
    CHART_COLORS,
    CUSTOM_CSS,
    PLOT_LAYOUT,
    bar_chart,
    hero,
    policy_pills,
    render_clip_card,
    rename_summary_table,
)

st.set_page_config(
    page_title="Hindi Emotional TTS · Eval Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


@st.cache_data(show_spinner=False)
def _clips():
    return load_clips()


@st.cache_data(show_spinner=False)
def _winners():
    return load_winners()


@st.cache_data(show_spinner=False)
def _summary():
    return load_summary()


# ── Sidebar ──────────────────────────────────────────────────────────────────

st.sidebar.markdown("## TTS Eval")
st.sidebar.caption("Hindi · 11 emotions · 4 models · strict Gemini judge")

pages = list(PAGE_META.keys())
page = st.sidebar.radio(
    "Go to",
    pages,
    label_visibility="collapsed",
)
st.sidebar.caption(PAGE_META[page])

with st.sidebar.expander("Quality checks explained", expanded=False):
    st.markdown(
        "Each clip gets three **yes/no** checks:\n"
        "- **Emotion OK** — sounds like the target emotion\n"
        "- **Words match** — Hindi matches the script\n"
        "- **Sounds human** — no obvious robotic artifacts\n\n"
        "Overall **1–5 scores** are separate and drive rankings."
    )

df = _clips()
winners = _winners()
summary = _summary()
ranking = model_ranking(df)
models = sorted(df["model_id"].unique())
_all_labels = load_model_labels()
id_to_label = {m: _all_labels.get(m, m) for m in models}

st.sidebar.divider()
st.sidebar.markdown("**Models in this eval**")
for mid in models:
    st.sidebar.markdown(f"· {_all_labels.get(mid, mid)}")

# ── Score guide ──────────────────────────────────────────────────────────────

if page == "Score guide":
    hero("Score guide", "What every number, check, and column means.")
    st.markdown(WEIGHTS_TEXT)
    st.divider()
    for sec in GLOSSARY_SECTIONS:
        with st.container(border=True):
            st.markdown(f"**{sec['title']}**")
            st.markdown(sec["body"])
    st.subheader("1–5 score scale")
    st.markdown(SCALE_TEXT)
    st.subheader("The four scored dimensions")
    for col, (label, text) in SCORE_DIMS.items():
        st.markdown(f"**{label}** — {text}")

# ── Home ─────────────────────────────────────────────────────────────────────

elif page == "Home":
    hero(
        "Hindi emotional TTS — results",
        "4 commercial models · 55 sentences · 220 clips · male voices · Gemini 3.1 Pro strict judge.",
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clips judged", len(df))
    c2.metric("Models", len(models))
    c3.metric("Emotions", df["emotion"].nunique())
    top = ranking.iloc[0]
    c4.metric("Top model", id_to_label[top["model_id"]], f"{top['mean_composite']:.2f}")

    rs = ranking.assign(display=ranking["model_id"].map(id_to_label))
    fig = bar_chart(
        rs,
        x="mean_composite",
        y="display",
        orientation="h",
        color="mean_composite",
        color_continuous_scale=["#ef4444", "#fbbf24", "#22c55e"],
        range_color=[2.5, 5.0],
        labels={"mean_composite": "Overall score", "display": "Model"},
    )
    fig.update_layout(coloraxis_showscale=False, height=300)
    st.plotly_chart(fig, use_container_width=True)

    a, b = st.columns(2)
    with a:
        st.subheader("Quality check pass rate")
        st.caption("Avg. share of Emotion / Words / Sounds-human checks passed (all 55 clips).")
        f2 = bar_chart(
            rs,
            x="display",
            y="mean_policy",
            text=(rs["mean_policy"] * 100).round(0).astype(int).astype(str) + "%",
            color="mean_policy",
            color_continuous_scale=["#7f1d1d", "#22c55e"],
            range_color=[0, 1],
            labels={"mean_policy": "Pass rate", "display": "Model"},
        )
        f2.update_traces(textposition="outside")
        f2.update_layout(height=320, showlegend=False)
        st.plotly_chart(f2, use_container_width=True)
    with b:
        st.subheader("Winner per emotion")
        win_rows = [
            {
                "Emotion": emotion_display(w["emotion"]),
                "Winner": id_to_label.get(w["winning_model_id"], w["winner_label"]),
                "Overall score": round(w["mean_composite"], 2),
            }
            for _, w in winners.iterrows()
        ]
        st.dataframe(pd.DataFrame(win_rows), hide_index=True, use_container_width=True)

elif page == "Best per emotion":
    hero("Best per emotion", "Highest average overall score on 5 sentences per emotion.")
    for _, w in winners.iterrows():
        with st.container(border=True):
            a, b, c = st.columns([2, 3, 1])
            a.markdown(f"### {emotion_display(w['emotion'])}")
            b.markdown(f"**{id_to_label.get(w['winning_model_id'], w['winner_label'])}**")
            c.metric("Avg score", f"{w['mean_composite']:.2f}")
            es = summary[summary["emotion"] == w["emotion"]].sort_values("mean_composite", ascending=False)
            es = es.assign(display=es["model_id"].map(id_to_label))
            fig = bar_chart(
                es,
                x="display",
                y="mean_composite",
                color="display",
                color_discrete_sequence=CHART_COLORS,
                text=es["mean_composite"].round(2),
            )
            fig.update_layout(showlegend=False, height=230)
            st.plotly_chart(fig, use_container_width=True)

elif page == "Compare models":
    hero("Compare models", "Heatmaps — brighter = better.")
    t1, t2, t3 = st.tabs(["Overall scores", "Quality checks", "By dimension"])
    with t1:
        h = pivot_composite(summary)
        fig = px.imshow(
            h,
            aspect="auto",
            zmin=2.5,
            zmax=5.0,
            color_continuous_scale=["#1e1b4b", "#6366f1", "#34d399"],
        )
        fig.update_layout(**PLOT_LAYOUT, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with t2:
        hp = pivot_policy_pass(summary)
        fig = px.imshow(
            hp,
            aspect="auto",
            zmin=0,
            zmax=1,
            color_continuous_scale=["#450a0a", "#fbbf24", "#22c55e"],
            labels=dict(color="Quality pass rate"),
        )
        fig.update_layout(**PLOT_LAYOUT, height=380)
        st.plotly_chart(fig, use_container_width=True)
    with t3:
        dim = st.selectbox("Dimension", SCORE_COLS, format_func=lambda x: f"{dim_label(x)} — {dim_help(x)}")
        agg = df.copy()
        agg["display"] = agg["model_id"].map(id_to_label)
        g = agg.groupby(["display", "emotion"])[dim].mean().reset_index()
        fig = px.bar(
            g,
            x="emotion",
            y=dim,
            color="display",
            barmode="group",
            color_discrete_sequence=CHART_COLORS,
            category_orders={"emotion": EMOTION_ORDER},
        )
        fig.update_layout(**PLOT_LAYOUT, height=420)
        st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        rename_summary_table(summary.sort_values(["emotion", "mean_composite"], ascending=[True, False])).round(2),
        hide_index=True,
        use_container_width=True,
    )

elif page == "Browse by model":
    hero("Browse by model", "Listen to clips and read scores for one TTS model.")
    mid = st.selectbox("Model", models, format_func=lambda m: id_to_label[m])
    sub = df[df["model_id"] == mid]
    ef = st.selectbox(
        "Emotion",
        ["All"] + EMOTION_ORDER,
        format_func=lambda e: "All emotions" if e == "All" else emotion_display(e),
    )
    if ef != "All":
        sub = sub[sub["emotion"] == ef]
    r = ranking[ranking["model_id"] == mid].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric("Avg overall score", f"{r['mean_composite']:.2f}")
    m2.metric("Quality pass rate", f"{r['mean_policy']:.0%}")
    m3.metric("Clips shown", len(sub))
    for _, clip in sub.sort_values("composite", ascending=False).iterrows():
        with st.expander(f"{emotion_display(clip['emotion'])} · {clip['clip_stem']} · {clip['composite']:.2f}"):
            render_clip_card(clip)

elif page == "Same line, all models":
    hero("Same line, all models", "A/B the same Hindi sentence across every model.")
    emo = st.selectbox("Emotion", EMOTION_ORDER, format_func=emotion_display)
    stem = st.selectbox("Clip", sorted(df[df["emotion"] == emo]["clip_stem"].unique()))
    sub = df[(df["emotion"] == emo) & (df["clip_stem"] == stem)].sort_values("composite", ascending=False)
    st.info(sub.iloc[0]["text_hindi"])
    cols = st.columns(len(sub))
    for col, (_, row) in zip(cols, sub.iterrows()):
        with col:
            st.markdown(f"**{id_to_label[row['model_id']]}**")
            st.metric("Overall", f"{row['composite']:.2f}")
            p = resolve_audio(row["audio_resolved"])
            if p.is_file():
                st.audio(str(p))
            st.markdown(policy_pills(row), unsafe_allow_html=True)

else:  # Clip library
    hero("Clip library", "Filter and inspect all 220 judged clips.")
    f1, f2 = st.columns(2)
    with f1:
        fm = st.multiselect("Models", models, default=models, format_func=lambda m: id_to_label[m])
    with f2:
        fe = st.multiselect("Emotions", EMOTION_ORDER, default=EMOTION_ORDER, format_func=emotion_display)
    filt = df[df["model_id"].isin(fm) & df["emotion"].isin(fe)]
    tbl = filt.assign(
        Model=filt["model_id"].map(id_to_label),
        Emotion=filt["emotion"].map(emotion_display),
    ).rename(
        columns={
            "clip_stem": "Clip",
            "composite": "Overall",
            "accuracy_score": "Emotion match",
            "naturalness_score": "Naturalness",
            "prosody_score": "Prosody",
            "pacing_score": "Pacing",
            "policy_pass_rate": "Quality %",
        }
    )[["Model", "Emotion", "Clip", "Overall", "Emotion match", "Naturalness", "Prosody", "Pacing", "Quality %"]]
    tbl["Quality %"] = (tbl["Quality %"] * 100).round(0)
    st.dataframe(tbl.sort_values(["Emotion", "Model"]).round(2), hide_index=True, use_container_width=True)
    pick = st.selectbox(
        "Inspect",
        filt["clip_key"].tolist(),
        format_func=lambda k: id_to_label.get(k.split("|")[0], "") + " · " + k.split("|")[-1],
    )
    if pick:
        render_clip_card(filt[filt["clip_key"] == pick].iloc[0])
