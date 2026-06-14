import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Prompt Engineering Benchmark",
    page_icon="🧠",
    layout="wide"
)

# ── Load results ──────────────────────────────────────────
@st.cache_data
def load_data():
    raw     = pd.read_csv("results/raw_results.csv")
    summary = pd.read_csv("results/summary.csv")
    return raw, summary

raw_df, summary_df = load_data()

COLORS = {
    "zero_shot"       : "#7F77DD",
    "few_shot"        : "#1D9E75",
    "chain_of_thought": "#EF9F27"
}

# ── Header ────────────────────────────────────────────────
st.title("🧠 Prompt Engineering Benchmark")
st.markdown("Comparing **Zero-shot**, **Few-shot**, and **Chain-of-Thought** prompting strategies on a sentiment analysis task using Llama 3.3 70B via Groq.")
st.divider()

# ── Top KPI cards ─────────────────────────────────────────
st.subheader("📊 Strategy Summary")
col1, col2, col3 = st.columns(3)

for col, (_, row) in zip([col1, col2, col3], summary_df.iterrows()):
    with col:
        st.metric(
            label    = row["strategy"].replace("_", " ").title(),
            value    = f"{row['accuracy']}%",
            delta    = f"Avg {row['avg_latency_ms']:.0f}ms · {row['avg_total_tokens']:.0f} tokens"
        )

st.divider()

# ── Row 1: Accuracy + Latency ─────────────────────────────
col_a, col_b = st.columns(2)

with col_a:
    st.subheader("🎯 Accuracy by Strategy")
    fig_acc = px.bar(
        summary_df,
        x="strategy", y="accuracy",
        color="strategy",
        color_discrete_map=COLORS,
        text="accuracy",
        labels={"accuracy": "Accuracy (%)", "strategy": ""},
        range_y=[0, 105]
    )
    fig_acc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_acc.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_acc, use_container_width=True)

with col_b:
    st.subheader("⚡ Avg Latency by Strategy (ms)")
    fig_lat = px.bar(
        summary_df,
        x="strategy", y="avg_latency_ms",
        color="strategy",
        color_discrete_map=COLORS,
        text="avg_latency_ms",
        labels={"avg_latency_ms": "Latency (ms)", "strategy": ""}
    )
    fig_lat.update_traces(texttemplate="%{text:.0f}ms", textposition="outside")
    fig_lat.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_lat, use_container_width=True)

# ── Row 2: Token usage + Accuracy vs Cost scatter ─────────
col_c, col_d = st.columns(2)

with col_c:
    st.subheader("🪙 Avg Token Usage Breakdown")
    fig_tok = go.Figure()
    for _, row in summary_df.iterrows():
        fig_tok.add_trace(go.Bar(
            name=row["strategy"],
            x=[row["strategy"]],
            y=[row["avg_input_tokens"]],
            marker_color=COLORS[row["strategy"]],
            opacity=0.9,
            legendgroup=row["strategy"]
        ))
        fig_tok.add_trace(go.Bar(
            name=row["strategy"] + " (output)",
            x=[row["strategy"]],
            y=[row["avg_output_tokens"]],
            marker_color=COLORS[row["strategy"]],
            opacity=0.4,
            legendgroup=row["strategy"],
            showlegend=False
        ))
    fig_tok.update_layout(
        barmode="stack",
        plot_bgcolor="rgba(0,0,0,0)",
        yaxis_title="Tokens",
        xaxis_title="",
        legend_title="Strategy"
    )
    st.plotly_chart(fig_tok, use_container_width=True)

with col_d:
    st.subheader("💡 Accuracy vs Token Cost")
    fig_scatter = px.scatter(
        summary_df,
        x="avg_total_tokens", y="accuracy",
        color="strategy",
        color_discrete_map=COLORS,
        size="avg_latency_ms",
        text="strategy",
        labels={
            "avg_total_tokens": "Avg Total Tokens",
            "accuracy": "Accuracy (%)"
        },
        size_max=40
    )
    fig_scatter.update_traces(textposition="top center")
    fig_scatter.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig_scatter, use_container_width=True)

st.divider()

# ── Per-sample results table ───────────────────────────────
st.subheader("🔍 Per-Sample Results")

strategy_filter = st.selectbox(
    "Filter by strategy",
    ["All"] + list(raw_df["strategy"].unique())
)

filtered = raw_df if strategy_filter == "All" else raw_df[raw_df["strategy"] == strategy_filter]

correct_filter = st.radio(
    "Show",
    ["All", "Correct only", "Wrong only"],
    horizontal=True
)

if correct_filter == "Correct only":
    filtered = filtered[filtered["correct"] == True]
elif correct_filter == "Wrong only":
    filtered = filtered[filtered["correct"] == False]

display_cols = ["strategy", "id", "text", "true_label", "predicted", "correct", "latency_ms", "total_tokens"]
st.dataframe(
    filtered[display_cols].style.map(
        lambda v: "background-color: #d4edda" if v == True else (
                  "background-color: #f8d7da" if v == False else ""),
        subset=["correct"]
    ),
    use_container_width=True,
    height=400
)

st.divider()

# ── Insights ───────────────────────────────────────────────
st.subheader("📝 Key Insights")

best = summary_df.loc[summary_df["accuracy"].idxmax(), "strategy"]
fastest = summary_df.loc[summary_df["avg_latency_ms"].idxmin(), "strategy"]
cheapest = summary_df.loc[summary_df["avg_total_tokens"].idxmin(), "strategy"]

st.markdown(f"""
- 🏆 **Most accurate**: `{best.replace('_', ' ').title()}` with **{summary_df.loc[summary_df['strategy']==best, 'accuracy'].values[0]}%** accuracy
- ⚡ **Fastest**: `{fastest.replace('_', ' ').title()}` at **{summary_df.loc[summary_df['strategy']==fastest, 'avg_latency_ms'].values[0]:.0f}ms** avg latency
- 🪙 **Most token-efficient**: `{cheapest.replace('_', ' ').title()}` using only **{summary_df.loc[summary_df['strategy']==cheapest, 'avg_total_tokens'].values[0]:.0f}** tokens on average
- 🤔 **Chain-of-Thought underperformed** here — likely because the model's reasoning steps introduced label extraction errors on a simple classification task
""")

st.divider()
st.caption("Built with Streamlit · Groq API · Llama 3.3 70B · Prompt Engineering Benchmark Project")