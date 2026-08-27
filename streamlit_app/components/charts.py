from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd

PALETTE = {
    "primary": "#7262F9",
    "secondary": "#AC95DA",
    "pink": "#FD3488",
    "muted": "#AC95DA",
    "dark": "#3A2761",
    "light": "#F3F2FF",
}


def _layout(fig: go.Figure, *, yaxis_title: str = "", xaxis_title: str = "") -> go.Figure:
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=PALETTE["light"],
        font={"family": "Plus Jakarta Sans, Segoe UI, sans-serif", "color": PALETTE["dark"]},
        margin={"l": 20, "r": 20, "t": 40, "b": 20},
        yaxis_title=yaxis_title,
        xaxis_title=xaxis_title,
        legend={"orientation": "h", "bgcolor": "rgba(0,0,0,0)"},
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(58,39,97,0.08)")
    fig.update_yaxes(showgrid=True, gridcolor="rgba(58,39,97,0.08)")
    return fig


def ranking_bar(
    df: pd.DataFrame,
    metric_col: str,
    model_col: str = "Model",
    highlight_models: tuple[str, ...] = ("LogReg-L2", "ExtraTrees", "Stacking"),
) -> go.Figure:
    frame = df.sort_values(metric_col, ascending=False).copy()
    frame["Color"] = frame[model_col].apply(
        lambda x: PALETTE["primary"] if x in highlight_models else PALETTE["muted"]
    )
    fig = px.bar(
        frame,
        x=model_col,
        y=metric_col,
        color="Color",
        color_discrete_map="identity",
        text=metric_col,
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    return _layout(fig, yaxis_title=metric_col)


def recall_specificity_scatter(df: pd.DataFrame) -> go.Figure:
    frame = df.copy()
    frame["Size"] = frame["PR_AUC_Mean"] * 120
    fig = px.scatter(
        frame,
        x="Recall_Mean",
        y="Specificity_Mean",
        text="Model",
        size="Size",
        color="Model",
        color_discrete_sequence=[PALETTE["primary"], PALETTE["pink"], PALETTE["secondary"]],
    )
    fig.update_traces(marker={"line": {"width": 1, "color": "#FFFFFF"}})
    fig.update_layout(showlegend=False)
    return _layout(fig, xaxis_title="Recall", yaxis_title="Specificity")
