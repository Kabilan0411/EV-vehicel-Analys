"""Plotly (interactive) and Matplotlib/Seaborn chart helpers — Rosso Performance Intelligence."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

TEMPLATE = "plotly_dark"
PALETTE = ["#FF2800", "#FFD700", "#007BFF", "#00A86B", "#C0C0C0", "#D40000", "#780000"]


def _finish(fig: go.Figure, title: str, xlabel: str, ylabel: str, legend_title: str | None = None,
            height: int = 430) -> go.Figure:
    fig.update_layout(
        title=dict(
            text=title,
            x=0.01,
            xanchor="left",
            y=0.97,
            yanchor="top",
            font=dict(family="Space Grotesk, sans-serif", size=16, color="#F8F9FA"),
        ),
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        template=TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(16,16,20,0.55)",
        font=dict(family="Inter, Manrope, sans-serif", color="#C0C0C0", size=12),
        height=height,
        margin=dict(l=56, r=24, t=88, b=56),
        legend=dict(
            title=dict(text=legend_title or ""),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            x=0.0,
            xanchor="left",
            bgcolor="rgba(0,0,0,0)",
            font=dict(color="#F8F9FA", size=11),
        ),
        hoverlabel=dict(bgcolor="#101014", bordercolor="#FF2800", font_color="#F8F9FA"),
    )
    fig.update_xaxes(
        automargin=True,
        tickfont=dict(size=11, color="#C0C0C0"),
        title_standoff=12,
        showgrid=False,
        linecolor="rgba(192,192,192,0.20)",
        zeroline=False,
    )
    fig.update_yaxes(
        automargin=True,
        tickfont=dict(size=11, color="#C0C0C0"),
        title_standoff=12,
        gridcolor="rgba(192,192,192,0.08)",
        linecolor="rgba(192,192,192,0.20)",
        zeroline=False,
    )
    return fig


def line_chart(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str,
               color: str | None = None, height: int = 430) -> go.Figure:
    fig = px.line(df, x=x, y=y, color=color, color_discrete_sequence=PALETTE)
    fig.update_traces(line=dict(width=2.6))
    return _finish(fig, title, xlabel, ylabel, color, height)


def bar_chart(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str,
              color: str | None = None, orientation: str = "v", barmode: str = "group",
              height: int = 430) -> go.Figure:
    fig = px.bar(df, x=x, y=y, color=color, orientation=orientation, barmode=barmode,
                 color_discrete_sequence=PALETTE)
    fig.update_traces(marker_line_width=0)
    fig = _finish(fig, title, xlabel, ylabel, color, height)
    if orientation == "v" and len(df) > 6 and pd.api.types.is_string_dtype(df[x]):
        fig.update_xaxes(tickangle=-25)
    return fig


def hist_chart(df: pd.DataFrame, x: str, title: str, xlabel: str, ylabel: str = "Frequency",
               color: str | None = None, nbins: int = 50, log_y: bool = False, height: int = 430) -> go.Figure:
    fig = px.histogram(df, x=x, color=color, nbins=nbins, log_y=log_y, color_discrete_sequence=PALETTE)
    return _finish(fig, title, xlabel, ylabel, color, height)


def box_chart(df: pd.DataFrame, x: str | None, y: str, title: str, xlabel: str, ylabel: str,
              color: str | None = None, height: int = 430) -> go.Figure:
    fig = px.box(df, x=x, y=y, color=color, color_discrete_sequence=PALETTE)
    return _finish(fig, title, xlabel, ylabel, color, height)


def heatmap_chart(pivot: pd.DataFrame, title: str, xlabel: str, ylabel: str,
                  colorbar_title: str = "Value", height: int = 460) -> go.Figure:
    fig = go.Figure(go.Heatmap(
        z=pivot.to_numpy(),
        x=[str(c) for c in pivot.columns],
        y=[str(i) for i in pivot.index],
        colorscale=[[0.0, "#101014"], [0.35, "#780000"], [0.7, "#FF2800"], [1.0, "#FFD700"]],
        colorbar=dict(title=colorbar_title),
    ))
    return _finish(fig, title, xlabel, ylabel, None, height)


def scatter_chart(df: pd.DataFrame, x: str, y: str, title: str, xlabel: str, ylabel: str,
                  color: str | None = None, hover: list[str] | None = None, height: int = 430) -> go.Figure:
    fig = px.scatter(df, x=x, y=y, color=color, hover_data=hover, opacity=0.84, color_discrete_sequence=PALETTE)
    fig.update_traces(marker=dict(size=8, line=dict(width=0.7, color="#101014")))
    return _finish(fig, title, xlabel, ylabel, color, height)


def forecast_chart(actual: pd.DataFrame, forecast: pd.DataFrame, title: str, date_col: str = "date",
                   actual_col: str = "units", forecast_col: str = "forecast",
                   ylabel: str = "EV Units", height: int = 450) -> go.Figure:
    """Observed EV sales (Electric Blue with subtle fill) followed by Ferrari Red forecast."""
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=actual[date_col], y=actual[actual_col], mode="lines", name="Observed EV Sales",
        line=dict(color="#007BFF", width=2.8),
        fill="tozeroy", fillcolor="rgba(0,123,255,0.12)",
    ))
    fig.add_trace(go.Scatter(
        x=forecast[date_col], y=forecast[forecast_col], mode="lines+markers",
        name="ML Forecast (projected)",
        line=dict(color="#FF2800", width=3.0, dash="dash"),
        marker=dict(size=8, color="#FFD700", line=dict(width=1.5, color="#FF2800")),
    ))
    if len(forecast):
        fig.add_vline(
            x=pd.to_datetime(forecast[date_col]).min().timestamp() * 1000,
            line_dash="dot",
            line_color="rgba(255,215,0,0.7)",
            annotation_text="Forecast Horizon",
            annotation_position="top left",
            annotation=dict(font=dict(color="#FFD700", size=11), yshift=-6),
        )
    return _finish(fig, title, "Month", ylabel, None, height)


def actual_vs_pred_chart(df: pd.DataFrame, pred_cols: list[str], title: str, date_col: str = "date",
                         actual_col: str = "actual", ylabel: str = "EV Units", height: int = 450) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df[date_col], y=df[actual_col], mode="lines+markers", name="Actual",
        line=dict(color="#F8F9FA", width=3), marker=dict(size=7),
    ))
    for i, c in enumerate(pred_cols):
        fig.add_trace(go.Scatter(
            x=df[date_col], y=df[c], mode="lines", name=c,
            line=dict(dash="dash", width=2.3, color=PALETTE[i % len(PALETTE)]),
        ))
    return _finish(fig, title, "Month", ylabel, None, height)


def save_corr_heatmap(corr: pd.DataFrame, path: Path, title: str = "Correlation matrix") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Variable")
    ax.set_ylabel("Variable")
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path
