"""The bar chart used on every page. Bars are always green (the accent colour)."""
import plotly.graph_objects as go
import streamlit as st

from src.ui.palette import FONT_UI, tokens

PLOT_CONFIG = {"displayModeBar": False, "responsive": True}


def bar_chart(labels, values, xlabel, mode, percent=False):
    """Horizontal green bars, first item on top, with the value at the end of each bar."""
    t = tokens(mode)
    labels = [str(label) for label in labels]
    values = [float(value) for value in values]
    fmt = ".1%" if percent else ",.0f"
    limit = 1.12 if percent else max(max(values, default=0) * 1.16, 1)
    axis = {"zeroline": False, "showline": True, "linecolor": t["line_strong"], "fixedrange": True, "automargin": True}

    fig = go.Figure(go.Bar(
        x=values, y=labels, orientation="h", marker={"color": t["accent"]},
        texttemplate="%{x:" + fmt + "}", textposition="outside", cliponaxis=False,
        textfont={"size": 11, "color": t["ink"]},
        hovertemplate="<b>%{y}</b><br>" + xlabel + ": <b>%{x:" + fmt + "}</b><extra></extra>",
    ))
    fig.update_layout(
        height=max(190, 32 * len(labels) + 76), margin={"l": 8, "r": 18, "t": 10, "b": 8}, bargap=0.34,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_UI, "size": 12, "color": t["muted"]},
        hoverlabel={"bgcolor": t["surface"], "bordercolor": t["line_strong"], "font": {"color": t["ink"]}},
        xaxis={**axis, "range": [0, limit], "gridcolor": t["grid"], "tickformat": ".0%" if percent else ",.0f",
               "tickvals": [0, .25, .5, .75, 1] if percent else None,
               "tickfont": {"size": 11, "color": t["muted"]}, "title": {"text": xlabel, "font": {"size": 12}}},
        yaxis={**axis, "autorange": "reversed", "showgrid": False, "ticksuffix": "  ",
               "tickfont": {"size": 12, "color": t["ink"]}},
    )
    return fig


def show_bars(labels, values, xlabel, mode, percent=False):
    st.plotly_chart(bar_chart(labels, values, xlabel, mode, percent), theme=None, config=PLOT_CONFIG, width="stretch")


def confusion_chart(matrix, names, mode):
    """Rows = real class, columns = predicted class. Each cell is a number of models.

    Margins are wide enough for the long class names, and the tick labels are set
    explicitly. A narrow margin is what cut the labels down to dashes."""
    t = tokens(mode)
    names = [str(name) for name in names]
    tick_values = [0, 1, 2]
    tick_font = {"size": 11, "color": t["ink"]}
    fig = go.Figure(go.Heatmap(
        z=matrix, x=tick_values, y=tick_values, text=matrix, texttemplate="%{text}",
        colorscale=[[0, t["surface"]], [1, t["accent"]]], showscale=False,
        hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Models: <b>%{z}</b><extra></extra>",
    ))
    fig.update_layout(
        height=360, margin={"l": 150, "r": 20, "t": 20, "b": 110},
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font={"family": FONT_UI, "size": 12, "color": t["muted"]},
        xaxis={"title": {"text": "Predicted class", "font": {"color": t["ink"]}},
               "tickmode": "array", "tickvals": tick_values, "ticktext": names,
               "showticklabels": True, "tickfont": tick_font, "automargin": True,
               "side": "bottom", "showgrid": False, "zeroline": False},
        yaxis={"title": {"text": "Actual class", "font": {"color": t["ink"]}},
               "tickmode": "array", "tickvals": tick_values, "ticktext": names,
               "showticklabels": True, "tickfont": tick_font, "automargin": True,
               "autorange": "reversed", "showgrid": False, "zeroline": False},
    )
    return fig


def show_confusion(matrix, names, mode):
    st.plotly_chart(confusion_chart(matrix, names, mode), theme=None, config=PLOT_CONFIG, width="stretch")
