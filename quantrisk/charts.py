"""Plotly figures. Each function takes computed data and returns a figure; no maths happens here.

Palette: eight hues in a fixed order, checked for colour-blind separation between neighbours on
the dark background. Scatter charts use one hue plus text labels, because eight hues scattered
at random cannot all be told apart.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

DARK = {
    "surface": "#191919",
    "ink": "#efefef",
    "muted": "#9c9c9c",
    "grid": "#303030",
    "axis": "#474747",
    "series": ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
    "ramp": ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"],
    "band": "rgba(51,140,237,0.22)",
    "path": "rgba(156,156,156,0.16)",
}
CLOUD_SHOWN = 4000
FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'


def _figure(theme, title, x=None, y=None, height=380, legend=True):
    fig = go.Figure()
    axis = dict(
        gridcolor=theme["grid"],
        linecolor=theme["axis"],
        zerolinecolor=theme["axis"],
        tickfont_color=theme["muted"],
        title_font_color=theme["muted"],
    )
    fig.update_layout(
        title=dict(text=title, font=dict(size=16, color=theme["ink"]), x=0, xref="paper", y=0.97, yanchor="top"),
        font=dict(family=FONT, size=13, color=theme["ink"]),
        paper_bgcolor=theme["surface"],
        plot_bgcolor=theme["surface"],
        height=height,
        margin=dict(l=10, r=16, t=84 if legend else 50, b=10),
        showlegend=legend,
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font_color=theme["muted"]),
        hoverlabel=dict(bgcolor=theme["surface"], bordercolor=theme["axis"], font_color=theme["ink"]),
        xaxis={**axis, "title_text": x, "showgrid": False, "automargin": True},
        yaxis={**axis, "title_text": y, "automargin": True},
    )
    return fig


def lines(data, colors, theme, title, y=None, percent=False, reference=None):
    """One line per column, with a shared hover readout. `colors` maps column name to hue."""
    fig = _figure(theme, title, y=y, legend=data.shape[1] > 1)
    fmt = ".1%" if percent else ".2f"
    for name in data:
        fig.add_scatter(
            x=data.index,
            y=data[name],
            name=name,
            mode="lines",
            line=dict(color=colors[name], width=2),
            hovertemplate=f"%{{y:{fmt}}}",
        )
    if reference is not None:
        fig.add_hline(y=reference, line=dict(color=theme["axis"], width=1))
    fig.update_layout(hovermode="x unified")
    if percent:
        fig.update_yaxes(tickformat=".0%")
    return fig


def _place_labels(x, y, names, width, height):
    """Pick a side for each label so labels avoid each other and the points. Sizes are in pixels."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    px = (x - x.min()) / (np.ptp(x) or 1) * width
    py = (y - y.min()) / (np.ptp(y) or 1) * height
    blocked = [(a - 8, a + 8, b - 8, b + 8) for a, b in zip(px, py, strict=True)]
    sides = []
    for a, b, name in zip(px, py, names, strict=True):
        w = 8 * len(name) + 6
        options = {
            "top": (a - w / 2, a + w / 2, b + 9, b + 27),
            "bottom": (a - w / 2, a + w / 2, b - 27, b - 9),
            "right": (a + 9, a + 9 + w, b - 9, b + 9),
            "left": (a - 9 - w, a - 9, b - 9, b + 9),
        }

        def overlap(box):
            return sum(
                max(0, min(box[1], o[1]) - max(box[0], o[0])) * max(0, min(box[3], o[3]) - max(box[2], o[2]))
                for o in blocked
            )

        side = min(options, key=lambda s: overlap(options[s]))
        blocked.append(options[side])
        sides.append(side)
    return sides


def _labelled_points(fig, x, y, names, theme, color, size=11, plot_size=(380, 260)):
    fig.add_scatter(
        x=x,
        y=y,
        text=list(names),
        mode="markers",
        marker=dict(color=color, size=size, line=dict(color=theme["surface"], width=2)),
        hovertemplate="<b>%{text}</b><br>Volatility %{x:.1%}<br>Return %{y:.1%}<extra></extra>",
        showlegend=False,
        cliponaxis=False,
    )
    anchors = {
        "top": dict(yanchor="bottom", yshift=8),
        "bottom": dict(yanchor="top", yshift=-8),
        "right": dict(xanchor="left", xshift=9),
        "left": dict(xanchor="right", xshift=-9),
    }
    for a, b, name, side in zip(x, y, names, _place_labels(x, y, names, *plot_size), strict=True):
        fig.add_annotation(
            x=a,
            y=b,
            text=name,
            showarrow=False,
            font=dict(color=theme["ink"], size=12),
            bgcolor=theme["surface"],
            borderpad=1,
            opacity=0.9,
            **anchors[side],
        )


def risk_return(card, theme):
    fig = _figure(theme, "Risk against return", "Annual volatility", "Compound annual return", legend=False)
    _labelled_points(fig, card["Ann. vol"], card["Ann. return"], card.index, theme, theme["series"][0])
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(tickformat=".0%")
    return fig


def sharpe_ranking(card, theme):
    """Sharpe per ticker with its 95% interval, so overlapping ranks are visible."""
    t = card.dropna(subset=["Sharpe"]).iloc[::-1]
    fig = _figure(theme, "Sharpe ratio with 95% confidence interval", "Sharpe ratio", legend=False)
    fig.add_scatter(
        x=t["Sharpe"],
        y=t.index,
        mode="markers",
        marker=dict(color=theme["series"][0], size=12),
        error_x=dict(
            type="data",
            symmetric=False,
            array=t["Sharpe high"] - t["Sharpe"],
            arrayminus=t["Sharpe"] - t["Sharpe low"],
            color=theme["series"][0],
            thickness=2,
            width=0,
        ),
        customdata=t[["Sharpe low", "Sharpe high"]],
        hovertemplate="<b>%{y}</b><br>Sharpe %{x:.2f}<br>95%% interval %{customdata[0]:.2f} to %{customdata[1]:.2f}"
        "<extra></extra>".replace("%%", "%"),
    )
    fig.add_vline(x=0, line=dict(color=theme["axis"], width=1))
    fig.update_yaxes(type="category", showgrid=False)
    return fig


def efficient_frontier(cloud, front, assets, optimal, theme):
    """Random portfolios shaded by Sharpe, the optimiser's frontier, single assets and marked portfolios.

    `assets` has Vol/Return per ticker; `optimal` maps a label to (return, vol, sharpe).
    """
    fig = _figure(
        theme,
        "Every dot is a random portfolio; the line is the best the optimiser can do",
        "Annual volatility",
        "Expected annual return (arithmetic)",
        height=540,
    )
    if len(cloud):
        # Drawn as SVG because WebGL points cover the frontier and markers. A sample keeps that fast.
        cloud = cloud.iloc[:CLOUD_SHOWN]
        fig.add_scatter(
            x=cloud["Vol"],
            y=cloud["Return"],
            mode="markers",
            name="Random portfolios",
            showlegend=False,
            hoverinfo="skip",
            marker=dict(
                size=4,
                color=cloud["Sharpe"],
                colorscale=[[i / 4, c] for i, c in enumerate(theme["ramp"])],
                colorbar=dict(
                    title=dict(text="Sharpe", font_color=theme["muted"]),
                    thickness=12,
                    outlinewidth=0,
                    tickfont_color=theme["muted"],
                ),
            ),
        )
    fig.add_scatter(
        x=front["Vol"],
        y=front["Return"],
        mode="lines",
        name="Efficient frontier",
        line=dict(color=theme["series"][1], width=3),
        hovertemplate="Frontier<br>Volatility %{x:.1%}<br>Return %{y:.1%}<extra></extra>",
    )
    _labelled_points(fig, assets["Vol"], assets["Return"], assets.index, theme, theme["muted"], 12, (820, 380))
    for (label, (ret, vol, sharpe)), symbol in zip(optimal.items(), ("star", "diamond", "square"), strict=False):
        fig.add_scatter(
            x=[vol],
            y=[ret],
            mode="markers",
            name=label,
            marker=dict(
                symbol=symbol,
                size=20 if symbol == "star" else 14,
                color=theme["ink"],
                line=dict(color=theme["surface"], width=2),
            ),
            hovertemplate=f"<b>{label}</b><br>Sharpe {sharpe:.2f}<br>Volatility %{{x:.1%}}<br>Return %{{y:.1%}}"
            "<extra></extra>",
        )
    fig.update_xaxes(tickformat=".0%")
    fig.update_yaxes(tickformat=".0%")
    return fig


def weights(table, theme):
    """Grouped bars: one group per ticker, one colour per portfolio (columns of `table`)."""
    fig = _figure(theme, "What each portfolio holds", y="Weight", height=340)
    for i, name in enumerate(table):
        fig.add_bar(
            x=table.index,
            y=table[name],
            name=name,
            marker=dict(color=theme["series"][i], cornerradius=4),
            hovertemplate=f"<b>%{{x}}</b><br>{name} %{{y:.1%}}<extra></extra>",
        )
    fig.update_layout(bargap=0.3, bargroupgap=0.08)
    fig.update_xaxes(type="category")
    fig.update_yaxes(tickformat=".0%")
    return fig


def fan(history, paths, bands, theme, title, n_show=50):
    """History, then the simulated 5th-95th percentile band with its median and a sample of paths."""
    fig = _figure(theme, title, y="Price", height=500)
    future = pd.bdate_range(history.index[-1], periods=paths.shape[1])
    blue = theme["series"][0]
    fig.add_scatter(x=future, y=bands[2], mode="lines", line=dict(color=blue, width=1), name="95th percentile",
                    showlegend=False, hovertemplate="%{y:,.2f}")  # fmt: skip
    fig.add_scatter(x=future, y=bands[0], mode="lines", line=dict(color=blue, width=1), fill="tonexty",
                    fillcolor=theme["band"], name="5th percentile", showlegend=False,
                    hovertemplate="%{y:,.2f}")  # fmt: skip
    # One trace with gaps draws 50 paths far faster than 50 traces.
    sample = np.column_stack([paths[:n_show], np.full(min(n_show, len(paths)), np.nan)]).ravel()
    dates = np.tile(np.append(future.values, np.datetime64("NaT", "ns")), min(n_show, len(paths)))
    fig.add_scatter(x=dates, y=sample, mode="lines", line=dict(color=theme["path"], width=1),
                    name=f"{n_show} sample paths", hoverinfo="skip")  # fmt: skip
    fig.add_scatter(x=[None], y=[None], mode="markers", name="5th to 95th percentile",
                    marker=dict(symbol="square", size=12, color=theme["band"]))  # fmt: skip
    fig.add_scatter(x=future, y=bands[1], mode="lines", line=dict(color=blue, width=3), name="Median",
                    hovertemplate="%{y:,.2f}")  # fmt: skip
    fig.add_scatter(x=history.index, y=history, mode="lines", line=dict(color=theme["ink"], width=2), name="History",
                    hovertemplate="%{y:,.2f}")  # fmt: skip
    fig.update_layout(hovermode="x unified")
    return fig


def end_distribution(end, s0, var_level, theme):
    """Histogram of end prices with today's price and the 5th percentile marked."""
    fig = _figure(theme, "Where the simulated paths end", "End price", "Share of paths", legend=False)
    top = np.percentile(end, 99.5)
    counts, edges = np.histogram(end[end <= top], bins=60)
    fig.add_bar(
        x=(edges[:-1] + edges[1:]) / 2,
        y=counts / len(end),
        width=np.diff(edges) * 0.9,
        marker=dict(color=theme["series"][0]),
        hovertemplate="Around %{x:,.2f}<br>%{y:.1%} of paths<extra></extra>",
    )
    for x, label, side in ((var_level, "5th percentile", "left"), (s0, "Start", "right")):
        fig.add_vline(
            x=x,
            line=dict(color=theme["ink"], width=1.5),
            annotation=dict(text=f"{label} {x:,.0f}", font_color=theme["ink"]),
            annotation_position=f"top {side}",
        )
    fig.update_yaxes(tickformat=".0%", range=[0, counts.max() / len(end) * 1.18])  # headroom for the labels
    return fig
