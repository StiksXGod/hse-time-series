"""Графики прогноза, ошибок и согласованности."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from homework_3.experiment import METHODS
from homework_3.hierarchy import AWAY, HOME, TOTAL


INK = "#172D45"
MUTED = "#536579"
GRID = "#DFE7EE"
COLORS = {"base": "#A5581C", "bottom_up": "#60539E", "wls": "#087E80"}
STYLES = {"base": "--", "bottom_up": ":", "wls": "-"}


def style(ax, axis="y"):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.tick_params(length=0, pad=5, colors=MUTED)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)


def heading(fig, title, caption):
    height = fig.get_figheight()
    fig.suptitle(title, x=0.08, y=1 - 0.18 / height, ha="left", va="top",
                 fontsize=20, weight="bold", color=INK)
    fig.text(0.08, 1 - 0.62 / height, caption, va="top", fontsize=11, color=MUTED)


def forecast_figure(predictions, nodes, horizon):
    starts = predictions.origin.drop_duplicates().iloc[::horizon]
    example = predictions.loc[predictions.origin.isin(starts)]
    first_external = nodes.index[nodes.parent.eq(AWAY)][0]
    panels = [TOTAL, HOME, AWAY, "United Kingdom", "EIRE", first_external]
    fig, axes = plt.subplots(3, 2, figsize=(11, 8.25), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.85, bottom=0.14, hspace=0.42, wspace=0.20)
    heading(fig, "Продажи и прогноз на трёх уровнях",
            "Показаны пять неперекрывающихся прогнозов по четыре недели.")

    for ax, node in zip(axes.flat, panels):
        data = example.loc[example.node.eq(node)]
        style(ax)
        ax.set_title(nodes.at[node, "name"], loc="left", color=INK, fontsize=11, weight="bold")
        ax.plot(data.week, data.actual, color=INK, lw=1.5, marker="o", ms=3.0)
        for _, path in data.groupby("origin", sort=False):
            ax.axvline(path.week.iloc[0], color=GRID, lw=0.8, zorder=0)
            for method in METHODS:
                ax.plot(path.week, path[method], color=COLORS[method], ls=STYLES[method], lw=1.7)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

    for ax in axes[:, 0]:
        ax.set_ylabel("Продажи, шт.")
    fig.supxlabel("Начало недели, 2011 год", y=0.079, color=MUTED, fontsize=11)
    handles = [Line2D([], [], color=INK, lw=1.5, marker="o", ms=3, label="Факт")]
    handles += [Line2D([], [], color=COLORS[key], ls=STYLES[key], lw=2, label=label)
                for key, label in METHODS.items()]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.013), frameon=False)
    return fig


def error_figure(metrics, nodes):
    data = metrics.loc[metrics.scope.eq("node")].pivot(
        index="group", columns="method", values="WAPE_pct",
    ).reindex(nodes.index)
    fig, ax = plt.subplots(figsize=(11, 6), facecolor="white")
    fig.subplots_adjust(left=0.33, right=0.975, top=0.84, bottom=0.18)
    heading(fig, "Ошибка прогноза по узлам",
            "Все четыре шага на каждом из 17 тестовых стартов. Меньше — лучше.")
    style(ax, axis="x")
    y = np.arange(len(data))
    for offset, (key, label) in zip([-0.23, 0, 0.23], METHODS.items()):
        ax.barh(y + offset, data[key], 0.21, color=COLORS[key], label=label)
    ax.set_yticks(y, nodes.name)
    ax.invert_yaxis()
    ax.set_xlabel("WAPE, %")
    ax.axhline(0.5, color=GRID, lw=0.8)
    ax.axhline(2.5, color=GRID, lw=0.8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.62, 0.01),
               ncol=3, frameon=False)
    return fig


def coherence_figure(gaps, nodes):
    data = gaps.set_index(["origin", "node"])[list(METHODS)].abs().groupby(level=[0, 1]).max()
    fig, ax = plt.subplots(figsize=(11, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.83, bottom=0.24)
    heading(fig, "Разрыв между родителем и суммой детей",
            "Для каждого старта показан наибольший модуль разрыва за четыре шага.")
    style(ax)

    for parent, color, marker in zip([TOTAL, HOME, AWAY], [INK, "#B05D21", "#60539E"], ["o", "s", "^"]):
        series = data.xs(parent, level="node").base
        ax.plot(series.index, series, color=color, marker=marker, markersize=4, linewidth=1.6,
                label=nodes.at[parent, "name"])
    reconciled = data[["bottom_up", "wls"]].groupby(level="origin").max().max(axis=1)
    ax.plot(reconciled.index, reconciled, color=COLORS["wls"], lw=2, ls="--",
            label="Оба метода после согласования")
    ax.set_xlabel("Дата старта прогноза, 2011 год")
    ax.set_ylabel("Максимальный разрыв, шт.")
    ax.set_ylim(bottom=-2)
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.53, 0.008),
               ncol=2, frameon=False)
    return fig
