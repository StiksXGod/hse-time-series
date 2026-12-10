from textwrap import fill

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from homework_3.experiment import METHODS
from homework_3.hierarchy import AWAY, HOME, LEVEL_NAMES, TOTAL


INK = "#172D45"
MUTED = "#536579"
GRID = "#DFE7EE"
COLORS = {"base": "#A34E17", "bottom_up": "#65499D", "wls": "#007578"}
STYLES = {"base": "--", "bottom_up": "-", "wls": "-."}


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


def dynamics_figure(weekly, periods):
    trend = weekly[[TOTAL, AWAY]].rolling(8).mean()
    share = 100 * weekly[AWAY] / weekly[TOTAL].where(weekly[TOTAL].gt(0))
    trend_share = 100 * trend[AWAY] / trend[TOTAL].where(trend[TOTAL].gt(0))

    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.77, bottom=0.19, hspace=0.32)
    heading(fig, "Как менялись объём и состав продаж",
            "Скользящее окно включает текущую и семь предыдущих недель.")

    for ax, series, smooth, title in zip(
        axes, [weekly[TOTAL], share], [trend[TOTAL], trend_share],
        ["Общий объём, шт.", "Доля вне Великобритании и Ирландии, %"],
    ):
        style(ax)
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=INK)
        ax.plot(series.index, series, color="#8C9CAB", lw=1.1, marker="o", ms=2.8)
        ax.plot(smooth.index, smooth, color=COLORS["wls"], lw=2.2)
        ax.set_ylim(bottom=0)
        for weeks in list(periods.values())[1:]:
            ax.axvline(weeks[0], color=MUTED, lw=0.8, ls=":")
    for name, weeks in periods.items():
        midpoint = weeks[0] + (weeks[-1] - weeks[0]) / 2
        axes[0].text(midpoint, 1.15, name, transform=axes[0].get_xaxis_transform(),
                     ha="center", va="bottom", color=MUTED, fontsize=9)

    axes[-1].set_xticks(weekly.index[::8])
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    axes[-1].set_xlabel("Начало недели")
    handles = [
        Line2D([], [], color="#8C9CAB", marker="o", ms=3, label="За неделю"),
        Line2D([], [], color=COLORS["wls"], lw=2.2, label="Окно из 8 недель"),
    ]
    fig.legend(handles=handles, ncol=2, loc="lower center", frameon=False, bbox_to_anchor=(0.5, 0.02))
    return fig


def activity_figure(weekly, nodes, periods):
    leaves = nodes.index[nodes.level.eq(2)]
    data = weekly.loc[:, leaves].T
    dates = mdates.date2num(weekly.index)
    edges = np.r_[dates - 3.5, dates[-1] + 3.5]
    fig, ax = plt.subplots(figsize=(11, 4.2), facecolor="white")
    fig.subplots_adjust(left=0.16, right=0.945, top=0.73, bottom=0.18)
    heading(fig, "Недели с продажами на конечных рынках",
            "Светло-серые ячейки — недели без продаж. Цвет остальных ячеек показывает объём.")

    style(ax, axis="x")
    ax.grid(False)
    ax.set_facecolor("#EDF1F4")
    upper = max(2, data.max().max())
    volume_colors = LinearSegmentedColormap.from_list(
        "weekly_sales", ["#C4DDEE", "#5693BF", "#174A7E", "#09294B"],
    )
    tiles = ax.pcolormesh(edges, np.arange(len(leaves) + 1), data.where(data.gt(0)),
                          cmap=volume_colors, norm=LogNorm(vmin=1, vmax=upper),
                          edgecolors="white", linewidth=0.18)
    ax.set_yticks(np.arange(len(leaves)) + 0.5, nodes.loc[leaves, "name"])
    ax.invert_yaxis()
    for weeks in list(periods.values())[1:]:
        ax.axvline(mdates.date2num(weeks[0]) - 3.5, color=INK, lw=1)
    for name, weeks in periods.items():
        midpoint = weeks[0] + (weeks[-1] - weeks[0]) / 2
        ax.text(midpoint, 1.025, name, transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", color=MUTED, fontsize=9)
    ax.set_xticks(weekly.index[::8])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m.%Y"))
    ax.set_xlabel("Начало недели")
    ticks = [tick for tick in [1, 5, 20, 100, 400] if tick <= upper]
    legend = fig.colorbar(tiles, ax=ax, pad=0.035, fraction=0.04, ticks=ticks)
    legend.set_label("Продажи, шт. (лог. шкала)")
    legend.ax.set_yticklabels([str(tick) for tick in ticks])
    legend.outline.set_visible(False)
    return fig


def forecast_figure(predictions, nodes, horizon):
    starts = predictions.origin.drop_duplicates().iloc[::horizon]
    example = predictions.loc[predictions.origin.isin(starts)]
    rows = (len(nodes) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(11.5, 2.7 * rows), sharex=True, facecolor="white")
    fig.subplots_adjust(left=0.09, right=0.98, top=0.83, bottom=0.13, hspace=0.52, wspace=0.28)
    heading(fig, "Недельные продажи и прогнозы по рынкам",
            f"{len(starts)} неперекрывающихся окон. На конечных рынках bottom-up совпадает с исходным прогнозом.")

    for ax, node in zip(axes.flat, nodes.index):
        data = example.loc[example.node.eq(node)]
        style(ax)
        name = fill(nodes.at[node, "name"], width=30)
        ax.set_title(name, loc="left", color=INK, fontsize=10.5, weight="bold")
        ax.plot(data.week, data.actual, color=INK, lw=1.4, marker="o", ms=3.0, zorder=4)
        methods = list(METHODS) if nodes.at[node, "level"] < 2 else ["base", "wls"]
        for _, path in data.groupby("origin", sort=False):
            ax.axvline(path.week.iloc[0], color=GRID, lw=0.95, zorder=0)
            for method in methods:
                ax.plot(path.week, path[method], color=COLORS[method], ls=STYLES[method], lw=1.7)
        ax.set_ylim(bottom=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))

    for ax in axes.flat[len(nodes):]:
        ax.set_visible(False)

    fig.supylabel("Продажи, шт.", x=0.02, color=MUTED, fontsize=11)
    fig.supxlabel("Начало недели, 2011 год", y=0.076, color=MUTED, fontsize=11)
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
            f"В оценку каждого узла вошло {metrics.loc[metrics.scope.eq('node'), 'points'].iat[0]} недельных прогнозов.")
    style(ax, axis="x")
    y = np.arange(len(data))
    for offset, (key, label) in zip([-0.23, 0, 0.23], METHODS.items()):
        ax.barh(y + offset, data[key], 0.21, color=COLORS[key], label=label)
    ax.set_yticks(y, nodes.name)
    ax.invert_yaxis()
    ax.set_xlabel("WAPE, %")
    for level in sorted(nodes.level.unique())[:-1]:
        ax.axhline(nodes.level.le(level).sum() - 0.5, color=GRID, lw=0.8)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.62, 0.01),
               ncol=3, frameon=False)
    return fig


def horizon_figure(metrics):
    data = metrics.loc[metrics.scope.eq("level")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharex=True, sharey=True, facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.98, top=0.74, bottom=0.28, wspace=0.19)
    fig.suptitle("Ошибка по неделям горизонта", x=0.08, y=0.95, ha="left",
                 fontsize=20, weight="bold", color=INK)

    for (level, name), ax in zip(LEVEL_NAMES.items(), axes):
        style(ax)
        ax.set_title(name, loc="left", fontsize=11, weight="bold", color=INK)
        for key in ["bottom_up", "base", "wls"]:
            rows = data.loc[data.group.eq(level) & data.method.eq(key)].sort_values("step")
            ax.plot(rows.step, rows.WAPE_pct, color=COLORS[key], ls=STYLES[key],
                    marker="o", ms=3.5, lw=1.7, label=METHODS[key])
    axes[0].set_xticks(sorted(data.step.unique()))
    axes[0].set_ylabel("WAPE, %")
    fig.supxlabel("Неделя после старта прогноза", y=0.14, color=MUTED, fontsize=11)
    handles = [Line2D([], [], color=COLORS[key], ls=STYLES[key], lw=2, marker="o", ms=3.5, label=label)
               for key, label in METHODS.items()]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.025), ncol=3, frameon=False)
    return fig


def coherence_figure(gaps, nodes):
    data = gaps.set_index(["origin", "node"])[list(METHODS)].abs().groupby(level=[0, 1]).max()
    fig, ax = plt.subplots(figsize=(11, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.08, right=0.975, top=0.83, bottom=0.24)
    heading(fig, "Расхождение прогнозов между уровнями",
            "По каждому старту показан максимальный разрыв между прогнозом узла и суммой его дочерних.")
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
