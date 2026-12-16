"""Compact, self-contained figures for the HW5 notebook."""

from io import BytesIO

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Image, display
from matplotlib.ticker import PercentFormatter

from homework_5.diagnostics import PROFILES
from homework_5.model import H, L, WEEK

INK, MUTED, GRID = "#192f44", "#64748b", "#dce4eb"
BASE, NET, TREND, SEASON = "#bf5a20", "#007b70", "#285da9", "#914990"
MODELS = [("p50", "Недельный P50", BASE), ("nbeats", "N-BEATS", NET)]
MEASURES = [("mae", "MAE, шт."), ("mase", "MASE₇")]


def style():
    plt.rcParams.update({
        "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.titlesize": 12, "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 6, "ytick.major.pad": 5,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.65, "legend.frameon": False,
        "legend.fontsize": 9.5, "figure.constrained_layout.wspace": 0.06,
        "lines.linewidth": 1.8, "lines.markersize": 4,
    })


def show(fig):
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=145, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    display(Image(data=buffer.getvalue(), width=1050))


def reconstruction(errors, test, atol):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.05), layout="constrained")
    e = errors.final
    a.hist(e[e > 0], bins=np.logspace(-21, -10, 23), color=TREND, rwidth=0.88)
    a.set(xscale="log", xlabel="Абсолютная ошибка, шт. · лог. шкала", ylabel="Число точек",
          title="Остаток после восстановления")
    a.axvline(atol, color=BASE, ls="--", lw=1.3)
    a.text(0.90, 0.88, "Допуск", ha="right", color=BASE, transform=a.transAxes)
    a.text(0.90, 0.68, f"Нулевой остаток\n{(e == 0).sum():,} точек".replace(",", " "),
           ha="right", va="top", transform=a.transAxes)
    for data, color, label in [(test.clipping, BASE, "Отсечение"), (test.rounding.abs(), NET, "Округление")]:
        levels = np.geomspace(1e-5, 20, 200)
        share = 1 - np.searchsorted(np.sort(data), levels) / len(data)
        b.plot(levels, share, color=color, label=label)
    b.set(xscale="log", title="Насколько велики сами поправки",
          xlabel="Модуль поправки, шт. · лог. шкала", ylabel="Доля точек не ниже порога")
    b.yaxis.set_major_formatter(PercentFormatter(1))
    b.legend(loc="upper right")
    return fig


def overall(metrics):
    row = metrics.iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(11, 1.95), layout="constrained")
    for ax, (metric, label) in zip(axes, MEASURES):
        ax.set_title(f"{label}     {row[metric + '_change_pct']:+.1f}%")
        for i, (key, name, color) in enumerate(MODELS):
            value = row[f"{metric}_{key}"]
            ax.barh(1 - i, value, height=0.53, color=color)
            ax.annotate(f"{value:.3f}", (value, 1 - i), (6, 0), textcoords="offset points", va="center")
        ax.set(yticks=[1, 0], yticklabels=[m[1] for m in MODELS], ylim=(-0.5, 1.5))
        ax.set_xlim(0, 1.22 * row[f"{metric}_p50"])
        ax.grid(False)
    return fig


def between_items(items):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.1), layout="constrained")
    ticks = [0, 0.1, 1, 5, 20, 100, 500]
    for ax in (a, b):
        ax.set_xscale("asinh", linear_width=0.10)
        ax.set(xticks=ticks, xlim=(-0.01, 640))
        ax.xaxis.set_major_formatter("{x:g}")
    for key, name, color in MODELS:
        x = items[f"mae_{key}"]
        a.step(np.sort(x), np.arange(1, len(x) + 1) / len(x), where="post", label=name, color=color)
    a.set(title="Распределение MAE по товарам", xlabel="MAE, шт.", ylabel="Доля товаров с MAE ≤ x", ylim=(0, 1.04))
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(loc="lower right")
    x, y = items.mae_p50, items.mae_nbeats
    b.set_yscale("asinh", linear_width=0.1)
    b.set(yticks=ticks, ylim=a.get_xlim(), xlabel="MAE недельного P50, шт.", ylabel="MAE N-BEATS, шт.",
          title="Парные ошибки по 98 прогнозам")
    b.yaxis.set_major_formatter("{x:g}")
    b.plot([0, 600], [0, 600], "--", color=INK, lw=1, label="Равенство")
    for mask, color, name, alpha in [(y < x, NET, "Лучше", 0.27), (y > x, BASE, "Хуже", 0.85)]:
        b.scatter(x[mask], y[mask], s=11, c=color, alpha=alpha, edgecolors="none", label=name)
    b.scatter(x[y == x], y[y == x], color=MUTED, s=6, zorder=3)
    for code, offset in [("47556B", (5, 4)), ("23084", (-50, 1)), ("20971", (4, -10))]:
        b.annotate(code, (x[code], y[code]), offset, textcoords="offset points", fontsize=9, color=INK)
    b.legend(loc="lower right")
    return fig


def horizon(table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.15), layout="constrained")
    for ax, (metric, label) in zip(axes, MEASURES):
        for day in (2, 9):
            ax.axvspan(day - 0.32, day + 0.32, color="#edf1f5", lw=0)
        ax.axvline(7.5, color=MUTED, ls=":", lw=1)
        for key, name, color in MODELS:
            ax.plot(table.index, table[f"{metric}_{key}"], marker="o", color=color, label=name)
        ax.set(xticks=table.index, xlabel="Шаг прогноза, дни", title=label, xlim=(0.7, H + 0.3))
    axes[0].legend(loc="lower right")
    return fig


def profiles(table):
    df = table.loc[[*PROFILES, "Нет продаж", "Остальные"]]
    y = np.arange(len(df))
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 4.1), layout="constrained")
    for ax, (metric, label) in zip(axes, MEASURES):
        ax.set_title(label)
        ax.hlines(y, df[f"{metric}_p50"], df[f"{metric}_nbeats"], color="#b4c0ca", lw=2)
        for key, name, color in MODELS:
            ax.scatter(df[f"{metric}_{key}"], y, color=color, label=name, s=36, zorder=3)
        for i, change in enumerate(df[f"{metric}_change_pct"]):
            ax.text(1.0, i, f"{change:+.1f}%", ha="right", va="center", color=BASE if change > 0 else NET,
                    transform=ax.get_yaxis_transform(), fontsize=9)
        end = df[f"{metric}_p50"].max()
        ax.set_xlim(-0.025 * end, 1.3 * end)
        ax.set_xticks(ax.get_xticks()[(ax.get_xticks() >= 0) & (ax.get_xticks() <= end * 1.05)])
        ax.set_ylim(len(df) - 0.5, -0.5)
        ax.grid(False)
        ax.grid(axis="x")
    axes[0].set_yticks(y, [f"{p}  ({n // H})" for p, n in df.n.items()])
    axes[1].legend(loc="lower right", bbox_to_anchor=(1, 1.0), ncol=2)
    return fig


def semantics(windows, control):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained")
    active = windows.loc[windows.zeros <= 0.5]
    bins = [-1, -0.4, -0.2, 0, 0.2, 0.4, 1]
    groups = pd.cut(active["shift"], bins, include_lowest=True)
    q = active.trend_drift.groupby(groups, observed=True).quantile([0.25, 0.5, 0.75]).unstack()
    x = np.arange(len(q))
    a.axhline(0, color=INK, lw=0.9)
    a.vlines(x, q[0.25], q[0.75], lw=7, color="#b4cde8", label="P25–P75")
    a.scatter(x, q[0.5], color=TREND, label="Медиана", zorder=3)
    a.set(xticks=x, xticklabels=["≤ −0.4", "до −0.2", "до 0", "до 0.2", "до 0.4", "> 0.4"],
          title="Продлевает ли тренд недавний рост?", ylabel="T₁₄ − T₁, шт.", xlabel="Сдвиг уровня за 56 дней")
    a.legend(loc="lower left", ncol=2)
    a.set_ylim(q[0.25].min() * 1.32, 0.12)
    x = np.arange(len(control))
    for offset, key, label, color in [(-0.18, "own", "Свой товар", SEASON), (0.18, "other", "Другие", "#91a4b7")]:
        bars = b.bar(x + offset, control[key], width=0.33, label=label, color=color)
        b.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
    b.set(xticks=x, xticklabels=control.index, ylabel="Средняя корреляция", ylim=(0, 1),
          title="Насколько индивидуальна неделя?")
    b.legend(loc="upper center", ncol=2)
    return fig


def detail(series, test, code):
    """Full context above, then two aligned views of the 14-day forecast."""
    fig, axes = plt.subplots(3, 2, figsize=(11.6, 6.05), sharey="row", layout="constrained",
                             height_ratios=(0.8, 1.25, 1.2))
    for col, origin in enumerate([test.origin.min(), test.origin.max()]):
        h = series.loc[:origin, code].tail(L)
        f = test.loc[test.StockCode.eq(code) & test.origin.eq(origin)].sort_values("date")
        d = pd.DatetimeIndex(f.date)
        boundary = d[0] - pd.Timedelta(hours=12)
        top, mid, bottom = axes[:, col]
        top.plot(h.index, h, color=MUTED, lw=1.2, label="История")
        top.fill_between(h.index, h, color="#e7eef4")
        top.axvspan(boundary, d[-1], color="#e1f3ef", lw=0)
        top.axvline(boundary, color=NET, ls="--", lw=1.2)
        top.plot(d, f.actual, color=INK, lw=1.25)
        top.set_xticks([*h.index[::14], d[0], d[-1]])
        top.set_xlim(h.index[0], d[-1])
        top.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
        p50, net = ((f.actual - f[key]).abs().mean() for key in ["P50", "nbeats"])
        top.set_title(f"{code}   ·   {d[0]:%d.%m}–{d[-1]:%d.%m}   ·   MAE   P50 {p50:.2f}   /   сеть {net:.2f}",
                      fontsize=10.6)
        mid.plot(d, f.actual, "o-", color=INK, lw=1.4, ms=4.8, label="Факт")
        mid.plot(d, f.P50, "--", color=BASE, lw=1.6, label="P50")
        mid.plot(d, f.nbeats, color=NET, lw=2.1, label="N-BEATS")
        bottom.axhline(0, lw=0.9, color=MUTED)
        bottom.plot(d, f.trend, color=TREND, lw=2, label="Тренд")
        bottom.plot(d, f.seasonality, "o-", color=SEASON, label="Сезонность")
        bottom.bar(d, f.clipping, width=0.55, color="#cd8c31", alpha=0.8, label="Отсечение")
        bottom.plot(d, f.rounding, "x", color=INK, ms=4.3, label="Округление")
        for ax in (mid, bottom):
            ax.set_xlim(boundary, d[-1] + pd.Timedelta(hours=12))
            ax.set_xticks(d[[0, 2, 4, 6, 8, 10, 13]])
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
            for sat in d[d.dayofweek == 5]:
                ax.axvspan(sat - pd.Timedelta(hours=12), sat + pd.Timedelta(hours=12), color="#eff2f6", lw=0, zorder=-1)
            ax.margins(y=0.11)
        mid.tick_params(labelbottom=False)
    for ax, label in zip(axes[:, 0], ["Обзор, шт.", "Продажи, шт.", "Вклады, шт."]):
        ax.set_ylabel(label)
    handles = [h for ax in axes[:, 0] for h in ax.get_legend_handles_labels()[0]]
    fig.legend(handles=handles, loc="outside upper center", ncol=8, columnspacing=1.3, handlelength=2)
    return fig


def sensitivity(changes, codes):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(11, 3.4), layout="constrained")
    selected = changes.groupby(["scenario", "StockCode"])[["trend", "seasonality", "raw", "nbeats"]].mean()
    vmax = selected.loc[(slice(None), list(codes)), :].to_numpy().max()
    for ax, (scenario, title) in zip(axes, [("+1", "Прибавили 1 шт."), ("spike", "Прибавили три масштаба ряда")]):
        data = selected.loc[scenario].loc[codes].to_numpy()
        ax.grid(False)
        ax.imshow(data, cmap="BuGn", vmin=0, vmax=vmax, aspect="auto")
        for (i, j), value in np.ndenumerate(data):
            ax.text(j, i, f"{value:.3f}", va="center", ha="center",
                    color="white" if value > 0.65 * vmax else INK)
        ax.set(yticks=np.arange(len(codes)), yticklabels=codes, xticks=range(4),
               xticklabels=["Тренд", "Сезонность", "До правок", "Прогноз"], title=title)
    return fig
