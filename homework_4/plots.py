"""Charts of the training panel and representative SKU histories."""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from homework_4.config import GROUPS, MIN_INTERMITTENT_SHARE, MIN_REGULAR_SHARE
from homework_4.forecast import BASELINE, NEURAL, WEEKDAY

COLORS = dict(zip(GROUPS, ("#14766f", "#2c61a1", "#a34c27")))


def overview(train, items, weekday):
    selected = items.loc[items.eligible]
    fig, grid = plt.subplots(2, 2, figsize=(12, 7.5), layout="constrained")
    activity, sizes, calendar, volume = grid.ravel()
    cutoffs = np.array([MIN_INTERMITTENT_SHARE, MIN_REGULAR_SHARE]) * 100
    bins = np.unique(np.r_[np.arange(0, 101, 2), cutoffs])
    for group in GROUPS:
        rows = selected.loc[selected.group.eq(group)]
        activity.hist(rows.active_share_train * 100, bins=bins, color=COLORS[group],
                      label=group)
    for cutoff in cutoffs:
        activity.axvline(cutoff, color="#5e6774", lw=1, ls="--")
    activity.set(title="Регулярность продаж по товарам", xlabel="Дни с продажами с первой продажи, %",
                 ylabel="Число товаров")
    activity.legend(frameon=False)

    positive = train.loc[:, selected.index].where(lambda x: x.gt(0))
    for group in GROUPS:
        values, counts = np.unique(positive.loc[:, selected.group.eq(group)].stack(), return_counts=True)
        sizes.step(values, 100 * counts[::-1].cumsum()[::-1] / counts.sum(), where="pre", color=COLORS[group])
    sizes.set(xscale="log", yscale="log", title="Размер ненулевых продаж",
              xlabel="Продано за день, шт. (лог.)", ylabel="Доля дней с таким объёмом или выше, % (лог.)")

    calendar.bar(weekday.index, weekday.mean_units, color="#2c61a1")
    calendar.set(title="Недельный профиль продаж", ylabel="Средний дневной объём, шт.")
    calendar.ticklabel_format(axis="y", style="plain")

    totals = train.loc[:, selected.index].sum(axis=1)
    volume.plot(totals, color="#99afba", lw=0.85, label="За день")
    volume.plot(totals.rolling(7).mean(), color="#14766f", lw=1.6, label="Среднее за 7 дней")
    volume.set(title="Динамика суммарных продаж", ylabel="Шт. в день")
    volume.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    volume.xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    volume.legend(frameon=False)

    for ax in grid.ravel():
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    return fig


def example_histories(train, items):
    fig, axes = plt.subplots(3, 1, figsize=(12, 7), sharex=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        rows = items.loc[items.group.eq(group)]
        nearest = (rows.active_share_train - rows.active_share_train.median()).abs()
        code = nearest.idxmin()
        row = rows.loc[code]
        history = train.loc[row.first_sale_train:, code]
        active = history.loc[history.gt(0)]
        ax.hlines(0, history.index[0], history.index[-1], color="#99afba", lw=0.8)
        ax.vlines(active.index, 0, active, color=COLORS[group], lw=1.2)
        ax.scatter(active.index, active, color=COLORS[group], s=9)
        ax.set(ylabel="Шт.", ylim=(-0.04 * history.max(), 1.1 * history.max()))
        ax.set_title(f"{group} · {code} · {row.description_train} · "
                     f"{row.active_share_train:.1%} дней с продажами", loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[-1].set_xlim(train.index[0], train.index[-1])
    axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%m.%Y"))
    return fig


def forecast_examples(daily, items, test):
    origin = test.origin.max()
    start = origin + pd.Timedelta(days=1)
    neural = WEEKDAY if test.model.eq(WEEKDAY).any() else NEURAL
    colors = {BASELINE: "#b65c2b", neural: "#14766f"}
    labels = {BASELINE: "Seasonal naive", NEURAL: "Глобальная MLP", WEEKDAY: "MLP по дням недели"}
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, layout="constrained")
    for ax, group in zip(axes, GROUPS):
        products = items.loc[items.group.eq(group)]
        code = (products.active_share_train - products.active_share_train.median()).abs().idxmin()
        history = daily.loc[origin - pd.Timedelta(days=27):origin, code]
        selected = test.loc[test.origin.eq(origin) & test.StockCode.eq(code)].sort_values("date")
        observed = selected.loc[selected.model.eq(BASELINE)]
        ax.axvline(origin + pd.Timedelta(hours=12), color="#6e7681", ls=":", lw=1.1)
        ax.plot(history.index, history, color="#8495a3", lw=1.3, label="История")
        for model in (BASELINE, neural):
            prediction = selected.loc[selected.model.eq(model)]
            color = colors[model]
            ax.fill_between(prediction.date, prediction.P10, prediction.P90, color=color, alpha=0.16)
            ax.plot(prediction.date, prediction.P50, color=color, lw=1.6, label=labels[model])
        ax.plot(observed.date, observed.actual, color="#253444", lw=1.1, marker="o", ms=3, label="Факт")
        name = items.at[code, "description_train"]
        ax.set_title(f"{group} · {code} · {name}", loc="left")
        ax.set(ylabel="Шт.", ylim=(-0.03 * max(1, ax.get_ylim()[1]), max(1, ax.get_ylim()[1])))
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    axes[0].legend(loc="upper left", frameon=False, ncol=4, fontsize=9)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    fig.suptitle(f"Прогноз с {start:%d.%m.%Y} · линии P50, полосы P10–P90", x=0.015, ha="left")
    return fig
