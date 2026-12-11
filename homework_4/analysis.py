"""Prepare and profile the daily SKU panel for probabilistic demand forecasting."""

from pathlib import Path

import numpy as np
import pandas as pd

from homework_1.retail_ts.data import clean_transactions, load_transactions, locate_dataset
from homework_4 import config

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WEEKDAYS = ("Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс")


def build_panel():
    source = locate_dataset(REPO / "homework_1")
    clean = clean_transactions(load_transactions(source))
    sales = clean.sales
    service_code = sales.StockCode.isin(config.NON_MERCHANDISE) | sales.StockCode.str.startswith("GIFT_")
    removed = sales.loc[service_code].groupby("StockCode").agg(
        description=("Description", "first"), rows=("Quantity", "size"), units=("Quantity", "sum"),
    )
    merchandise = sales.loc[~service_code]
    dates = pd.date_range(config.PANEL_START, config.PANEL_END, freq="D", name="date")
    in_calendar = merchandise.date.between(dates[0], dates[-1])
    transactions = merchandise.loc[in_calendar]
    daily = (
        transactions.groupby(["date", "StockCode"]).Quantity.sum().unstack(fill_value=0)
        .reindex(dates, fill_value=0).astype("int64")
    )
    if daily.to_numpy().sum() != transactions.Quantity.sum():
        raise ValueError("Daily target totals differ from cleaned transaction totals")
    calendar = pd.DataFrame(index=dates)
    calendar["split"] = np.select(
        [dates <= config.TRAIN_END, dates <= config.VALIDATION_END],
        ["train", "validation"], default="test",
    )
    calendar["store_rows"] = clean.records.groupby("date").size().reindex(dates, fill_value=0)
    audit = pd.concat([
        clean.audit,
        pd.DataFrame({"rows": {
            "non_merchandise_sales": service_code.sum(),
            "merchandise_sales_outside_calendar": (~in_calendar).sum(),
            "merchandise_sales_in_panel": len(transactions),
        }}),
    ])
    if audit.loc["sale", "rows"] != audit.loc["non_merchandise_sales":, "rows"].sum():
        raise ValueError("Sales exclusions do not reconcile")
    return daily, calendar, transactions, clean.credits, audit, removed


def evaluation_origins(calendar):
    rows = []
    for split in ("validation", "test"):
        dates = calendar.index[calendar.split.eq(split)]
        for offset in range(0, len(dates) - config.HORIZON_DAYS + 1, config.ORIGIN_STEP_DAYS):
            first = dates[offset]
            last = dates[offset + config.HORIZON_DAYS - 1]
            rows.append((split, first - pd.Timedelta(days=1), first, last))
    return pd.DataFrame(rows, columns=["split", "history_through", "target_start", "target_end"])


def profile_items(train, calendar, transactions):
    positive = train.gt(0)
    seen = positive.any()
    first = positive.idxmax().where(seen)
    last = positive.iloc[::-1].idxmax().where(seen)
    history = train.index.to_numpy()[:, None] >= first.to_numpy()[None, :]
    store_days = calendar.loc[train.index, "store_rows"].gt(0)
    history_days = pd.Series(history.sum(axis=0), index=train.columns)
    active_share = positive.sum().div(history_days.where(history_days.gt(0)))
    observed_days = pd.Series(history[store_days.to_numpy(), :].sum(axis=0), index=train.columns)
    units = train.sum()
    sale_sizes = train.where(positive)
    last_context = positive.tail(config.CONTEXT_DAYS).sum()
    descriptions = (
        transactions.loc[transactions.date.le(train.index[-1])]
        .dropna(subset=["Description"]).groupby(["StockCode", "Description"]).size()
        .sort_values(ascending=False, kind="stable").reset_index()
        .drop_duplicates("StockCode").set_index("StockCode").Description
    )
    items = pd.DataFrame({
        "description_train": descriptions.reindex(train.columns),
        "first_sale_train": first,
        "last_sale_train": last,
        "history_days_train": history_days,
        "sale_days_train": positive.sum(),
        "active_share_train": active_share,
        "zero_share_train": 1 - active_share,
        "zero_share_on_store_days_train": 1 - positive.sum().div(observed_days.where(observed_days.gt(0))),
        "units_train": units,
        "mean_units_on_sale_day_train": sale_sizes.mean(),
        "peak_day_share_train": train.max().div(units.where(units.gt(0))),
        "days_since_last_sale_at_train_end": (train.index[-1] - last).dt.days.astype("Int64"),
        "sale_days_in_last_context_train": last_context,
    })
    eligible = history_days.ge(config.MIN_TRAIN_HISTORY)
    items["eligible"] = eligible
    items["status"] = np.select(
        [eligible, seen], ["eligible", "short_train_history"], default="no_train_sales",
    )
    items["group"] = pd.Series(np.select(
        [active_share.ge(config.MIN_REGULAR_SHARE), active_share.ge(config.MIN_INTERMITTENT_SHARE)],
        config.GROUPS[:2], default=config.GROUPS[2],
    ), index=train.columns).where(eligible)
    return items


def summarize_groups(items, validation):
    selected = items.loc[items.eligible]
    groups = selected.groupby("group").agg(
        items=("history_days_train", "size"),
        history_days_median=("history_days_train", "median"),
        sale_days_median=("sale_days_train", "median"),
        zero_share_median=("zero_share_train", "median"),
        zero_share_on_store_days_median=("zero_share_on_store_days_train", "median"),
        units_train=("units_train", "sum"),
        mean_positive_day_units_median=("mean_units_on_sale_day_train", "median"),
        peak_day_share_median=("peak_day_share_train", "median"),
        no_sales_last_context=("sale_days_in_last_context_train", lambda days: days.eq(0).sum()),
    ).reindex(config.GROUPS)
    groups["train_volume_share"] = groups.units_train / groups.units_train.sum()
    groups["train_zero_share_pooled"] = 1 - (
        selected.groupby("group").sale_days_train.sum() / selected.groupby("group").history_days_train.sum()
    )
    groups["validation_zero_share_pooled"] = validation[selected.index].eq(0).mean().groupby(selected.group).mean()
    return groups


def summarize_demand(train, calendar, items):
    cohort = train.loc[:, items.eligible]
    totals = cohort.sum(axis=1)
    weekday = pd.DataFrame({
        "weekday": train.index.dayofweek,
        "store_reported": calendar.loc[train.index, "store_rows"].gt(0),
        "units": totals,
        "items_with_sales": cohort.gt(0).sum(axis=1),
    }).groupby("weekday").agg(
        days=("units", "size"), store_days=("store_reported", "sum"),
        median_units=("units", "median"), mean_units=("units", "mean"),
        mean_items_with_sales=("items_with_sales", "mean"),
    )
    weekday.index = pd.Index(WEEKDAYS, name="weekday")
    sale_days = cohort.where(cohort.gt(0)).stack()
    positive_sizes = sale_days.groupby(sale_days.index.get_level_values("StockCode").map(items.group))
    distribution = positive_sizes.quantile([0.1, 0.5, 0.9, 0.99]).unstack().reindex(config.GROUPS)
    distribution.columns = ["p10", "p50", "p90", "p99"]
    distribution["max"] = positive_sizes.max()
    distribution.index.name = "group"
    return weekday, distribution


def inspect_peaks(train, sales, credits, items):
    cohort = train.loc[:, items.eligible]
    peaks = cohort.stack().nlargest(10).rename("units").reset_index()
    daily_totals = cohort.sum(axis=1)
    rows = []
    for day, code, units in peaks.itertuples(index=False, name=None):
        lines = sales.loc[sales.date.eq(day) & sales.StockCode.eq(code)]
        invoices = lines.groupby("InvoiceNo").Quantity.sum().sort_values(ascending=False)
        largest_line = lines.loc[lines.Quantity.idxmax()]
        matching_credit = credits.loc[
            credits.date.eq(day) & credits.StockCode.eq(code)
            & credits.Quantity.eq(-largest_line.Quantity) & credits.UnitPrice.eq(largest_line.UnitPrice)
            & credits.CustomerID.eq(largest_line.CustomerID)
            & credits.InvoiceDate.ge(largest_line.InvoiceDate)
        ]
        rows.append({
            "date": day, "StockCode": code, "description": items.at[code, "description_train"],
            "units": units, "share_of_cohort_day": units / daily_totals.at[day],
            "invoices": len(invoices), "largest_invoice": invoices.index[0],
            "largest_invoice_units": invoices.iloc[0],
            "matching_same_day_credit_for_largest_line": ", ".join(matching_credit.InvoiceNo.unique()),
        })
    return pd.DataFrame(rows)


def save_results(daily, calendar, reports):
    data_dir = HERE / "data"
    data_dir.mkdir(exist_ok=True)
    daily.to_csv(data_dir / "daily_sales.csv.gz", compression={"method": "gzip", "mtime": 0})
    calendar.to_csv(data_dir / "calendar.csv")
    results_dir = HERE / "results"
    results_dir.mkdir(exist_ok=True)
    for name, table in reports.items():
        table.to_csv(results_dir / f"{name}.csv", index=not isinstance(table.index, pd.RangeIndex))
