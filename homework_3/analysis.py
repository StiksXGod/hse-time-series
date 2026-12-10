import pandas as pd

from homework_3.hierarchy import OTHER, TOTAL


def period_profile(weekly, periods):
    rows = {}
    for period, weeks in periods.items():
        sales = weekly.loc[weeks]
        volume = sales.sum()
        rows[period] = pd.DataFrame({
            "units": volume,
            "weekly_mean": sales.mean(),
            "share_pct": 100 * volume / volume[TOTAL] if volume[TOTAL] else float("nan"),
            "active_weeks": sales.gt(0).sum(),
            "weeks": len(sales),
        })
    return pd.concat(rows, names=["period", "node"])


def series_profile(weekly):
    positive = weekly.where(weekly.gt(0))
    volume = weekly.sum()
    longest_zero_run = {
        node: sales.eq(0).groupby(sales.gt(0).cumsum()).sum().max()
        for node, sales in weekly.items()
    }
    return pd.DataFrame({
        "units": volume,
        "zero_weeks": weekly.eq(0).sum(),
        "zero_pct": 100 * weekly.eq(0).mean(),
        "longest_zero_run": pd.Series(longest_zero_run),
        "active_q25": positive.quantile(0.25),
        "active_median": positive.median(),
        "active_q75": positive.quantile(0.75),
        "peak_share_pct": 100 * weekly.max() / volume.where(volume.gt(0)),
        "lag_1": weekly.apply(lambda series: series.autocorr(lag=1)),
        "lag_4": weekly.apply(lambda series: series.autocorr(lag=4)),
    }).rename_axis("node")


def peak_invoices(transactions, hierarchy, focus_nodes):
    weekly, summing = hierarchy.series, hierarchy.summing
    leaves = summing.columns
    market = transactions.Country.where(transactions.Country.isin(leaves), OTHER)
    rows = {}
    for node in focus_nodes:
        week = weekly[node].idxmax()
        descendants = leaves[summing.loc[node].eq(1)]
        peak = transactions.loc[transactions.week.eq(week) & market.isin(descendants)]
        invoices = peak.groupby(["Country", "InvoiceNo"], dropna=False).Quantity.sum()
        invoices = invoices.sort_values(ascending=False, kind="stable")
        units = weekly.at[week, node]
        if invoices.sum() != units:
            raise ValueError(f"Продажи по счетам не сходятся для {node}, {week:%d.%m.%Y}")
        if not invoices.empty:
            country, invoice = invoices.index[0]
            rows[node] = {
                "week": week,
                "units": units,
                "invoice_count": len(invoices),
                "largest_country": country,
                "largest_invoice": invoice,
                "largest_invoice_units": invoices.iloc[0],
                "largest_invoice_pct": 100 * invoices.iloc[0] / units,
            }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("node")


def errors_by_activity(predictions, leaves, step):
    path = predictions.loc[predictions.step.eq(step) & predictions.node.isin(leaves)].copy()
    for method in ["base", "wls"]:
        path[f"{method}_error"] = path[method] - path.actual
        path[f"{method}_abs_error"] = path[f"{method}_error"].abs()
    return path.groupby(["node", path.actual.gt(0).rename("has_sales")], sort=False).agg(
        weeks=("week", "size"),
        actual_units=("actual", "sum"),
        base_bias=("base_error", "mean"),
        base_mae=("base_abs_error", "mean"),
        wls_bias=("wls_error", "mean"),
        wls_mae=("wls_abs_error", "mean"),
    ).sort_index()
