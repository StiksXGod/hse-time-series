"""Use the HW4 panel and baseline unchanged. Verify forecasts before scoring."""

import numpy as np
import pandas as pd

from homework_4 import analysis, config as hw4
from homework_4.forecast import BASELINE, History, SeasonalNaive
from homework_5 import config as cfg
from homework_5.model import H, WEEK, predict

KEY = ["StockCode", "origin", "target_start", "date", "horizon"]
ATOL = 1e-10  # units, for float64 accumulation (not the float32 basis projections)
METRICS = ["mae_p50", "mae_nbeats", "mae_change_pct", "mase_p50", "mase_nbeats", "mase_change_pct"]


def load_panel():
    data, results = analysis.HERE / "data", analysis.HERE / "results"
    daily = pd.read_csv(data / "daily_sales.csv.gz", index_col="date", parse_dates=["date"])
    calendar = pd.read_csv(data / "calendar.csv", index_col="date", parse_dates=["date"])
    items = pd.read_csv(results / "items.csv", index_col="StockCode", parse_dates=["first_sale_train"])
    expected = pd.date_range(hw4.PANEL_START, hw4.PANEL_END, name="date")
    pd.testing.assert_index_equal(daily.index, expected)
    pd.testing.assert_index_equal(calendar.index, expected)
    pd.testing.assert_index_equal(daily.columns, items.index, check_names=False)
    if daily.shape != (372, 3796) or not daily.ge(0).all().all():
        raise ValueError("Unexpected HW4 panel")
    train = daily.loc[:hw4.TRAIN_END]
    first = train.gt(0).idxmax().where(train.gt(0).any())
    eligible = (train.index[-1] - first).dt.days + 1 >= hw4.MIN_TRAIN_HISTORY
    pd.testing.assert_series_equal(eligible, items.eligible, check_names=False)
    pd.testing.assert_series_equal(first, items.first_sale_train, check_names=False)
    origins = analysis.evaluation_origins(calendar)
    saved = pd.read_csv(results / "origins.csv", parse_dates=["history_through", "target_start", "target_end"])
    pd.testing.assert_frame_equal(origins, saved)
    if eligible.sum() != 3405 or origins.split.value_counts().to_dict() != {"validation": 5, "test": 7}:
        raise ValueError("Cohort or rolling evaluation differs from HW4")
    return daily.loc[:, eligible], items.loc[eligible], origins


def check_baseline(test):
    """Compare to the independently archived forecasts, without an inner join."""
    ref = pd.read_csv(
        analysis.HERE / "results" / "predictions.csv.gz",
        usecols=["model", "split", "StockCode", "origin", "date", "horizon", "actual", "P50", "group"],
        dtype={"StockCode": str}, parse_dates=["origin", "date"],
    )
    ref = ref.loc[ref.split.eq("test") & ref.model.eq(BASELINE)].copy()
    ref["target_start"] = ref.origin + pd.Timedelta(days=1)
    if len(test) != 3405 * 7 * H or not test.date.eq(test.origin + pd.to_timedelta(test.horizon, unit="D")).all():
        raise ValueError("Unexpected number or dates of forecasts")
    cols = ["actual", "P50", "group"]
    pd.testing.assert_frame_equal(
        test.set_index(KEY, verify_integrity=True)[cols].sort_index(),
        ref.set_index(KEY, verify_integrity=True)[cols].sort_index(),
        check_exact=True,
    )


def rolling_test(net, series, items, origins):
    seasonal = SeasonalNaive(series.loc[:hw4.TRAIN_END], items.first_sale_train)
    frames = []
    for row in origins.loc[origins.split.eq("test")].itertuples():
        history = series.loc[:row.history_through]
        dates = pd.date_range(row.target_start, row.target_end)
        examples = History(history).forecast_examples()
        outputs = predict(net, examples)
        baseline = seasonal.predict(history, dates)[:, :, hw4.QUANTILES.index(0.5)]
        frames.append(pd.DataFrame({
            "StockCode": np.repeat(series.columns, H), "origin": row.history_through,
            "target_start": row.target_start, "date": np.tile(dates, len(items)),
            "horizon": np.tile(np.arange(1, H + 1), len(items)),
            "group": np.repeat(items.group.to_numpy(), H),
            "actual": series.loc[dates].to_numpy().T.ravel(), "P50": baseline.ravel(),
            "scale": np.repeat(examples.scale.astype(float), H),
            **{name: values.ravel() for name, values in outputs.items()},
        }))
    test = pd.concat(frames, ignore_index=True)
    check_baseline(test)
    return test


def reconstruction(test):
    raw = test.trend + test.seasonality
    final = raw + test.clipping + test.rounding
    if not np.isfinite(test.select_dtypes("number")).all().all() or test.nbeats.lt(0).any():
        raise ValueError("Invalid forecast or components")
    np.testing.assert_allclose(test.clipping, (-test.raw).clip(lower=0), rtol=0, atol=ATOL)
    np.testing.assert_allclose(test.rounding, np.rint(test.raw.clip(lower=0)) - test.raw.clip(lower=0),
                               rtol=0, atol=ATOL)
    np.testing.assert_array_equal(np.rint(raw.clip(lower=0)), test.nbeats)
    errors = pd.DataFrame({"raw": (raw - test.raw).abs(), "final": (final - test.nbeats).abs()})
    np.testing.assert_allclose(errors.to_numpy(), 0, atol=ATOL, rtol=0)
    report = errors.quantile([0.5, 0.9, 0.95, 0.99, 0.999]).T.rename_axis("forecast")
    report.columns = ["p50", "p90", "p95", "p99", "p99.9"]
    report.insert(0, "mean", errors.mean())
    report.insert(0, "n", len(test))
    return report.assign(max=errors.max(), within_tol=errors.le(ATOL).mean()), errors


def mase_scale(train):
    # Both ends of every difference must be on or after the first sale.
    first = train.gt(0).idxmax().where(train.gt(0).any())
    valid = train.index.to_numpy()[:, None] >= first.to_numpy()[None, :]
    return train.where(valid).diff(WEEK).abs().mean().rename("d7")


def summarize(scores, by):
    grouped = scores.groupby(by, sort=False, observed=True)
    table = grouped[["mae_p50", "mae_nbeats", "mase_p50", "mase_nbeats"]].mean()
    for metric in ("mae", "mase"):
        base = table[f"{metric}_p50"]
        table[f"{metric}_change_pct"] = 100 * (table[f"{metric}_nbeats"] / base.where(base.gt(0)) - 1)
    return table[METRICS].assign(n=grouped.size(), n_mase=grouped.mase_nbeats.count())


def evaluate(test, train, windows):
    d7 = mase_scale(train)
    scores = test[["StockCode", "origin", "horizon", "group", "date"]].copy()
    scores["profile"] = windows.profile.reindex(pd.MultiIndex.from_frame(scores[["origin", "StockCode"]])).values
    if scores.profile.isna().any():
        raise ValueError("Missing historical profile")
    denom = scores.StockCode.map(d7.where(d7.gt(0)))
    for name in ("P50", "nbeats"):
        error = (test.actual - test[name]).abs()
        scores[f"mae_{name.lower()}"] = error
        scores[f"mase_{name.lower()}"] = error / denom
    positive = train.where(train.gt(0))
    threshold = positive.quantile(0.9, interpolation="higher").where(positive.count() >= hw4.MIN_SALES_FOR_PEAK)
    scores["case"] = np.select(
        [test.actual.eq(0), test.actual.gt(test.StockCode.map(threshold))],
        ["Ноль", "Всплеск"], default="Прочие продажи",
    )
    tables = {name: summarize(scores, by) for name, by in [
        ("items", "StockCode"), ("horizon", "horizon"), ("origins", "origin"),
        ("groups", "group"), ("profiles", "profile"), ("conditional", "case"),
    ]}
    items = tables["items"]
    items["d7"] = d7
    if not items.n.eq(7 * H).all() or not tables["horizon"].n.eq(7 * len(items)).all():
        raise ValueError("Unbalanced test panel")
    totals = []
    for label, rows in [("По точкам", scores), ("По товарам", items)]:
        summary = summarize(rows, pd.Index([label] * len(rows), name="aggregation"))
        diff = rows.mae_nbeats - rows.mae_p50
        totals.append(summary.assign(wins=diff.lt(0).sum(), ties=diff.eq(0).sum(),
                                     losses=diff.gt(0).sum(), win_share=diff.lt(0).mean()))
    tables["metrics"] = pd.concat(totals)
    cols = ["mae_p50", "mae_nbeats", "mase_p50", "mase_nbeats"]
    tables["quantiles"] = items[cols].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]).rename_axis("quantile")
    # Overlapping origins offer a paired horizon comparison for identical dates.
    shared = scores.duplicated(["StockCode", "date"], keep=False)
    week = ((scores.horizon - 1) // WEEK + 1).rename("week")
    tables["paired_weeks"] = summarize(scores.loc[shared], week).sort_index()
    cases = tables["conditional"]
    cases["mae_gain"] = (cases.mae_p50 - cases.mae_nbeats) * cases.n / len(test)
    return tables


def save_results(test, tables):
    cfg.RESULTS.mkdir(exist_ok=True)
    gzip = {"method": "gzip", "mtime": 0, "compresslevel": 5}
    test.to_csv(cfg.RESULTS / "predictions.csv.gz", index=False, compression=gzip)
    for name, table in tables.items():
        if name in ("windows", "sensitivity"):
            table.to_csv(cfg.RESULTS / f"{name}.csv.gz", compression=gzip)
        else:
            table.to_csv(cfg.RESULTS / f"{name}.csv")
