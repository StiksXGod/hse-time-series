"""Verify rolling forecasts and aggregate point and interval scores."""

import numpy as np
import pandas as pd

from homework_4 import config
from homework_4.forecast import BASELINE, NEURAL, QUANTILE_COLUMNS, WEEKDAY, pinball


def verify_predictions(predictions, origins, items):
    keys = ["split", "origin", "date", "StockCode"]
    expected_size = len(origins) * config.HORIZON_DAYS * len(items)
    models = set(predictions.model)
    if not {BASELINE, NEURAL}.issubset(models) or models - {BASELINE, NEURAL, WEEKDAY}:
        raise ValueError("Unexpected models")
    baseline = predictions.loc[predictions.model.eq(BASELINE)].set_index(keys).sort_index()
    for model, rows in predictions.groupby("model", sort=False):
        forecasts = rows.set_index(keys).sort_index()
        if len(forecasts) != expected_size or forecasts.index.has_duplicates:
            raise ValueError(f"{model}: invalid number of rolling forecasts")
        if not baseline.actual.equals(forecasts.actual):
            raise ValueError(f"{model}: forecast keys or targets differ from the baseline")
    if set(baseline.index.get_level_values("StockCode")) != set(items.index):
        raise ValueError("Forecasts do not match the fixed cohort")
    quantiles = predictions[QUANTILE_COLUMNS].to_numpy()
    if not np.isfinite(quantiles).all() or (quantiles < 0).any() or (np.diff(quantiles, axis=1) < 0).any():
        raise ValueError("Forecast quantiles must be finite, nonnegative and ordered")
    if not predictions.date.eq(predictions.origin + pd.to_timedelta(predictions.horizon, unit="D")).all():
        raise ValueError("Date does not match forecast horizon")
    # The frames share a validated key, so one model suffices for window checks.
    for row in origins.itertuples(index=False):
        forecast = baseline.loc[(row.split, row.history_through)]
        date_counts = forecast.groupby(level="date").size()
        expected_dates = pd.date_range(row.target_start, row.target_end, name="date")
        if not date_counts.index.equals(expected_dates) or not date_counts.eq(len(items)).all():
            raise ValueError("A rolling forecast is missing dates or products")


def score_rows(predictions):
    scores = predictions[["split", "model", "origin", "horizon", "StockCode", "group"]].copy()
    actual = predictions.actual.to_numpy()
    quantiles = predictions[QUANTILE_COLUMNS].to_numpy()
    errors = actual[:, None] - quantiles
    losses = pinball(errors, np.array(config.QUANTILES))
    scores["MAE_P50"] = np.abs(errors[:, 1])
    scores[["pinball_P10", "pinball_P50", "pinball_P90"]] = losses
    scores["pinball_mean"] = losses.mean(axis=1)
    scores["coverage"] = predictions.actual.between(predictions.P10, predictions.P90)
    scores["width"] = predictions.P90 - predictions.P10
    scores["above_P90"] = predictions.actual.gt(predictions.P90)
    scores["below_P10"] = predictions.actual.lt(predictions.P10)
    return scores


def summarize(scores, dimensions):
    return scores.groupby(dimensions, sort=False).agg(
        n=("MAE_P50", "size"),
        MAE_P50=("MAE_P50", "mean"),
        pinball_P10=("pinball_P10", "mean"),
        pinball_P50=("pinball_P50", "mean"),
        pinball_P90=("pinball_P90", "mean"),
        pinball_mean=("pinball_mean", "mean"),
        coverage=("coverage", "mean"),
        width=("width", "mean"),
        above_P90=("above_P90", "mean"),
        below_P10=("below_P10", "mean"),
    ).reset_index()


def comparison(scores):
    details = pd.concat([scores.assign(group="Все"), scores], ignore_index=True)
    result = summarize(details, ["split", "group", "model"])
    result["group"] = pd.Categorical(result.group, ["Все", *config.GROUPS], ordered=True)
    result["model"] = pd.Categorical(result.model, [BASELINE, NEURAL, WEEKDAY], ordered=True)
    return result.sort_values(["split", "group", "model"]).reset_index(drop=True)


def conditional_scores(train, test, scores):
    positive = train.where(train.gt(0))
    thresholds = positive.quantile(0.9, interpolation="higher").where(
        positive.count().ge(config.MIN_SALES_FOR_PEAK),
    )
    threshold_at_row = test.StockCode.map(thresholds)
    cases = {
        "Ноль": test.actual.eq(0),
        "Продажи": test.actual.gt(0),
        "Всплеск": test.actual.gt(threshold_at_row),
    }
    return pd.concat([
        comparison(scores.loc[mask]).assign(case=case)
        for case, mask in cases.items()
    ], ignore_index=True)
