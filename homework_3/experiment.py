import numpy as np
import pandas as pd
from scipy.optimize import nnls

from homework_2.forecasting import arima, autoregression, naive, smoothing
from homework_3.hierarchy import hierarchy_gaps


def historical_mean(train, future):
    return np.full(len(future), train.mean())


def croston_sba(train, future, alpha=0.1):
    sales = train.to_numpy()
    nonzero = np.flatnonzero(sales > 0)
    if len(nonzero) < 2:
        return historical_mean(train, future)

    intervals = np.diff(nonzero)
    size = sales[nonzero[0]]
    interval = float(intervals[0])
    for quantity, gap in zip(sales[nonzero[1:]], intervals):
        size += alpha * (quantity - size)
        interval += alpha * (gap - interval)
    return np.full(len(future), (1 - alpha / 2) * size / interval)


MODELS = {
    "Наивная": (naive, {}),
    "Сглаживание": (smoothing, {}),
    "AutoReg(1)": (autoregression, {}),
    "ARIMA(1,0,0)": (arima, {"order": (1, 0, 0)}),
    "Среднее": (historical_mean, {}),
    "Croston SBA": (croston_sba, {}),
}
METHODS = {"base": "Исходный", "bottom_up": "Bottom-up", "wls": "Взвешенный МНК"}


def forecast_window(series, start, horizon, models):
    train = series.iloc[:start]
    future = series.index[start:start + horizon]
    forecasts = {}
    for node, model in models.items():
        history = train[node].astype(float)
        predict, params = MODELS[model]
        if history.nunique() == 1:
            values = np.full(len(future), history.iloc[0])
        else:
            values = np.asarray(predict(history, future, **params))
        if values.shape != (len(future),) or not np.isfinite(values).all():
            raise ValueError(f"Некорректный прогноз для {node}, {model}, {future[0]:%d.%m.%Y}")
        forecasts[node] = values.clip(min=0)
    return pd.DataFrame(forecasts, index=future)


def select_models(series, first_start, horizon):
    starts = range(first_start, len(series) - horizon + 1)
    actual = np.vstack([series.iloc[start:start + horizon].to_numpy() for start in starts])
    errors = {}
    for model in MODELS:
        models = dict.fromkeys(series.columns, model)
        predictions = [forecast_window(series, start, horizon, models) for start in starts]
        errors[model] = np.vstack(predictions) - actual
    mae = pd.DataFrame(
        {model: np.abs(error).mean(axis=0) for model, error in errors.items()},
        index=series.columns.rename("node"),
    ).rename_axis(columns="model")
    rmse = pd.DataFrame(
        {model: np.sqrt((error ** 2).mean(axis=0)) for model, error in errors.items()},
        index=mae.index, columns=mae.columns,
    )
    selected = mae.idxmin(axis=1)
    validation = pd.concat(
        {"MAE": mae.stack(future_stack=True), "RMSE": rmse.stack(future_stack=True)}, axis=1,
    )
    node_labels = validation.index.get_level_values("node")
    validation["selected"] = node_labels.map(selected) == validation.index.get_level_values("model")
    scale = validation.loc[validation.selected, "RMSE"].droplevel("model").clip(lower=1)
    scale = scale.rename("scale")
    validation["weight_scale"] = validation["RMSE"].clip(lower=1).where(validation.selected)
    return selected, scale, validation


def reconcile(base, summing, scale):
    base = base.loc[:, summing.index]
    bottom_up = base.loc[:, summing.columns] @ summing.T
    sigma = scale.reindex(summing.index).to_numpy()
    design = summing.to_numpy() / sigma[:, None]
    targets = base.to_numpy() / sigma
    leaves = np.vstack([nnls(design, row)[0] for row in targets])
    wls = pd.DataFrame(leaves @ summing.to_numpy().T, index=base.index, columns=base.columns)
    return {"base": base, "bottom_up": bottom_up, "wls": wls}


def backtest(hierarchy, models, scale, first_start, horizon):
    series = hierarchy.series
    paths = {}
    gaps = {}
    for start in range(first_start, len(series) - horizon + 1):
        base = forecast_window(series, start, horizon, models)
        forecasts = reconcile(base, hierarchy.summing, scale)
        origin = base.index[0]
        actual = series.loc[base.index]
        values = {"actual": actual, **forecasts}
        paths[origin] = pd.concat(
            {name: frame.rename_axis(columns="node").stack(future_stack=True)
             for name, frame in values.items()},
            axis=1,
        )
        gaps[origin] = pd.concat(
            {name: hierarchy_gaps(frame, hierarchy.nodes).stack(future_stack=True)
             for name, frame in values.items()},
            axis=1,
        )
    predictions = pd.concat(paths, names=["origin"]).reset_index()
    predictions["step"] = (predictions.week - predictions.origin).dt.days // 7 + 1
    predictions["model"] = predictions.node.map(models)
    coherence = pd.concat(gaps, names=["origin"]).reset_index()
    return predictions, coherence


def score(predictions, nodes, *, by_step=False):
    values = predictions.assign(level=predictions.node.map(nodes.level))
    scores = []
    for method in METHODS:
        values["error"] = (values[method] - values.actual).abs()
        for key in ["level", "node"]:
            groupers = ["step", key] if by_step else [key]
            metrics = values.groupby(groupers, sort=False).agg(
                points=("error", "size"), MAE=("error", "mean"),
                abs_error=("error", "sum"), volume=("actual", "sum"),
            )
            metrics["WAPE_pct"] = 100 * metrics.abs_error / metrics.volume.where(metrics.volume.gt(0))
            scores.append(metrics.drop(columns=["abs_error", "volume"]).assign(
                method=method, scope=key,
            ).rename_axis(index={key: "group"}).reset_index())
    return pd.concat(scores, ignore_index=True)
