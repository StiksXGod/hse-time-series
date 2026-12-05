"""Обучение моделей, согласование и оценка на четырёхнедельных прогнозах."""

import numpy as np
import pandas as pd
from scipy.optimize import nnls

from homework_2.forecasting import arima, autoregression, naive, smoothing
from homework_3.hierarchy import hierarchy_gaps


MODELS = {
    "Наивная": (naive, {}),
    "Сглаживание": (smoothing, {}),
    "AutoReg(1)": (autoregression, {}),
    "ARIMA(1,0,0)": (arima, {"order": (1, 0, 0)}),
}
METHODS = {"base": "Исходный", "bottom_up": "Bottom-up", "wls": "Взвешенный МНК"}


def forecast_window(series, start, horizon, models):
    """Спрогнозировать каждый узел на одном горизонте из истории до даты старта."""
    train = series.iloc[:start]
    future = series.index[start:start + horizon]
    forecasts = {}
    for node, model in models.items():
        predict, params = MODELS[model]
        values = np.asarray(predict(train[node].astype(float), future, **params))
        if values.shape != (len(future),) or not np.isfinite(values).all():
            raise ValueError(f"Некорректный прогноз для {node}, {model}, {future[0]:%d.%m.%Y}")
        forecasts[node] = values.clip(min=0)
    return pd.DataFrame(forecasts, index=future)


def select_models(series, first_start, horizon):
    """Выбрать модель по MAE и оценить RMSE её ошибок на отложенных прогнозах."""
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
    )
    selected = mae.idxmin(axis=1)
    scale = pd.Series(
        {node: np.sqrt(np.mean(errors[model][:, column] ** 2))
         for column, (node, model) in enumerate(selected.items())},
        name="scale",
    ).clip(lower=1)
    validation = mae.rename_axis(columns="model").stack().rename("MAE").to_frame()
    validation["selected"] = (
        validation.index.get_level_values("node").map(selected)
        == validation.index.get_level_values("model")
    )
    validation["weight_scale"] = validation.index.get_level_values("node").map(scale)
    return selected, scale, validation


def reconcile(base, summing, scale):
    """Вернуть bottom-up и неотрицательный взвешенный МНК для тех же дат."""
    base = base.loc[:, summing.index]
    bottom_up = base.loc[:, summing.columns] @ summing.T
    sigma = scale.reindex(summing.index).to_numpy()
    design = summing.to_numpy() / sigma[:, None]
    targets = base.to_numpy() / sigma
    leaves = np.vstack([nnls(design, row)[0] for row in targets])
    wls = pd.DataFrame(leaves @ summing.to_numpy().T, index=base.index, columns=base.columns)
    return {"base": base, "bottom_up": bottom_up, "wls": wls}


def backtest(hierarchy, models, scale, first_start, horizon):
    """Вернуть прогнозы и разрывы согласованности по каждому старту и шагу."""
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


def score(predictions, nodes):
    """Рассчитать MAE и WAPE по узлам и уровням в одних тестовых точках."""
    actual = predictions.actual
    scores = []
    for method in METHODS:
        values = predictions[["node", "actual"]].assign(
            level=predictions.node.map(nodes.level),
            error=(predictions[method] - actual).abs(),
        )
        for key in ["level", "node"]:
            metrics = values.groupby(key, sort=False).agg(
                points=("error", "size"), MAE=("error", "mean"),
                abs_error=("error", "sum"), volume=("actual", "sum"),
            )
            metrics["WAPE_pct"] = 100 * metrics.abs_error / metrics.volume.where(metrics.volume.gt(0))
            scores.append(metrics.drop(columns=["abs_error", "volume"]).assign(
                method=method, scope=key,
            ).rename_axis("group").reset_index())
    return pd.concat(scores, ignore_index=True)
