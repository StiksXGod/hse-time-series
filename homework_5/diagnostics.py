"""Historical profiles and checks on the meaning of the two stacks."""

import numpy as np
import pandas as pd

from homework_4.forecast import History
from homework_5 import config as cfg
from homework_5.model import H, L, WEEK, predict

PROFILES = ("Стабильный", "Недельный", "Прерывистый", "Всплеск", "Смена уровня", "Волатильный")
FEATURES = ["mean", "zeros", "acf7", "cv", "peak_share", "shift"]


def unit_rows(x):
    centered = x - x.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norm, out=np.full_like(centered, np.nan), where=norm > 0)


def corr(a, b):
    return (unit_rows(a) * unit_rows(b)).sum(axis=1)


def describe_history(history):
    x = history.tail(L).to_numpy(dtype=float).T
    before, after = x.reshape(len(x), 2, -1).mean(axis=2).T
    f = pd.DataFrame(index=history.columns.rename("StockCode"))
    f["mean"] = x.mean(axis=1)
    f["zeros"] = (x == 0).mean(axis=1)
    f["acf7"] = corr(x[:, WEEK:], x[:, :-WEEK])
    level = f["mean"].where(f["mean"].gt(0))
    f["cv"] = x.std(axis=1) / level
    f["peak_share"] = x.max(axis=1) / (L * level)
    f["change"] = after - before
    f["shift"] = f.change / (2 * level)
    # First match wins. Separate a single extreme day from recurring volatility.
    z, p, d = f.zeros, f.peak_share, f["shift"].abs()
    f["profile"] = np.select([
        z == 1, z >= 0.80, (z <= 0.65) & (p >= 0.35),
        (z <= 0.50) & (f.acf7 >= 0.30) & (p < 0.25),
        (z <= 0.65) & (d >= 0.35) & (p < 0.25),
        (z <= 0.40) & (f.cv <= 1.20) & (d <= 0.15),
        (z <= 0.50) & (f.cv >= 1.80) & (p < 0.25),
    ], ["Нет продаж", "Прерывистый", "Всплеск", "Недельный", "Смена уровня",
        "Стабильный", "Волатильный"], default="Остальные")
    return f


def representatives(history):
    """Nearest to the within-profile centre in rank space, no future or errors."""
    f = describe_history(history)
    codes = []
    for label in PROFILES:
        group = f.loc[f.profile.eq(label), FEATURES].dropna().sort_index()
        if not group.empty:
            ranks = (group.rank() - 0.5) / len(group)
            codes.append((ranks - 0.5).pow(2).sum(axis=1).idxmin())
    return f.loc[codes]


def component_windows(series, test):
    rows = {}
    for origin, block in test.groupby("origin"):
        history = series.loc[:origin].tail(L)
        f = describe_history(history)
        values = block.pivot(index="StockCode", columns="horizon", values=["trend", "seasonality"]).loc[f.index]
        t, s = (values[key].to_numpy() for key in ("trend", "seasonality"))
        # Structural tests are separate from evidence of alignment with history.
        np.testing.assert_array_equal(s[:, WEEK:], s[:, :WEEK])
        tol = 16 * np.finfo(np.float32).eps * np.maximum(1, np.abs(t).max(1) + np.abs(s).max(1))
        if (np.abs(s.mean(1)) > tol).any() or (np.abs(np.diff(t, n=2)).max(1) > tol).any():
            raise AssertionError("Unexpected seasonal mean or nonlinear trend")
        weekday = history.to_numpy().T.reshape(len(f), -1, WEEK).mean(axis=1)
        keep = history.index[-WEEK:].dayofweek != 5
        f["trend_level"] = t.mean(1)
        f["trend_drift"] = t[:, -1] - t[:, 0]
        f["season_ma"] = np.abs(s).mean(1)
        f["season_share"] = f.season_ma / (np.abs(t).mean(1) + f.season_ma).replace(0, np.nan)
        f["corr_week"] = corr(s[:, :WEEK], weekday)
        f["corr_no_sat"] = corr(s[:, :WEEK][:, keep], weekday[:, keep])
        f["sat_min"] = s[:, :WEEK].argmin(1) == np.flatnonzero(~keep).item()
        rows[origin] = f
    return pd.concat(rows, names=["origin", "StockCode"])


def weekly_control(series, test):
    """Compare with *all other* active products at the same origin in O(n)."""
    rows = []
    for origin, block in test.groupby("origin"):
        history = series.loc[:origin].tail(L)
        active = history.columns[history.gt(0).mean() >= 0.5]
        y = history[active].to_numpy().T.reshape(len(active), -1, WEEK).mean(axis=1)
        s = block.pivot(index="StockCode", columns="horizon", values="seasonality").loc[active].to_numpy()[:, :WEEK]
        for days, keep in [("Все дни", np.ones(WEEK, bool)), ("Без субботы", history.index[-WEEK:].dayofweek != 5)]:
            a, b = unit_rows(s[:, keep]), unit_rows(y[:, keep])
            good = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
            a, b = a[good], b[good]
            own = (a * b).sum(axis=1)
            other = (a * (b.sum(axis=0) - b)).sum(axis=1) / (len(b) - 1)
            rows.append(pd.DataFrame({"days": days, "own": own, "other": other, "gap": own - other}))
    return pd.concat(rows).groupby("days", sort=False).agg(
        windows=("own", "size"), own=("own", "mean"), other=("other", "mean"), gap=("gap", "mean"),
    )


def ablation(test):
    """Zero the seasonal output or linear coefficient, with weights frozen."""
    # The forecast time grid is centred, so its linear term has zero mean.
    intercept = test.groupby(["origin", "StockCode"]).trend.transform("mean")
    errors = pd.DataFrame({
        "full": (test.actual - test.nbeats).abs(),
        "no_season": (test.actual - np.rint(test.trend.clip(lower=0))).abs(),
        "no_slope": (test.actual - np.rint((intercept + test.seasonality).clip(lower=0))).abs(),
    })
    errors["season_gain_sum"] = errors.no_season - errors.full
    saturday = test.date.dt.dayofweek.eq(5)
    rows = {}
    for label, frame in [("Все дни", errors), ("Суббота", errors[saturday]), ("Другие дни", errors[~saturday])]:
        rows[label] = [len(frame), *frame[["full", "no_season", "no_slope"]].mean(), frame.season_gain_sum.sum()]
    return pd.DataFrame.from_dict(rows, orient="index", columns=["n", *errors.columns]).rename_axis("days")


def stability(models, series, test, codes):
    """Perturb only the final observation, recomputing all causal features."""
    primary = models[cfg.SEEDS[0]]
    columns = ["trend", "seasonality", "raw", "nbeats"]
    changes, replicas, traces = [], [], []
    for origin, block in test.groupby("origin"):
        h = series.loc[:origin]
        examples = History(h).forecast_examples()
        observed = block.pivot(index="StockCode", columns="horizon", values=columns + ["actual"]).loc[h.columns]
        base = {name: observed[name].to_numpy() for name in columns}
        active = h.tail(L).gt(0).mean().to_numpy() >= 0.5
        selected = h.columns.get_indexer(codes)
        if (selected < 0).any():
            raise ValueError("Unknown example product")
        for scenario, shock in [("+1", np.ones(len(h.columns), dtype=int)),
                                ("spike", np.rint(cfg.SPIKE_MULTIPLIER * examples.scale).astype(int))]:
            modified = h.copy()
            modified.iloc[-1] += shock
            new = predict(primary, History(modified).forecast_examples())
            delta = {name: new[name] - base[name] for name in columns}
            total = np.abs(delta["trend"]) + np.abs(delta["seasonality"])
            large = total >= 1
            cancel = large & (np.abs(delta["raw"]) <= 0.1 * total)
            traces.append(pd.DataFrame({
                "scenario": scenario, "origin": origin, "StockCode": np.repeat(codes, H),
                "horizon": np.tile(np.arange(1, H + 1), len(codes)),
                **{name: d[selected].ravel() for name, d in delta.items()},
            }))
            changes.append(pd.DataFrame({
                "scenario": scenario, "origin": origin, "StockCode": h.columns,
                "added": shock, "was_zero": h.iloc[-1].to_numpy() == 0,
                **{name: np.abs(d).mean(axis=1) for name, d in delta.items()},
                "level_change": delta["trend"].mean(1),
                "drift_change": delta["trend"][:, -1] - delta["trend"][:, 0],
                "large_steps": large.sum(1), "cancel_steps": cancel.sum(1),
                "cancel_sat": cancel[:, (np.arange(H) + origin.dayofweek + 1) % WEEK == 5].sum(1),
            }))
        for seed, net in models.items():
            other = predict(net, examples) if net is not primary else base
            descending = other["trend"][:, -1] < other["trend"][:, 0]
            replicas.append(pd.DataFrame({
                "seed": seed, "mae": np.abs(other["nbeats"] - observed["actual"].to_numpy()).mean(1),
                **{name: np.abs(other[name] - base[name]).mean(1) for name in columns},
                "same_point": (other["nbeats"] == base["nbeats"]).mean(1),
                "active_descending": np.where(active, descending, np.nan),
                "active_season_corr": np.where(active, corr(base["seasonality"], other["seasonality"]), np.nan),
            }))
    detail = pd.concat(changes).set_index(["scenario", "origin", "StockCode"]).sort_index()
    steps = pd.concat(traces).set_index(["scenario", "origin", "StockCode", "horizon"]).sort_index()
    return detail, steps, pd.concat(replicas).groupby("seed", sort=False).mean()
