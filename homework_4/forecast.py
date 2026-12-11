"""Seasonal-naive intervals and global direct-quantile models."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from homework_4 import config

QUANTILE_COLUMNS = ["P10", "P50", "P90"]
BASELINE = "seasonal_naive"
NEURAL = "global_mlp"
WEEKDAY = "weekday_mlp"


class SeasonalNaive:
    def __init__(self, train, first_sales):
        season = config.SEASON_DAYS
        weeks = (config.HORIZON_DAYS + season - 1) // season
        residual_quantiles = []
        for week in range(1, weeks + 1):
            lag = week * season
            observed = train.index.to_numpy()[:, None] >= (
                first_sales.to_numpy()[None, :] + np.timedelta64(lag, "D")
            )
            residuals = train.diff(lag).where(observed)
            by_weekday = [
                residuals.loc[residuals.index.dayofweek == weekday].quantile(
                    config.QUANTILES, interpolation="higher",
                ).to_numpy().T
                for weekday in range(season)
            ]
            residual_quantiles.append(by_weekday)
        self.residual_quantiles = np.array(residual_quantiles)
        if not np.isfinite(self.residual_quantiles).all():
            raise ValueError("Training history is insufficient for seasonal residual quantiles")

    def predict(self, history, target_dates):
        steps = np.arange(len(target_dates))
        season = config.SEASON_DAYS
        last_week = history.iloc[-season:].to_numpy()
        point = last_week[steps % season]
        residuals = self.residual_quantiles[steps // season, target_dates.dayofweek]
        return np.maximum(point[..., None] + residuals, 0).astype("int64").transpose(1, 0, 2)


@dataclass
class Examples:
    features: np.ndarray
    scale: np.ndarray
    targets: np.ndarray | None = None


class History:
    def __init__(self, daily):
        self.dates = daily.index
        self.values = daily.to_numpy(dtype=np.float32)
        active = self.values > 0
        self.first = np.where(active.any(axis=0), active.argmax(axis=0), len(daily))
        self.last = np.maximum.accumulate(np.where(active, np.arange(len(daily))[:, None], -1), axis=0)
        self.sale_days = active.cumsum(axis=0)
        self.log_units = np.log1p(self.values).cumsum(axis=0)

    def examples(self, origins, items, *, with_targets=False):
        lookback = np.arange(1 - config.CONTEXT_DAYS, 1)
        lag = origins[:, None] + lookback
        age = origins - self.first[items] + 1
        if (age < config.CONTEXT_DAYS).any():
            raise ValueError("A feature window starts before a product's first sale")
        window = self.values[lag, items[:, None]]
        sale_days = self.sale_days[origins, items]
        scale = np.maximum(1, np.expm1(self.log_units[origins, items] / sale_days))
        context = np.log1p(window / scale[:, None])
        present = window > 0
        statistics = np.column_stack([
            present[:, -7:].mean(axis=1),
            present[:, -28:].mean(axis=1),
            present.mean(axis=1),
            sale_days / age,
            np.log1p(scale),
            np.log1p(age),
            np.log1p(origins - self.last[origins, items]),
        ])
        weekday = np.eye(config.SEASON_DAYS)[self.dates[origins].dayofweek]
        features = np.concatenate([context, statistics, weekday], axis=1).astype(np.float32)
        targets = None
        if with_targets:
            target_positions = origins[:, None] + np.arange(1, config.HORIZON_DAYS + 1)
            targets = self.values[target_positions, items[:, None]]
        return Examples(features, scale.astype(np.float32), targets)

    def training_examples(self):
        lookback = config.CONTEXT_DAYS
        origins = np.arange(lookback - 1, len(self.dates) - config.HORIZON_DAYS, config.TRAIN_STRIDE_DAYS)
        origin_indices, items = np.where(origins[:, None] - lookback + 1 >= self.first[None, :])
        return self.examples(origins[origin_indices], items, with_targets=True)

    def forecast_examples(self):
        items = np.arange(self.values.shape[1])
        return self.examples(np.full(len(items), len(self.dates) - 1), items)


class WeekdayHistory(History):
    def examples(self, origins, items, *, with_targets=False):
        examples = super().examples(origins, items, with_targets=with_targets)
        context = examples.features[:, :config.CONTEXT_DAYS]
        units = np.expm1(context)
        summaries = np.column_stack([
            units[:, -7:].mean(axis=1),
            units[:, -28:].mean(axis=1),
            units.mean(axis=1),
            context[:, -14:].max(axis=1),
            context[:, -28:].max(axis=1),
            context.max(axis=1),
        ])
        return Examples(np.concatenate([examples.features, summaries], axis=1), examples.scale, examples.targets)


class QuantileMLP(nn.Module):
    log_target = True

    def __init__(self, n_features, width, dropout):
        super().__init__()
        head = nn.Linear(width, config.HORIZON_DAYS * len(config.QUANTILES))
        with torch.no_grad():
            head.bias.copy_(torch.tensor([-4.5, -2.0, -0.5]).repeat(config.HORIZON_DAYS))
        self.layers = nn.Sequential(
            nn.Linear(n_features, width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, width), nn.SiLU(), head,
        )

    def forward(self, features):
        logits = self.layers(features).reshape(-1, config.HORIZON_DAYS, len(config.QUANTILES))
        return F.softplus(logits).cumsum(dim=-1)


class WeekdayQuantileMLP(nn.Module):
    """Share one quantile head across weekdays using same-weekday sales lags."""

    log_target = False

    def __init__(self, n_features, width, dropout):
        super().__init__()
        season = config.SEASON_DAYS
        self.past_weeks = config.CONTEXT_DAYS // season
        self.forecast_weeks = (config.HORIZON_DAYS + season - 1) // season
        embedding = config.WEEKDAY_EMBEDDING_WIDTH
        head_width = config.WEEKDAY_HEAD_WIDTH
        self.context = nn.Sequential(
            nn.Linear(n_features, width), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(width, embedding), nn.SiLU(),
        )
        head = nn.Linear(head_width, self.forecast_weeks * len(config.QUANTILES))
        with torch.no_grad():
            head.bias.copy_(torch.tensor([-3.5, -0.5, 0.1]).repeat(self.forecast_weeks))
        self.head = nn.Sequential(
            nn.Linear(embedding + self.past_weeks + season + 3, head_width), nn.SiLU(), head,
        )

    def forward(self, features):
        season = config.SEASON_DAYS
        weekday = features[:, -(season + 6):-6].argmax(dim=1)
        next_weekdays = (weekday[:, None] + torch.arange(1, season + 1, device=features.device)) % season
        calendar = F.one_hot(next_weekdays, num_classes=season).to(features.dtype)
        context = features[:, :config.CONTEXT_DAYS]
        # Column k contains the last eight values for weekday k of the forecast.
        lags = context.reshape(-1, self.past_weeks, season).transpose(1, 2).flip((2,))
        summaries = torch.stack([
            (lags > 0).float().mean(dim=2), lags.mean(dim=2), lags[:, :, :4].mean(dim=2),
        ], dim=-1)
        embedding = self.context(features)[:, None, :].expand(-1, season, -1)
        out = self.head(torch.cat([embedding, lags, calendar, summaries], dim=2))
        ordered = out.reshape(-1, season, self.forecast_weeks, len(config.QUANTILES)).transpose(1, 2)
        logits = ordered.reshape(-1, self.forecast_weeks * season, len(config.QUANTILES))
        return F.softplus(logits[:, :config.HORIZON_DAYS]).cumsum(dim=-1)


def pinball(errors, quantiles):
    return np.maximum(quantiles * errors, (quantiles - 1) * errors)


@torch.inference_mode()
def predict_neural(model, examples):
    model.eval()
    quantiles = model(torch.from_numpy(examples.features)).numpy()
    if model.log_target:
        quantiles = np.expm1(quantiles)
    return np.rint(quantiles * examples.scale[:, None, None]).astype("int64")


def fit_neural(train, through_validation, origins, *, progress=None):
    return _fit_candidates(
        train, through_validation, origins, History, QuantileMLP, config.MODEL_CANDIDATES, progress,
    )


def fit_weekday_network(train, through_validation, origins, *, progress=None):
    return _fit_candidates(
        train, through_validation, origins, WeekdayHistory, WeekdayQuantileMLP, config.WEEKDAY_CANDIDATES, progress,
    )


def _fit_candidates(train, through_validation, origins, history_type, model_type, candidates, progress):
    torch.set_num_threads(config.CPU_THREADS)
    train_examples = history_type(train).training_examples()
    history = history_type(through_validation)
    origin_positions = through_validation.index.get_indexer(origins.history_through)
    origin_indices = np.repeat(origin_positions, train.shape[1])
    item_indices = np.tile(np.arange(train.shape[1]), len(origins))
    val = history.examples(origin_indices, item_indices, with_targets=True)

    features = torch.from_numpy(train_examples.features)
    normalized_targets = train_examples.targets / train_examples.scale[:, None]
    target = torch.from_numpy(np.log1p(normalized_targets) if model_type.log_target else normalized_targets)
    target = target.unsqueeze(-1)
    scale = torch.from_numpy(train_examples.scale)
    levels = torch.tensor(config.QUANTILES, dtype=target.dtype)
    best_model, best_score = None, float("inf")
    runs = []
    for name, params in candidates.items():
        torch.manual_seed(config.SEED)
        shuffler = torch.Generator().manual_seed(config.SEED)
        model = model_type(features.shape[1], params["width"], params["dropout"])
        weights = scale.pow(params.get("scale_weight", 0))
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=params["learning_rate"], weight_decay=config.WEIGHT_DECAY,
        )
        best_epoch, candidate_score = 0, float("inf")
        patience_score, last_improvement = float("inf"), 0
        for epoch in range(1, config.MAX_EPOCHS + 1):
            model.train()
            train_loss = 0.0
            for batch in torch.randperm(len(features), generator=shuffler).split(config.BATCH_SIZE):
                optimizer.zero_grad(set_to_none=True)
                errors = target[batch] - model(features[batch])
                pointwise = torch.maximum(levels * errors, (levels - 1) * errors)
                batch_weights = weights[batch]
                loss = (pointwise * batch_weights[:, None, None]).mean() / batch_weights.mean()
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(batch)
            prediction = predict_neural(model, val)
            val_loss = float(pinball(val.targets[..., None] - prediction, np.array(config.QUANTILES)).mean())
            runs.append({
                "candidate": name, "epoch": epoch, **params, "train_windows": len(features),
                "target_scale": "log" if model.log_target else "linear",
                "train_pinball": train_loss / len(features), "validation_pinball": val_loss,
            })
            if progress is not None:
                progress(name, epoch, val_loss)
            if val_loss < candidate_score:
                candidate_score, best_epoch = val_loss, epoch
                if val_loss < best_score:
                    best_score = val_loss
                    best_model = {key: value.detach().clone() for key, value in model.state_dict().items()}
                    best_name, best_params, selected_epoch = name, params, epoch
            if val_loss < patience_score - config.MIN_VALIDATION_IMPROVEMENT:
                patience_score, last_improvement = val_loss, epoch
            if epoch - last_improvement >= config.PATIENCE:
                break
        for row in runs[-epoch:]:
            row["candidate_best"] = row["epoch"] == best_epoch
    if best_model is None:
        raise ValueError("No candidate produced a finite validation score")
    selected = model_type(features.shape[1], best_params["width"], best_params["dropout"])
    selected.load_state_dict(best_model)
    tuning = pd.DataFrame(runs)
    tuning["selected"] = tuning.candidate.eq(best_name) & tuning.epoch.eq(selected_epoch)
    return selected, tuning


def rolling_predictions(daily, origins, items, seasonal, neural, *, weekday=None):
    frames = []
    for row in origins.itertuples(index=False):
        history = daily.loc[:row.history_through]
        target = daily.loc[row.target_start:row.target_end]
        actual = target.to_numpy().T.ravel()
        codes = np.repeat(daily.columns, len(target))
        predictions = {
            BASELINE: seasonal.predict(history, target.index),
            NEURAL: predict_neural(neural, History(history).forecast_examples()),
        }
        if weekday is not None:
            predictions[WEEKDAY] = predict_neural(weekday, WeekdayHistory(history).forecast_examples())
        for model, quantiles in predictions.items():
            data = pd.DataFrame({
                "split": row.split, "model": model, "origin": row.history_through,
                "date": np.tile(target.index, daily.shape[1]),
                "horizon": np.tile(np.arange(1, len(target) + 1), daily.shape[1]),
                "StockCode": codes, "group": items.loc[codes, "group"].to_numpy(), "actual": actual,
            })
            frames.append(data.join(pd.DataFrame(quantiles.reshape(-1, len(config.QUANTILES)),
                                                 columns=QUANTILE_COLUMNS)))
    return pd.concat(frames, ignore_index=True)
