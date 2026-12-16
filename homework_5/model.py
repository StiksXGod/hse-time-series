"""Interpretable N-BEATS with shared blocks and a strictly weekly basis."""

from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from torch import nn

from homework_4 import config as hw4
from homework_4.forecast import History
from homework_5 import config as cfg

L, H, WEEK = hw4.CONTEXT_DAYS, hw4.HORIZON_DAYS, hw4.SEASON_DAYS


def basis(length, weekly):
    if not weekly:
        return torch.stack((torch.ones(length), torch.linspace(-1, 1, length)))
    # Construct one cycle in double precision, without a DC term.
    phase = torch.arange(length) % WEEK
    k = torch.arange(1, cfg.HARMONICS + 1, dtype=torch.float64)
    angle = 2 * torch.pi / WEEK * k[:, None] * phase
    return torch.cat((angle.cos(), angle.sin())).float()


class BasisBlock(nn.Module):
    def __init__(self, n_features, weekly):
        super().__init__()
        self.register_buffer("past", basis(L, weekly))
        self.register_buffer("future", basis(H, weekly))
        self.net = nn.Sequential(
            nn.Linear(n_features, cfg.WIDTH), nn.SiLU(),
            nn.Linear(cfg.WIDTH, cfg.WIDTH), nn.SiLU(),
            nn.Linear(cfg.WIDTH, 2 * len(self.future)),
        )

    def forward(self, x):
        back, ahead = self.net(x).chunk(2, dim=1)
        return back @ self.past, ahead @ self.future


class NBeats(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.trend = BasisBlock(n_features, weekly=False)
        self.seasonality = BasisBlock(n_features, weekly=True)

    def forward(self, x):
        residual, context = x[:, :L], x[:, L:]
        forecast = 0
        for block in (self.trend, self.seasonality):
            for _ in range(cfg.REPEATS):
                backcast, ahead = block(torch.cat((residual, context), dim=1))
                residual = residual - backcast
                # Accumulate in double precision before discrete inference.
                forecast = forecast + (ahead if self.training else ahead.double())
        return forecast


def postprocess(raw):
    return raw.clamp_min(0).round()


@torch.inference_mode()
def predict(model, examples):
    """Observe actual block outputs without changing the model's forward path."""
    model.eval()
    traces = {model.trend: [], model.seasonality: []}

    def capture(block, inputs, outputs):
        traces[block].append(outputs[1].double().numpy())  # forecast, not backcast

    scale = examples.scale[:, None].astype(np.float64)
    hooks = [block.register_forward_hook(capture) for block in traces]
    try:
        raw = model(torch.from_numpy(examples.features)) * torch.from_numpy(scale)
    finally:
        for hook in hooks:
            hook.remove()
    point = postprocess(raw).numpy().astype(np.int64)
    raw = raw.numpy()
    return {
        "raw": raw, "nbeats": point,
        "trend": scale * sum(traces[model.trend]),
        "seasonality": scale * sum(traces[model.seasonality]),
        "clipping": np.maximum(-raw, 0),
        "rounding": np.rint(np.maximum(raw, 0)) - np.maximum(raw, 0),
    }


def datasets(through_validation, val_origins):
    train = through_validation.loc[:hw4.TRAIN_END]
    if through_validation.index[-1] != pd.Timestamp(hw4.VALIDATION_END):
        raise ValueError("Expected data ending exactly at the validation cutoff")
    if not val_origins.split.eq("validation").all():
        raise ValueError("Only validation starts are allowed for early stopping")
    positions = through_validation.index.get_indexer(val_origins.history_through)
    if positions.min() < len(train) - 1 or positions.max() + H >= len(through_validation):
        raise ValueError("Validation targets cross a split boundary")
    n = train.shape[1]
    val = History(through_validation).examples(
        np.repeat(positions, n), np.tile(np.arange(n), len(positions)), with_targets=True,
    )
    return History(train).training_examples(), val


def fit(train, val, seed, *, epochs=None):
    """Select the primary epoch on validation. Replicas use that exact budget."""
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    x = torch.from_numpy(train.features)
    scale = torch.from_numpy(train.scale)[:, None]
    target = torch.from_numpy(train.targets) / scale
    weights = scale.pow(cfg.SCALE_WEIGHT)
    weights /= weights.mean()
    model = NBeats(x.shape[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=hw4.WEIGHT_DECAY)
    best = reference = np.inf
    improved_at = 0
    rows = []
    for epoch in range(1, (epochs or cfg.MAX_EPOCHS) + 1):
        model.train()
        train_loss = 0.0
        for batch in torch.randperm(len(x), generator=rng).split(hw4.BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss = ((model(x[batch]) - target[batch]).abs() * weights[batch]).mean()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch)
        model.eval()
        with torch.inference_mode():
            raw = model(torch.from_numpy(val.features)) * torch.from_numpy(val.scale[:, None])
            mae = np.abs(postprocess(raw).numpy() - val.targets).mean()
        if not np.isfinite(train_loss + mae):
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
        rows.append((seed, epoch, len(x), train_loss / len(x), mae))
        if (epochs is None and mae < best) or epoch == epochs:
            best, chosen, state = mae, epoch, deepcopy(model.state_dict())
        if mae < reference - hw4.MIN_VALIDATION_IMPROVEMENT:
            reference, improved_at = mae, epoch
        if epochs is None and epoch - improved_at >= hw4.PATIENCE:
            break
    log = pd.DataFrame(rows, columns=["seed", "epoch", "windows", "train_loss", "validation_mae"])
    log["selected"] = log.epoch.eq(chosen)
    return state, log


def get_models(through_validation, val_origins, *, retrain=False):
    torch.set_num_threads(hw4.CPU_THREADS)
    torch.use_deterministic_algorithms(True)
    cfg.RESULTS.mkdir(exist_ok=True)
    checkpoint = cfg.RESULTS / "nbeats.pt"
    log_path = cfg.RESULTS / "training.csv"
    n_features = History(through_validation).forecast_examples().features.shape[1]
    if retrain or not (checkpoint.exists() and log_path.exists()):
        train, val = datasets(through_validation, val_origins)
        states, logs, epochs = {}, [], None
        for seed in cfg.SEEDS:
            states[seed], log = fit(train, val, seed, epochs=epochs)
            epochs = int(log.loc[log.selected, "epoch"].item())
            logs.append(log)
        torch.save(states, checkpoint)
        pd.concat(logs, ignore_index=True).to_csv(log_path, index=False)
    states = torch.load(checkpoint, map_location="cpu", weights_only=True)
    models = {}
    for seed in cfg.SEEDS:
        net = NBeats(n_features)
        net.load_state_dict(states[seed])
        models[seed] = net.eval()
    return models, pd.read_csv(log_path)
