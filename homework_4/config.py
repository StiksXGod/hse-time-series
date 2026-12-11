"""Calendar, forecast windows and training-only criteria for the SKU cohort."""

PANEL_START = "2010-12-02"
PANEL_END = "2011-12-08"
TRAIN_END = "2011-09-01"
VALIDATION_END = "2011-10-13"

HORIZON_DAYS = 14
CONTEXT_DAYS = 56
ORIGIN_STEP_DAYS = 7

# Minimum history for one 56-day input and its 14-day training target.
MIN_TRAIN_HISTORY = CONTEXT_DAYS + HORIZON_DAYS
MIN_REGULAR_SHARE = 0.60
MIN_INTERMITTENT_SHARE = 0.25
GROUPS = ("Регулярный", "Нерегулярный", "Редкий")

NON_MERCHANDISE = frozenset({"AMAZONFEE", "B", "BANK CHARGES", "C2", "DOT", "M", "POST", "S"})

QUANTILES = (0.10, 0.50, 0.90)
SEASON_DAYS = 7
MIN_SALES_FOR_PEAK = 5

SEED = 42
CPU_THREADS = 4
TRAIN_STRIDE_DAYS = 3
BATCH_SIZE = 1_024
MAX_EPOCHS = 20
PATIENCE = 5
WEIGHT_DECAY = 0.0001
MIN_VALIDATION_IMPROVEMENT = 0.001
MODEL_CANDIDATES = {
    "mlp_48": {"width": 48, "dropout": 0.0, "learning_rate": 0.002},
    "mlp_96": {"width": 96, "dropout": 0.0, "learning_rate": 0.0015},
    "mlp_96_dropout": {"width": 96, "dropout": 0.15, "learning_rate": 0.0015},
}
WEEKDAY_EMBEDDING_WIDTH = 32
WEEKDAY_HEAD_WIDTH = 40
WEEKDAY_CANDIDATES = {
    "weekday_96": {"width": 96, "dropout": 0.15, "learning_rate": 0.002, "scale_weight": 0.40},
    "weekday_160": {"width": 160, "dropout": 0.15, "learning_rate": 0.002, "scale_weight": 0.40},
    "weekday_96_stronger_weights": {"width": 96, "dropout": 0.15, "learning_rate": 0.002, "scale_weight": 0.65},
}
