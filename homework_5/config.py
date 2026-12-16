"""One specification. Dates, cohort, windowing and batch size live in HW4."""

from pathlib import Path

from homework_4 import config as hw4

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEEDS = (hw4.SEED, 17, 137)  # first = reported model, others = stability only
WIDTH = 128
REPEATS = 2
HARMONICS = 3
LEARNING_RATE = 0.0015
MAX_EPOCHS = 30
SCALE_WEIGHT = 0.4
SPIKE_MULTIPLIER = 3
