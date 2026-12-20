"""Paths and raw data loading."""
import os
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("DATA_DIR", ROOT / "ml-super-over-dataset"))
ART = ROOT / "artifacts"
LABELS = ["dot", "single", "double", "four", "six", "wicket", "extra"]
L2I = {l: i for i, l in enumerate(LABELS)}


def load():
    """Return train, test, players, venues with raw values."""
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    players = pd.read_csv(DATA / "players.csv").set_index("player_id")
    venues = pd.read_csv(DATA / "venues.csv").set_index("venue_id")
    return train, test, players, venues
