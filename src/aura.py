"""AuraFlight recordings in the MIT schema, with their START/END markers as segments."""
from pathlib import Path

import numpy as np
import pandas as pd

from flight import COLUMNS, FT, HZ

ROOT = Path(__file__).parents[1] / "data/aura"


def load_aura(path):
    """Returns the flight at 5 Hz and its marked segments as (start s, end s, label)."""
    raw = pd.read_csv(path, low_memory=False)
    marks = raw.iloc[:, 0].fillna("").str.strip().str.replace("STEP TURN", "STEEP TURN")
    t = raw.Milliseconds.to_numpy() / 1000
    t -= t[0]
    segments, start = [], {}
    for i in marks.index[marks != ""]:
        name, _, side = marks[i].rpartition(" ")
        if name in start:  # an END, or run 20's takeoff whose END was typed as a second START
            segments.append((start.pop(name), t[i], name))
        elif side == "START":
            start[name] = t[i]
    assert not start, (path.name, start)

    keep = np.r_[True, np.diff(t) > 0]
    t, raw = t[keep], raw[keep]
    grid = np.arange(0, t[-1], 1 / HZ)

    def at(x):
        return np.interp(grid, t, x)

    def rate(x):
        return np.gradient(np.convolve(np.pad(x, 2, "edge"), np.ones(5) / 5, "valid"), 1 / HZ)

    north = at(np.radians(raw.Latitude - raw.Latitude.iloc[0])) * 6371000
    east = at(np.radians(raw.Longitude - raw.Longitude.iloc[0])) * 6371000 * np.cos(np.radians(raw.Latitude.iloc[0]))
    up = at(raw.Altitude) * FT
    heading = np.degrees(at(np.unwrap(np.radians(raw.TrueHeading)))) % 360
    f = pd.DataFrame(dict(zip(COLUMNS, [grid + 1, east, north, up, rate(east), rate(north), rate(up),
                                        heading, -at(raw.Pitch), -at(raw.Bank)])))
    for c in ("xEast", "yNorth", "zUp"):
        f[c] += 1 - f[c].min()
    return f, segments


def aura_flights():
    for path in sorted(ROOT.glob("*.csv")):
        yield path.stem, *load_aura(path)
