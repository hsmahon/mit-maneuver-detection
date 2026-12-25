"""Synthetic maneuvers with known geometry: python src/test_flight.py"""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from flight import COLUMNS, facts
from rules import label


def fly(*steps, speed=110.0):
    """steps: (seconds, roll deg, pull deg, yaw deg) flown about the aircraft's own axes."""
    r, frames = Rotation.identity(), []
    for seconds, *turn in steps:
        n = int(seconds * 5)
        for _ in range(n):
            r = r * Rotation.from_rotvec(np.radians(np.array(turn) / n))
            frames.append(r)
    heading, pitch, roll = np.array([x.as_euler("ZYX", degrees=True) for x in frames]).T
    north, east, down = np.array([x.apply([speed, 0, 0]) for x in frames]).T
    t = np.arange(len(frames)) / 5 + 1
    return pd.DataFrame(dict(zip(COLUMNS, [
        t, np.cumsum(east) / 5, np.cumsum(north) / 5, np.cumsum(-down) / 5 + 1000,
        east, north, -down, heading % 360, pitch, roll])))


CASES = {
    "Immelmann": [(10, 0, 180, 0), (3, 180, 0, 0)],
    "Split-S": [(3, 180, 0, 0), (10, 0, 180, 0)],
    "HalfCubanEight": [(12, 0, 225, 0), (3, 180, 0, 0), (3, 0, 45, 0)],
    "CubanEight": [(12, 0, 225, 0), (3, 180, 0, 0), (14, 0, 270, 0), (3, 180, 0, 0), (3, 0, 45, 0)],
    "Roll": [(1, 0, 15, 0), (4, 360, 0, 0)],
}

for name, steps in CASES.items():
    got = label(facts(fly(*steps)))
    assert got == name, (name, got, facts(fly(*steps)))
x = facts(fly(*CASES["Immelmann"]))
assert abs(x["roll_net"] - 180) < 8 and abs(x["pull_total"] - 180) < 8 and x["altitude_change"] > 0
print("ok")
