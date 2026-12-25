"""Train the final detector (--fit) and check it on AuraFlight, which it never trains on.

For stitched flights from unseen pilots, use compare_detectors.py and then evaluate_end_to_end.py.

Odd AuraFlight runs were used while designing it. Even runs are the untouched check: pass --final.
"""
import pickle
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np

from aura import aura_flights
from detect import Detector, finish
from evaluate_segments import report
from evaluate_stitched import load, practice, synthetic
from flight import HZ
from synth import gentle_chandelle, ordinary_turn, steep_turn

MODEL = Path(__file__).parents[1] / "data/detector.pkl"
FLIGHTS = 360


def extra(rng, count):
    made = [(steep_turn(rng), "SteepCurve") for _ in range(count)] + [(gentle_chandelle(rng), "Chandelle") for _ in range(count)]
    return [(f, m, (0, len(f)), "synthetic") for f, m in made]


def train(clips, fillers, rng):
    turns = [ordinary_turn(rng) for _ in range(2 * len(fillers))]
    return Detector().fit(practice(clips + synthetic(rng, 60) + extra(rng, 100), fillers + turns, rng, FLIGHTS), rng)


def paired(found, gap=10):
    """AuraFlight marks two back-to-back 360s as one steep turn; the detector reports each circle."""
    out, circles = [], 0
    for a, b, m in found:
        if m == "SteepCurve" and circles == 1 and a - out[-1][1] <= gap:
            out[-1], circles = (out[-1][0], b, m), 2
        else:
            out.append((a, b, m))
            circles = int(m == "SteepCurve")
    return out


def aura(s, keep):
    turns, climbs, other, seconds = [], [], Counter(), 0
    for name, f, segments in aura_flights():
        if not keep(int(name.split("-")[1])):
            continue
        found = paired([x[:3] for x in finish(f, s.predict(f))])
        for out, mark, m in ((turns, "STEEP TURN", "SteepCurve"), (climbs, "CHANDELLE", "Chandelle")):
            out.append(([(a, b, m) for a, b, k in segments if k == mark], [x for x in found if x[2] == m]))
        other.update(m for *_, m in found if m not in ("SteepCurve", "Chandelle", "Turn"))
        seconds += len(f) / HZ
    print(f"{seconds / 3600:.1f} h of real AuraFlight")
    report("  steep turns", turns)
    report("  chandelles", climbs)
    print("  other maneuvers reported (none were flown):", dict(other))


def main():
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng(0)
    clips, fillers, _ = load()
    if "--fit" in sys.argv or not MODEL.exists():
        MODEL.write_bytes(pickle.dumps(train(clips, [f for f, _ in fillers], rng)))
    s = pickle.loads(MODEL.read_bytes())
    aura(s, lambda n: n % 2 == (0 if "--final" in sys.argv else 1))


if __name__ == "__main__":
    main()
