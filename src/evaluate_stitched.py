"""Aerobatic start/stop detection on stitched Porto flights, then a check on real AuraFlight flights."""
import warnings
from collections import Counter

import numpy as np
from sklearn.model_selection import GroupKFold

from aura import aura_flights
from evaluate_segments import report
from flight import HZ, facts, is_moving, load_porto, porto_files
from rules import label
from segment import NONE, Segmenter, frames, runs, second_labels
from stitch import BACKGROUND, EXCLUDED, active, stitch
from synth import NEW, generate

PER_FLIGHT, TRAIN_FLIGHTS = 8, 200


def load():
    clips, fillers, dropped = [], [], 0
    for path, maneuver, pilot, grade in porto_files():
        if maneuver in EXCLUDED:
            continue
        f = load_porto(path)
        if maneuver in BACKGROUND:
            if len(f) > 10 * HZ and f.roll.abs().max() < 45:
                fillers.append((f, pilot))
        elif is_moving(f) and (span := active(f, maneuver)):
            clips.append((f, maneuver, span, pilot))
        else:
            dropped += 1
    return clips, fillers, dropped


def practice(clips, fillers, rng, count=None):
    """Training flights sample maneuvers evenly; test flights use every clip exactly once."""
    if count:
        kinds = sorted({c[1] for c in clips})
        by_kind = {k: [c for c in clips if c[1] == k] for k in kinds}
        groups = [[by_kind[k][rng.integers(len(by_kind[k]))] for k in rng.choice(kinds, PER_FLIGHT)] for _ in range(count)]
    else:
        order = rng.permutation(len(clips))
        groups = [[clips[i] for i in order[a:a + PER_FLIGHT]] for a in range(0, len(order), PER_FLIGHT)]
    return [stitch([c[:3] for c in g], fillers, rng) for g in groups]


def synthetic(rng, count):
    made = [(generate(m, rng), m) for m in NEW for _ in range(count)]
    return [(f, m, (0, len(f)), "synthetic") for f, m in made]


def examples(flights):
    return [(x := frames(f), second_labels(s, len(x))) for f, s in flights]


def without_labels(f):
    """Cut wherever the aircraft is rotating or banked, then name each piece with the rules."""
    spin = f.roll.abs() > 20
    spin |= f[["pitch"]].diff().abs().max(axis=1) * HZ > 10
    busy = (spin.rolling(HZ, center=True, min_periods=1).mean() > 0.5).iloc[::HZ].to_numpy()
    y = np.where(busy, "x", NONE).astype(object)
    for a, b, _ in runs(np.where(busy, NONE, "gap").astype(object)):
        if b - a <= 2:
            y[a:b] = "x"
    named = [(a, b, label(facts(f.iloc[a * HZ:b * HZ + 1]))) for a, b, _ in runs(y) if b - a >= 3]
    return [s for s in named if s[2] not in BACKGROUND | EXCLUDED]


def main():
    warnings.filterwarnings("ignore", message="Gimbal lock")
    rng = np.random.default_rng(0)
    clips, fillers, dropped = load()
    print(len(clips), "maneuver clips,", len(fillers), "background clips,", dropped, "dropped;", dict(Counter(c[1] for c in clips)))
    pilots = np.array([c[3] for c in clips])
    trained, simple = [], []
    for train, test in GroupKFold(5).split(clips, groups=pilots):
        held = set(pilots[test])
        s = Segmenter().fit(examples(practice([clips[i] for i in train] + synthetic(rng, 100), [f for f, p in fillers if p not in held], rng, TRAIN_FLIGHTS)))
        own = [f for f, p in fillers if p in held]
        for f, truth in practice([clips[i] for i in test] + synthetic(rng, 8), own, rng):
            trained.append((truth, runs(s.predict(frames(f)))))
            simple.append((truth, without_labels(f)))
    print(len(trained), "stitched test flights from unseen pilots")
    report("no labels: cut + rules", simple)
    report("trained, place only", trained, labelled=False)
    report("trained, place and name", trained)
    for m in sorted({c[1] for c in clips}) + NEW:
        report("  " + m, [([s for s in t if s[2] == m], [s for s in p if s[2] == m]) for t, p in trained])

    s = Segmenter().fit(examples(practice(clips + synthetic(rng, 100), [f for f, _ in fillers], rng, TRAIN_FLIGHTS)))
    turns, climbs, false, seconds = [], [], Counter(), 0
    for _, f, segments in aura_flights():
        found = runs(s.predict(frames(f)))
        turns.append(([(a, b, "SteepCurve") for a, b, m in segments if m == "STEEP TURN"], [x for x in found if x[2] == "SteepCurve"]))
        climbs.append(([(a, b, "Chandelle") for a, b, m in segments if m == "CHANDELLE"], [x for x in found if x[2] == "Chandelle"]))
        false.update(m for *_, m in found if m not in ("SteepCurve", "Chandelle"))
        seconds += len(f) / HZ
    print(f"\nTrained on stitched Porto and synthetic only, run on {seconds / 3600:.1f} h of real AuraFlight flights:")
    report("steep turns", turns)
    report("chandelles", climbs)
    print("aerobatics reported (none were flown):", dict(false))


if __name__ == "__main__":
    main()
