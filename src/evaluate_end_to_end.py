"""Detection and grading together, on saved compare_detectors.py results: python src/evaluate_end_to_end.py FOLD_FILES"""
import pickle
import sys
import warnings
from collections import Counter

import numpy as np

from aura import aura_flights
from detect import TURNS, finish
from evaluate_detect import paired
from evaluate_grader import cut, interval, load
from evaluate_grades import within
from evaluate_segments import match, report
from flight import HZ
from score import Scorer
from synth import NEW, SHARED
from upsets import combine


def fingerprint(f, a, b):
    """Speed is untouched by stitching, so it identifies the original clip."""
    g = f.iloc[a:b]
    return tuple(np.round(np.sqrt(g.vx**2 + g.vy**2 + g.vz**2).to_numpy()[:12], 3))


def detection(folds):
    """Porto's SteepCurve is any banked turn, so a short Turn counts as one there."""
    before, after = [], []
    for r in folds:
        for f, truth, found in r["stitched"]:
            before.append((truth, [x[:3] for x in found]))
            after.append((truth, [(a, b, "SteepCurve" if m == "Turn" else m) for a, b, m, *_ in combine(f, finish(f, found))]))
    print(len(after), "stitched flights from unseen pilots")
    report("untidied", before)
    report("place only", after, labelled=False)
    report("place and name", after)
    kinds = sorted({m for t, _ in after for *_, m in t})
    for name, group in [("Porto maneuvers", set(kinds) - set(NEW)), ("  without turns", set(kinds) - set(NEW) - TURNS), *((f"  {m}", {m}) for m in kinds)]:
        report(name, [([x for x in t if x[2] in group], [x for x in p if x[2] in group]) for t, p in after])


def aura(r):
    flights = {n: f for n, f, _ in aura_flights()}
    for side, name in ((1, "design runs"), (0, "held-out runs")):
        other = Counter()
        for tidy in (False, True):
            turns, climbs = [], []
            for n, truth, found in r["aura"]:
                if int(n.split("-")[1]) % 2 != side:
                    continue
                found = paired([x[:3] for x in (combine(flights[n], finish(flights[n], found)) if tidy else found)])
                for out, mark, m in ((turns, "STEEP TURN", "SteepCurve"), (climbs, "CHANDELLE", "Chandelle")):
                    out.append(([(a, b, m) for a, b, k in truth if k == mark], [x for x in found if x[2] == m]))
                other.update(m for *_, m in found if tidy and m not in TURNS)
            report(f"  {name} steep turns" + " tidied" * tidy, turns)
            report(f"  {name} chandelles" + " tidied" * tidy, climbs)
        print("    also reported:", dict(other))


def grading(folds):
    flights, spans, kinds, pilots, bad = load()
    known = {fingerprint(f, *s): i for i, (f, s) in enumerate(zip(flights, spans))}
    scorer, rows, lost = Scorer(SHARED), [], {False: [0, 0], True: [0, 0]}
    for r in folds:
        for f, truth, found in r["stitched"]:
            found = combine(f, finish(f, found))
            hits = dict(match(truth, [x[:3] for x in found], 0.5))
            for i, (a, b, m) in enumerate(truth):
                n = known.get(fingerprint(f, round(a * HZ), round(b * HZ)))
                if n is None or kinds[n] not in SHARED:
                    continue
                lost[bad[n]][1] += 1
                if i not in hits:
                    lost[bad[n]][0] += 1
                    continue
                c, *_, core = found[hits[i]]
                rows.append((n, scorer.distance(cut(flights[n], spans[n]), m), scorer.distance(f.iloc[int(c * HZ):int(core * HZ) + 1].reset_index(drop=True), m)))
    n, exact, detected = (np.array(x) for x in zip(*rows))
    print(f"{len(n)} real maneuvers found and named; missed or misnamed: Good {lost[False][0]}/{lost[False][1]}, Bad {lost[True][0]}/{lost[True][1]}")
    for name, s in (("exact start and stop", exact), ("detected start and stop", detected)):
        print(f"  {name:26s}{within(bad[n], s, kinds[n]):.3f}  ({interval(bad[n], kinds[n], pilots[n], s)})")
    print(f"  difference ({interval(bad[n], kinds[n], pilots[n], detected, exact)})")


def main():
    warnings.filterwarnings("ignore")
    folds = []
    for p in sys.argv[1:]:
        with open(p, "rb") as h:
            folds.append(pickle.load(h))
    detection(folds)
    for p, r in zip(sys.argv[1:], folds):
        print(p)
        aura(r)
    grading(folds)


if __name__ == "__main__":
    main()
