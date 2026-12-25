"""Grading a maneuver with no Good/Bad examples: which reference works? Tested on maneuvers whose marks we hide."""
import warnings

import numpy as np

from evaluate_grader import cut, interval, load
from evaluate_grades import within
from grade import grade
from grader import nearest, profile, rank, warp
from stitch import active
from synth import SHARED, generate


def main():
    warnings.filterwarnings("ignore")
    flights, spans, kinds, pilots, bad = load()
    keep = np.isin(kinds, SHARED)
    clean = [cut(f, s) for f, s, k in zip(flights, spans, keep) if k]
    kinds, pilots, bad = kinds[keep], pilots[keep], bad[keep]
    shape = np.array([profile(f) for f in clean])
    rules = np.array([grade(f, k)["deviation"] for f, k in zip(clean, kinds)])
    rng = np.random.default_rng(0)
    made, one, both = np.empty(len(kinds)), np.zeros(len(kinds)), np.empty(len(kinds))
    singles = []
    for k in SHARED:
        i = np.flatnonzero(kinds == k)
        fake = []
        while len(fake) < 200:
            f = generate(k, rng)
            if span := active(f, k):
                fake.append(profile(cut(f, span)))
        made[i] = nearest(np.array([warp(shape[n], np.array(fake)) for n in i]))
        good = i[~bad[i]]
        picks = rng.choice(good, 20, replace=False)
        d = np.array([warp(shape[n], shape[picks]) for n in i])
        singles.append((i, picks, d))
        both[i] = rank(made[i], made[i]) + rank(rules[i], rules[i])
    print(f"{len(kinds)} clips of {len(SHARED)} maneuvers, {bad.sum()} Bad; no marks used by any score")
    for name, s in {"guessed tolerances": rules, "distance to synthetic": made, "the two averaged": both}.items():
        print(f"  {name:28s}{within(bad, s, kinds):.3f}  ({interval(bad, kinds, pilots, s)})")
    print(f"  averaged minus tolerances   ({interval(bad, kinds, pilots, both, rules)})")
    for name, blend in (("one Good example", False), ("one example + tolerances", True)):
        runs = []
        for j in range(20):
            s, use = np.empty(len(kinds)), np.ones(len(kinds), bool)
            for i, picks, d in singles:
                s[i] = rank(d[:, j], d[:, j]) + (rank(rules[i], rules[i]) if blend else 0)
                use[i[pilots[i] == pilots[picks[j]]]] = False
            runs.append(within(bad[use], s[use], kinds[use]))
        print(f"  {name:28s}{np.mean(runs):.3f}  (20 random examples: {min(runs):.3f} to {max(runs):.3f})")


if __name__ == "__main__":
    main()
