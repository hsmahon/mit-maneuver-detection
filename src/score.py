"""Score one maneuver without any grades: distance from synthetic examples of its published procedure.

Letters are provisional: they rank a flight against other ungraded flights of the same maneuver, and are
not instructor grades. A maneuver without at least 20 such flights gets a distance but no letter.
"""
import warnings

import numpy as np

from grade import TOLERANCE, measure
from grader import nearest, profile, rank, warp
from stitch import active
from synth import NEW, SHARED, generate

CUTS = [0.25, 0.70, 0.90]


def shape(f):
    """The profile without airspeed: synthetic speeds have no aerodynamics behind them."""
    return profile(f)[:, :-1]


class Scorer:
    def __init__(self, maneuvers=(*SHARED, *NEW), count=200, seed=0):
        rng, self.examples, self.scale = np.random.default_rng(seed), {}, {}
        for k in maneuvers:
            made = []
            while len(made) < count:
                f = generate(k, rng)
                if span := active(f, k):
                    made.append(shape(f.iloc[span[0]:span[1]].reset_index(drop=True)))
            self.examples[k] = np.array(made)
            fresh = np.array([warp(p, self.examples[k]) for p in made[:50]])
            fresh[np.arange(50), np.arange(50)] = np.inf
            self.scale[k] = np.median(nearest(fresh))
        self.limits = {}

    def distance(self, f, maneuver):
        """1 is as close as synthetic examples are to each other; higher is worse."""
        return nearest(warp(shape(f), self.examples[maneuver])[None])[0] / self.scale[maneuver]

    def calibrate(self, distances, maneuvers):
        for k in np.unique(maneuvers):
            if (maneuvers == k).sum() >= 20:
                self.limits[k] = np.quantile(distances[maneuvers == k], CUTS)
        return self

    def __call__(self, f, maneuver):
        """f holds only the maneuver, in the MIT schema."""
        d = self.distance(f, maneuver)
        off = {k: v for k, v in measure(f, maneuver).items() if v > TOLERANCE[k]}
        worst = sorted(off, key=lambda k: -off[k] / TOLERANCE[k])[:3]
        letter = "EGFU"[np.searchsorted(self.limits[maneuver], d)] + "?" if maneuver in self.limits else None
        return {"maneuver": str(maneuver), "letter": letter, "distance": round(float(d), 2),
                "outside our guessed tolerances": {k: round(float(off[k]), 1) for k in worst}}


def main():
    import pandas as pd
    from evaluate_grader import cut, interval, load
    from evaluate_grades import within
    warnings.filterwarnings("ignore")
    flights, spans, kinds, pilots, bad = load()
    known = pd.read_csv("data/porto_grades.csv")
    assert (known.maneuver == kinds).all() and (known.bad == bad).all()
    keep = np.flatnonzero(np.isin(kinds, SHARED))
    clean = [cut(flights[i], spans[i]) for i in keep]
    kinds, pilots, bad, known = kinds[keep], pilots[keep], bad[keep], known.iloc[keep]
    s = Scorer()
    d = np.array([s.distance(f, k) for f, k in zip(clean, kinds)])
    print(f"same {len(d)} clips, {bad.sum()} Bad, within-maneuver AUC")
    print(f"  {'distance to synthetic':28s}{within(bad, d, kinds):.3f}  ({interval(bad, kinds, pilots, d)})")
    for n in ("guessed tolerances", "distance to good examples", "previous trained", "new trained"):
        v = known[n].to_numpy()
        print(f"  {n:28s}{within(bad, v, kinds):.3f}  synthetic minus this {interval(bad, kinds, pilots, d, v)}")
    print("  per maneuver", {k: round(within(bad[kinds == k], d[kinds == k], kinds[kinds == k]), 2) for k in SHARED})
    for seed in (1, 2):
        t = Scorer(SHARED, seed=seed)
        print(f"  other random examples, seed {seed}: {within(bad, np.array([t.distance(f, k) for f, k in zip(clean, kinds)]), kinds):.3f}")
    letters = np.empty(len(d), object)
    for k in SHARED:
        for p in np.unique(pilots):
            m = (kinds == k) & (pilots == p)
            limits = np.quantile(d[(kinds == k) & (pilots != p)], CUTS)
            letters[m] = np.array(list("EGFU"))[np.searchsorted(limits, d[m])]
    t = pd.crosstab(letters, np.where(bad, "Bad", "Good")).reindex(list("EGFU"))
    t["share Bad"] = (t.Bad / t.sum(axis=1)).round(2)
    print("\nletters, cutoffs from ungraded clips of the same maneuver by other pilots\n", t.to_string())
    print("\nby maneuver, share of Good clips given E/G/F/U")
    print(pd.crosstab(kinds[~bad], letters[~bad], normalize="index").round(2).to_string())
    s.calibrate(d, kinds)
    rng = np.random.default_rng(9)
    print("\nexamples")
    for i in rng.choice(len(d), 4, replace=False):
        print("  marked", "Bad " if bad[i] else "Good", s(clean[i], kinds[i]))
    for k in NEW:
        f = generate(k, rng)
        a, b = active(f, k)
        print("  synthetic", s(f.iloc[a:b].reset_index(drop=True), k))


if __name__ == "__main__":
    main()
