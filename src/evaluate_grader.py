"""How well do the graders separate Porto's Good and Bad clips, for unseen pilots and for imprecise start/stop times?"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from evaluate_grades import within
from flight import HZ, is_moving, load_porto, porto_files
from grade import SHAPE, grade
from grader import describe, distances, score
from stitch import active


def load():
    rows = []
    for path, maneuver, pilot, mark in porto_files():
        if maneuver in SHAPE:
            f = load_porto(path)
            if is_moving(f) and (span := active(f, maneuver)):
                rows.append((f, span, maneuver, pilot, mark == "Bad"))
    f, spans, kinds, pilots, bad = zip(*rows)
    return f, spans, np.array(kinds), np.array(pilots), np.array(bad)


def cut(f, span, shift=(0, 0)):
    a = int(np.clip(span[0] + shift[0], 0, len(f) - 10))
    return f.iloc[a:int(np.clip(span[1] + shift[1], a + 10, len(f)))].reset_index(drop=True)


def interval(bad, kinds, pilots, a, b=None):
    rng, groups, boot = np.random.default_rng(0), [np.flatnonzero(pilots == k) for k in np.unique(pilots)], []
    for _ in range(1000):
        i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
        boot.append(within(bad[i], a[i], kinds[i]) - (within(bad[i], b[i], kinds[i]) if b is not None else 0))
    return "%.3f to %.3f" % tuple(np.percentile(boot, [2.5, 97.5]))


def main():
    warnings.filterwarnings("ignore")
    flights, spans, kinds, pilots, bad = load()
    clean = [cut(f, s) for f, s in zip(flights, spans)]
    c, x, shape = describe(clean, kinds)
    d = distances(shape, kinds, shape, kinds)
    folds = list(GroupKFold(5).split(kinds, groups=pilots))
    known = pd.concat([score(c, x, kinds, pilots, bad, d, a, b) for a, b in folds]).sort_index()
    known.insert(0, "guessed tolerances", [grade(f, k)["deviation"] for f, k in zip(clean, kinds)])
    print(f"{len(kinds)} clips, {bad.sum()} Bad, {len(np.unique(pilots))} pilots; within-maneuver AUC, unseen pilots")
    for n in known:
        s = known[n].to_numpy()
        print(f"  {n:28s}{within(bad, s, kinds):.3f}  ({interval(bad, kinds, pilots, s)})")
    new, old = known["new trained"].to_numpy(), known["previous trained"].to_numpy()
    print(f"  new minus previous: {within(bad, new, kinds) - within(bad, old, kinds):+.3f} ({interval(bad, kinds, pilots, new, old)})")
    print("\nper maneuver\n", pd.DataFrame({k: {n: roc_auc_score(bad[kinds == k], known[n][kinds == k]) for n in known} for k in np.unique(kinds)}).T.round(2).to_string())

    fresh = []
    for k in np.unique(kinds):
        for a, b in folds:
            t = b[kinds[b] == k]
            if len(t):
                fresh.append(score(c, x, kinds, pilots, bad, d, a[kinds[a] != k], t))
    fresh = pd.concat(fresh).sort_index()
    print("\nmaneuver never seen in training either")
    for n in ("trained on procedure only", "previous trained", "new trained"):
        s = fresh[n].to_numpy()
        print(f"  {n:28s}{within(bad, s, kinds):.3f}  ({interval(bad, kinds, pilots, s)})")

    print("\nstart and stop times off by a random amount, trained on clean clips")
    rng = np.random.default_rng(1)
    for sd in (0.6, 2.0):
        moved = [cut(f, s, rng.normal(0, sd * HZ, 2).round()) for f, s in zip(flights, spans)]
        c2, x2, shape2 = describe(moved, kinds)
        n = len(kinds)
        d2 = np.full((2 * n, 2 * n), np.inf)
        d2[:n, :n], d2[n:, :n] = d, distances(shape2, kinds, shape, kinds)
        joined = [pd.concat(p, ignore_index=True) for p in ((c, c2), (x, x2))]
        off = pd.concat([score(*joined, np.tile(kinds, 2), np.tile(pilots, 2), np.tile(bad, 2), d2, a, b + n) for a, b in folds]).sort_index()
        print(f"  spread {sd} s  " + "  ".join(f"{m} {within(bad, off[m].to_numpy(), kinds):.3f}" for m in off))

    letters = np.empty(len(kinds), object)
    for _, b in folds:
        others = np.setdiff1d(np.arange(len(kinds)), b)
        limits = np.quantile(new[others][~bad[others]], [0.25, 0.75, 0.95])
        letters[b] = np.array(list("EGFU"))[np.searchsorted(limits, new[b])]
    t = pd.crosstab(letters, np.where(bad, "Bad", "Good")).reindex(list("EGFU"))
    t["share Bad"] = (t.Bad / t.sum(axis=1)).round(2)
    print("\nletters cut at the 25th, 75th and 95th percentile of other pilots' Good clips\n", t.to_string())
    known.assign(maneuver=kinds, pilot=pilots, bad=bad, letter=letters).to_csv("data/porto_grades.csv", index=False)


if __name__ == "__main__":
    main()
