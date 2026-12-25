"""Grade a maneuver against its procedure, against well-flown examples, and against known Good/Bad marks."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold

from evaluate_porto import model
from flight import HZ, body_rotation, facts
from grade import SHAPE, TOLERANCE, measure, peak_g

POINTS, NEAR = 40, 5
MIRROR = np.array([1, -1, 1, 1, -1, -1, 1, -1, 1, 1])


def profile(f):
    """The maneuver's shape over time, independent of compass heading and total duration."""
    attitude = Rotation.from_euler("ZYX", f[["heading", "pitch", "roll"]].to_numpy(), degrees=True)
    up = attitude.inv().apply([0, 0, -1])
    nose = (Rotation.from_euler("Z", -f.heading.iloc[0], degrees=True) * attitude).apply([1, 0, 0])[:, :2]
    rates = np.vstack([body_rotation(f), np.zeros(3)]) * HZ / [60, 25, 15]
    speed = np.sqrt(f.vx**2 + f.vy**2 + f.vz**2).to_numpy()
    height = (f.zUp - f.zUp.iloc[0]).to_numpy() / 150
    x = np.column_stack([up, nose, rates, height, (speed - speed[0]) / 30])
    at = np.linspace(0, len(x) - 1, POINTS)
    return np.column_stack([np.interp(at, np.arange(len(x)), c) for c in x.T])


def warp(query, refs, band=8):
    """Time-warped distance from one profile to many, flown to either side."""
    best = np.full(len(refs), np.inf)
    for q in (query, query * MIRROR[:query.shape[1]]):
        cost = np.sqrt(((refs[:, None] - q[None, :, None]) ** 2).sum(-1))
        total = np.full((len(refs), POINTS + 1, POINTS + 1), np.inf)
        total[:, 0, 0] = 0
        for i in range(POINTS):
            for j in range(max(0, i - band), min(POINTS, i + band + 1)):
                total[:, i + 1, j + 1] = cost[:, i, j] + np.minimum(np.minimum(total[:, i, j], total[:, i, j + 1]), total[:, i + 1, j])
        best = np.minimum(best, total[:, -1, -1] / POINTS)
    return best


def describe(flights, kinds):
    """Everything about each clip that needs no grades."""
    criteria = pd.DataFrame([measure(f, k) for f, k in zip(flights, kinds)])
    motion = pd.DataFrame([{**facts(f), "peak_g": peak_g(f)} for f in flights])
    return criteria, motion, np.array([profile(f) for f in flights])


def distances(a, kinds_a, b, kinds_b):
    out = np.full((len(a), len(b)), np.inf)
    for k in np.unique(kinds_a):
        i, j = np.flatnonzero(kinds_a == k), np.flatnonzero(kinds_b == k)
        for n in i if len(j) else ():
            out[n, j] = warp(a[n], b[j])
    return out


def rank(value, reference):
    """Share of the reference that did better than this."""
    reference = np.sort(reference[~np.isnan(reference)])
    if not len(reference):
        return np.full(len(value), 0.5)
    return np.where(np.isnan(value), np.nan, np.searchsorted(reference, value) / len(reference))


def nearest(d, count=NEAR):
    d = np.sort(np.where(np.isfinite(d), d, np.nan), axis=1)[:, :count]
    return np.nanmean(d, axis=1) if d.shape[1] else np.full(len(d), np.nan)


def evidence(c, x, kinds, pilots, bad, d, ref, rows):
    """Compare rows with reference clips flown by other pilots."""
    ranks = pd.DataFrame(np.nan, index=range(len(rows)), columns=c.columns)
    good_gap, bad_gap = np.full(len(rows), np.nan), np.full(len(rows), np.nan)
    for p in np.unique(pilots[rows]):
        for k in np.unique(kinds[rows][pilots[rows] == p]):
            at = np.flatnonzero((pilots[rows] == p) & (kinds[rows] == k))
            pool = ref[(kinds[ref] == k) & (pilots[ref] != p)]
            good, poor = pool[~bad[pool]], pool[bad[pool]]
            for name in c.columns[c.iloc[rows[at]].notna().any()]:
                ranks.loc[at, name] = rank(c[name].to_numpy()[rows[at]], c[name].to_numpy()[good])
            if len(good) > 1:
                inside = d[np.ix_(good, good)] + np.where(np.eye(len(good), dtype=bool), np.inf, 0)
                scale = np.median(nearest(inside))
                good_gap[at] = nearest(d[np.ix_(rows[at], good)]) / scale
                if len(poor):
                    bad_gap[at] = nearest(d[np.ix_(rows[at], poor)], 2) / scale
    return ranks, good_gap, bad_gap


def shape_doubt(x, kinds, pilots, train, test):
    """How unlike its own maneuver a recogniser finds each clip; training rows are scored by held-out pilots."""
    def doubt(fit, rows):
        m = model().fit(x.iloc[fit], kinds[fit])
        p, names = m.predict_proba(x.iloc[rows]), list(m.classes_)
        return np.array([1 - p[i, names.index(k)] if k in names else np.nan for i, k in enumerate(kinds[rows])])
    own = np.empty(len(train))
    for a, b in GroupKFold(4).split(train, groups=pilots[train]):
        own[b] = doubt(train[a], train[b])
    return own, doubt(train, test)


def learner():
    return ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2)


def score(c, x, kinds, pilots, bad, d, train, test):
    """Every candidate score for the test clips; higher is worse. Only training pilots' marks are used."""
    own, new = shape_doubt(x, kinds, pilots, train, test)
    sides = []
    for rows, doubt in ((train, own), (test, new)):
        ranks, good_gap, bad_gap = evidence(c, x, kinds, pilots, bad, d, train, rows)
        ranks.columns = ["rank " + n for n in ranks]
        extra = pd.DataFrame({"typical rank": ranks.mean(axis=1), "worst rank": ranks.max(axis=1), "good gap": good_gap,
                              "bad gap": bad_gap, "nearer bad": good_gap / bad_gap, "doubt": doubt})
        base = pd.concat([c, x], axis=1).iloc[rows].reset_index(drop=True)
        base = pd.concat([base, pd.get_dummies(pd.Series(pd.Categorical(kinds[rows], sorted(SHAPE)))).astype(float)], axis=1)
        sides.append((base, extra, ranks))
    (base, extra, ranks), (base_t, extra_t, ranks_t) = sides
    y = bad[train]
    old = learner().fit(base.fillna(-1), y).predict_proba(base_t.fillna(-1))[:, 1]
    full = learner().fit(pd.concat([base, extra, ranks], axis=1).fillna(-1), y).predict_proba(
        pd.concat([base_t, extra_t, ranks_t], axis=1).fillna(-1))[:, 1]
    units = (c / pd.Series(TOLERANCE)).clip(upper=5)
    top = np.sort(units.fillna(0).to_numpy(), axis=1)[:, ::-1][:, :3]
    general = np.column_stack([units.fillna(-1), top, units.mean(axis=1), x["peak_g"]])
    procedure = learner().fit(general[train], y).predict_proba(general[test])[:, 1]
    return pd.DataFrame({"learned tolerances": extra_t["typical rank"].to_numpy(), "distance to good examples": extra_t["good gap"].to_numpy(),
                         "unlike the maneuver": extra_t["doubt"].to_numpy(), "trained on procedure only": procedure,
                         "previous trained": old, "new trained": full}, index=test)
