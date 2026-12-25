"""Do procedure scores separate the clips Porto's author marked Good from those marked Bad?"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from evaluate_porto import model
from flight import facts, is_moving, load_porto, porto_files
from grade import SHAPE, grade
from stitch import active


def within(bad, score, kind):
    """Chance a Bad clip scores worse than a Good one of the same maneuver, weighted by pairs."""
    total = weight = 0
    for k in np.unique(kind):
        m = kind == k
        pairs = bad[m].sum() * (~bad[m]).sum()
        if pairs:
            total, weight = total + pairs * roc_auc_score(bad[m], score[m]), weight + pairs
    return total / weight


def main():
    warnings.filterwarnings("ignore")
    rows, criteria, features = [], [], []
    for path, maneuver, pilot, mark in porto_files():
        if maneuver not in SHAPE:
            continue
        f = load_porto(path)
        if not is_moving(f) or not (span := active(f, maneuver)):
            continue
        f = f.iloc[span[0]:span[1]].reset_index(drop=True)
        g = grade(f, maneuver)
        rows.append((path.name, maneuver, pilot, mark == "Bad", g["deviation"], g["letter"], g["peak_g"]))
        criteria.append(g["criteria"])
        features.append(facts(f))
    d = pd.DataFrame(rows, columns=["file", "maneuver", "pilot", "bad", "deviation", "letter", "peak_g"])
    c, x = pd.DataFrame(criteria), pd.DataFrame(features)
    bad, kind, pilots = d.bad.to_numpy(), d.maneuver.to_numpy(), d.pilot.to_numpy()
    folds = GroupKFold(5)
    shape = cross_val_predict(model(), x, kind, groups=pilots, cv=folds, method="predict_proba")
    unlike = 1 - shape[np.arange(len(d)), np.searchsorted(np.unique(kind), kind)]
    learner = ExtraTreesClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=2)
    inputs = pd.concat([c.fillna(-1), x, pd.get_dummies(d.maneuver)], axis=1).astype(float)
    learned = cross_val_predict(learner, inputs, bad, groups=pilots, cv=folds, method="predict_proba")[:, 1]
    scores = {"procedure deviation, no grades used": d.deviation.to_numpy(), "does not look like the maneuver": unlike,
              "trained on Good/Bad": learned}

    print(f"{len(d)} clips, {bad.sum()} marked Bad, {len(np.unique(pilots))} pilots. 0.5 is guessing, 1.0 is perfect.")
    rng, groups = np.random.default_rng(0), [np.flatnonzero(pilots == k) for k in np.unique(pilots)]
    for name, s in scores.items():
        boot = []
        for _ in range(1000):
            i = np.concatenate([groups[j] for j in rng.integers(len(groups), size=len(groups))])
            boot.append(within(bad[i], s[i], kind[i]))
        print(f"{name:38s} {within(bad, s, kind):.2f} (95% {np.percentile(boot, 2.5):.2f} to {np.percentile(boot, 97.5):.2f})")
    print(f"\n{'':16s} good  bad  " + "  ".join(f"{n[:22]:22s}" for n in scores))
    for k in np.unique(kind):
        m = kind == k
        print(f"{k:16s}{(~bad[m]).sum():5d}{bad[m].sum():5d}  " + "  ".join(f"{roc_auc_score(bad[m], s[m]):<22.2f}" for s in scores.values()))
    print("\nprovisional letters:\n", pd.crosstab(d.letter, d.bad.map({True: "Bad", False: "Good"})).to_string())
    print("\nmedian deviation in tolerances, Good vs Bad:")
    print(c.groupby(bad).median().T.set_axis(["Good", "Bad"], axis=1).round(2).to_string())
    print("peak g quantiles", d.peak_g.quantile([.5, .9, .99]).round(1).tolist())


if __name__ == "__main__":
    main()
