"""Does the decision model add anything to rules or a trained model? Scored on unseen pilots."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from decide import CACHE, DEFINITIONS
from evaluate_porto import model
from flight import facts, is_moving, load_porto, porto_files
from rules import label


def main():
    answers = {r["file"]: r["probabilities"] for r in map(json.loads, CACHE.open())}
    names = sorted(DEFINITIONS)
    rows = [{"file": p.name, "maneuver": m, "pilot": pilot, "grade": g, **facts(f)}
            for p, m, pilot, g in porto_files() if is_moving(f := load_porto(p))]
    d = pd.DataFrame(rows)
    y, pilots, good = d.maneuver.to_numpy(), d.pilot.to_numpy(), (d.grade == "Good").to_numpy()
    X = d.drop(columns=["file", "maneuver", "pilot", "grade"])
    ruled = X.apply(label, axis=1)
    asked = np.array([[answers[f].get(n, 0) for n in names] for f in d.file])
    folds = dict(groups=pilots, cv=GroupKFold(5), method="predict_proba")

    def probabilities(features, target):
        assert sorted(set(target)) == names
        return cross_val_predict(model(), features, target, **folds)

    taught, trained = probabilities(X, ruled), probabilities(X, y)
    stacked = probabilities(np.hstack([X, asked]), y)
    pick = lambda p: np.array(names)[p.argmax(1)]
    results = {
        "rules": ruled.to_numpy(), "decision model": pick(asked),
        "taught by rules": pick(taught), "taught by rules + decision": pick(taught + asked),
        "trained on Porto": pick(trained), "trained + decision (average)": pick(trained + asked),
        "trained + decision (as features)": pick(stacked),
    }
    aerobatic = np.isin(y, ["CanopyRoll", "CubanEight", "HalfCubanEight", "Hammerhead", "Immelmann", "Roll", "Split-S", "Tailslide"])
    print(f"{'':34s}  all  aero  good   bad")
    for name, p in results.items():
        print(f"{name:34s}" + "".join(f"{100 * (p == y)[m].mean():6.1f}" for m in (np.ones(len(y), bool), aerobatic, good, ~good)))

    rng, groups = np.random.default_rng(0), [np.flatnonzero(pilots == k) for k in np.unique(pilots)]
    for new, old in [("taught by rules + decision", "taught by rules"), ("trained + decision (average)", "trained on Porto"),
                     ("trained + decision (as features)", "trained on Porto")]:
        gain = (results[new] == y).astype(float) - (results[old] == y)
        boot = [gain[np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])].mean() for _ in range(4000)]
        low, high = np.percentile(boot, [2.5, 97.5])
        print(f"{new} vs {old}: {100 * gain.mean():+.1f} points (95% {100 * low:+.1f} to {100 * high:+.1f})")

    sure = asked.max(1)
    right = results["decision model"] == y
    for low, high in [(0, .5), (.5, .8), (.8, .95), (.95, 1.01)]:
        m = (sure >= low) & (sure < high)
        print(f"decision model confidence {low:.2f}-{min(high, 1):.2f}: {m.sum():4d} recordings, {100 * right[m].mean():.0f}% right")
    agree = results["decision model"] == results["rules"]
    print(f"decision model and rules agree on {100 * agree.mean():.0f}%: {100 * right[agree].mean():.1f}% right; "
          f"when they differ: rules {100 * (results['rules'] == y)[~agree].mean():.0f}%, decision model {100 * right[~agree].mean():.0f}%")
    print(pd.crosstab(y, results["decision model"]).to_string())


if __name__ == "__main__":
    main()
