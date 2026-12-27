"""Does the decision model add anything to rules or a trained model? Scored on unseen pilots."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, cross_val_predict

from decide import CACHE, DEFINITIONS, SHOTS, cached_answer, porto_recordings, read_cache, requests_for
from evaluate_porto import model
from flight import facts, is_moving, load_porto, porto_files
from rules import label

AEROBATIC = ("CanopyRoll", "CubanEight", "HalfCubanEight", "Hammerhead", "Immelmann", "Roll", "Split-S", "Tailslide")


def compare_shots(shot_counts):
    recordings = porto_recordings()
    if not recordings:
        raise ValueError("no moving Porto recordings; populate data/porto with src/fetch_porto.py")
    names = np.array(sorted(DEFINITIONS))
    y = np.array([r.maneuver for r in recordings])
    good = np.array([r.grade == "Good" for r in recordings])
    correct = []
    for shots in shot_counts:
        cache = read_cache(shots)
        predictions = {}
        for r, body in requests_for(recordings, shots):
            row = cached_answer(cache, r, body, shots)
            if row is None:
                raise ValueError(f"missing or stale {shots}-shot answer for {r.file}; run src/decide.py --shots {shots}")
            probabilities = row["probabilities"]
            scores = [probabilities.get(n, 0) for n in names]
            predictions[r.file] = names[np.argmax(scores)] if any(scores) else None
        correct.append(np.array([predictions[r.file] for r in recordings]) == y)

    print("| Accuracy | Recordings | " + " | ".join(f"{shots}-shot" for shots in shot_counts) + " |")
    print("| --- | ---: |" + " ---: |" * len(shot_counts))
    groups = [("All", np.ones(len(y), bool)), ("Aerobatic", np.isin(y, AEROBATIC)), ("Good", good), ("Bad", ~good)]
    for name, mask in groups + [(n, y == n) for n in names]:
        values = " | ".join(f"{100 * result[mask].mean():.1f}%" if mask.any() else "—" for result in correct)
        print(f"| {name} | {mask.sum()} | {values} |")


def evaluate_baseline():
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
    aerobatic = np.isin(y, AEROBATIC)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shots", type=int, nargs="+", choices=SHOTS, help="compare standalone decision accuracy for these variants")
    args = parser.parse_args()
    if args.shots is None:
        evaluate_baseline()
    else:
        try:
            compare_shots(args.shots)
        except ValueError as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
