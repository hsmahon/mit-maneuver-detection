"""Compare label sources on Porto, always scoring pilots the model has not seen."""
import sys

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict

from flight import facts, is_moving, load_porto, porto_files
from rules import label


def model():
    return ExtraTreesClassifier(500, class_weight="balanced", random_state=0, n_jobs=2)


def main():
    rows, skipped = [], []
    for path, maneuver, pilot, grade in porto_files():
        f = load_porto(path)
        if is_moving(f):
            rows.append({"maneuver": maneuver, "pilot": pilot, "grade": grade, **facts(f)})
        else:
            skipped.append(path.name)
    d = pd.DataFrame(rows)
    X, y, pilots = d.drop(columns=["maneuver", "pilot", "grade"]), d.maneuver, d.pilot
    folds = GroupKFold(5)
    ruled = X.apply(label, axis=1)
    predictions = {
        "rules, no labels": ruled,
        "model taught by rules, no labels": pd.Series(cross_val_predict(model(), X, ruled, groups=pilots, cv=folds)),
        "model taught by Porto labels": pd.Series(cross_val_predict(model(), X, y, groups=pilots, cv=folds)),
    }
    print(f"{len(d)} recordings, {pilots.nunique()} pilots, {len(skipped)} skipped as motionless")
    print("majority-class accuracy", round(y.value_counts(normalize=True).iloc[0], 3))
    for name, p in predictions.items():
        good = d.grade == "Good"
        print(f"{name:34s} accuracy {accuracy_score(y, p):.3f}  macro-F1 {f1_score(y, p, average='macro'):.3f}"
              f"  Good-only {accuracy_score(y[good], p[good]):.3f}  Bad-only {accuracy_score(y[~good], p[~good]):.3f}")
    if "-v" in sys.argv:
        names = sorted(y.unique())
        for name, p in predictions.items():
            print(f"\n{name}\n{classification_report(y, p, zero_division=0)}")
            print(pd.DataFrame(confusion_matrix(y, p, labels=names), names, [n[:6] for n in names]))


if __name__ == "__main__":
    main()
