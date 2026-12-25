"""Do synthetic maneuvers teach a model to recognise real ones?"""
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import GroupKFold

from aura import aura_flights
from evaluate_porto import model
from evaluate_stitched import load
from flight import HZ, facts
from rules import label
from synth import NEW, SHARED, generate


def table(flights):
    return pd.DataFrame([facts(f) for f in flights])


def main():
    warnings.filterwarnings("ignore", message="Gimbal lock")
    rng = np.random.default_rng(0)
    clips, _, _ = load()
    real = table([f.iloc[a:b].reset_index(drop=True) for f, _, (a, b), _ in clips])
    y, pilots = np.array([c[1] for c in clips]), np.array([c[3] for c in clips])
    fake = {m: table([generate(m, rng) for _ in range(300)]) for m in SHARED + NEW}
    chandelles = table([f.iloc[int(a * HZ):int(b * HZ)] for _, f, s in aura_flights() for a, b, m in s if m == "CHANDELLE"])

    shared = np.isin(y, SHARED)
    m = model().fit(pd.concat([fake[k] for k in SHARED]), np.repeat(SHARED, 300))
    p = m.predict(real[shared])
    print(f"six maneuvers both have, {shared.sum()} real clips")
    print(f"  rules                       {accuracy_score(y[shared], real[shared].apply(label, axis=1)):.3f}")
    print(f"  trained on synthetic only   {accuracy_score(y[shared], p):.3f}")
    r = classification_report(y[shared], p, output_dict=True, zero_division=0)
    print("   ", {k: f"recall {r[k]['recall']:.2f} precision {r[k]['precision']:.2f}" for k in SHARED})

    new = pd.concat([fake[k] for k in NEW])
    before, after, taken = np.empty(len(y), object), np.empty(len(y), object), []
    for train, test in GroupKFold(5).split(real, groups=pilots):
        before[test] = model().fit(real.iloc[train], y[train]).predict(real.iloc[test])
        both = model().fit(pd.concat([real.iloc[train], new]), np.r_[y[train], np.repeat(NEW, 300)])
        after[test] = both.predict(real.iloc[test])
    print(f"\nall {len(y)} Porto clips, unseen pilots: {accuracy_score(y, before):.3f} before adding the new maneuvers, {accuracy_score(y, after):.3f} after")
    print("  real clips wrongly given a new name:", dict(pd.Series(after)[np.isin(after, NEW)].value_counts()))
    both = model().fit(pd.concat([real, new]), np.r_[y, np.repeat(NEW, 300)])
    print("  AuraFlight's 20 real chandelles called:", dict(pd.Series(both.predict(chandelles)).value_counts()))
    fresh = {k: (both.predict(table([generate(k, rng) for _ in range(100)])) == k).mean() for k in NEW}
    print("  fresh synthetic, same generator:", fresh)


if __name__ == "__main__":
    main()
