"""Run one detector version on one fold: python src/compare_detectors.py MODULE_FILE FOLD OUT.

Every version gets the same training and test flights. AuraFlight results are saved too; no version trains on it.
"""
import importlib.util
import pickle
import sys
import warnings

import numpy as np
from sklearn.model_selection import GroupKFold

from aura import aura_flights
from evaluate_detect import FLIGHTS, extra
from evaluate_stitched import load, practice, synthetic
from synth import ordinary_turn


def main():
    warnings.filterwarnings("ignore")
    path, fold, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    spec = importlib.util.spec_from_file_location("version", path)
    version = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(version)
    clips, fillers, _ = load()
    pilots, rng = np.array([c[3] for c in clips]), np.random.default_rng(fold)
    a, b = list(GroupKFold(5).split(clips, groups=pilots))[fold]
    held = set(pilots[b])
    others, own = [f for f, p in fillers if p not in held], [f for f, p in fillers if p in held]
    train = practice([clips[i] for i in a] + synthetic(rng, 60) + extra(rng, 100), others + [ordinary_turn(rng) for _ in range(2 * len(others))], rng, FLIGHTS)
    test = practice([clips[i] for i in b] + synthetic(rng, 8), own + [ordinary_turn(rng) for _ in own], rng)
    s = version.Detector().fit(train, np.random.default_rng(0))
    print("fitted", flush=True)
    result = {"stitched": [(f, t, s.predict(f)) for f, t in test], "aura": [(n, t, s.predict(f)) for n, f, t in aura_flights()]}
    with open(out, "wb") as h:
        pickle.dump(result, h)


if __name__ == "__main__":
    main()
