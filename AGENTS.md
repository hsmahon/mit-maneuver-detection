# Maneuver ID

- Run anything with `uv run --frozen python src/<file>.py`. Tests: `src/test_flight.py`, `src/test_mit.py`.
- Label flights: `src/label.py FILES --out DIR` (JSON, HTML viewer, summary.csv). It needs `data/detector.pkl`, made by `src/evaluate_detect.py --fit` (about 10 min).
- `label.py` also needs `data/clusters.pkl`, made by `src/cluster.py --fit`. Groups follow MIT's catalog in `src/catalog.py` (18 maneuvers plus None), with centres held at each maneuver's examples; do not invent other groups. They are a second opinion and do not change labels. Test with `src/cluster.py --catalog`.
- Full check: `src/compare_detectors.py src/detect.py FOLD OUT.pkl` for folds 0-4 (about 15 min each), then `src/evaluate_end_to_end.py OUTS`. Also `src/score.py` and `src/upsets.py`.
- This laptop has 8 GB. Run training as `systemd-run --user --scope -q -p MemoryMax=4500M -p MemorySwapMax=2G uv run ...`, one at a time, or the desktop gets killed.
- Changing `src/detect.py` classes needs a refit with `--fit`; rules in `finish`, `circles` and `combine` do not.
- No hand labelling. Decision models are optional voters and do not set times or grades. 3D plots are for people, not model input.
- Good/bad sorties (task 1): `src/sorties.py FILES --out CSV`, checked by `src/evaluate_sorties.py` (`--final` for the held-out half). Choose limits on the half without `--final` only. `src/evaluate_pictures.py` (20 min) checks the distance limit against MIT's published pictures in `data/mit/starter`; its held-out half has been used, so do not tune on it.
- AuraFlight: even-numbered runs are the held-out check for the detector; do not tune on them.
- MIT data goes in `data/mit/` and must never be committed. Letters are relative ranks, not instructor grades.
