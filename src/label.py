"""Label sorties: python src/label.py data/mit/Sorted_v2/good/*.tsv --out data/labels

Writes one JSON and one HTML viewer per flight, and summary.csv for all of them. Letters rank each maneuver
against the others in the same run, so label a whole set together.
"""
import argparse
import json
import pickle
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from catalog import challenge
from cluster import GROUPS
from detect import finish
from evaluate_detect import MODEL
from flight import HZ
from grade import SHAPE, TOLERANCE, grade, measure
from mit import conventions, pieces, read
from phases import phases
from score import Scorer
from upsets import combine
from viewer import write_viewer

TITLES = {"SteepCurve": "Steep Turn", "CanopyRoll": "Barrel Roll", "Roll": "Aileron Roll", "HalfCubanEight": "Half Cuban Eight",
          "CubanEight": "Cuban Eight", "LazyEight": "Lazy Eight"}


def stem(name):
    return name.removesuffix(".tsv").removesuffix(".csv")


def segments(f, detector):
    """Maneuvers, stalls and spins in one continuous piece."""
    return combine(f, finish(f, detector.predict(f)))


def label(path, detector, scorer, groups):
    f, notes = conventions(read(path))
    parts, removed = pieces(f)
    labels = []
    for part in parts:
        t0 = part.time.iloc[0]
        for a, b, name, confidence, core in segments(part, detector):
            g = part.iloc[int(a * HZ):int(b * HZ) + 1].reset_index(drop=True)
            score = None
            group, far, _ = (x[0] for x in groups([part.iloc[int(a * HZ):int(core * HZ) + 1].reset_index(drop=True)]))
            if name in SHAPE:
                h = part.iloc[int(a * HZ):int(core * HZ) + 1].reset_index(drop=True)
                off = {k: v for k, v in measure(h, name).items() if v > TOLERANCE[k]}
                worst = sorted(off, key=lambda k: -off[k] / TOLERANCE[k])[:3]
                distance = scorer.distance(h, name) if name in scorer.examples else grade(h, name)["deviation"] if name == "SteepCurve" else None
                score = {"distance": None if distance is None else round(float(distance), 3),
                         "letter": None, "notes": {k: round(float(off[k]), 1) for k in worst}}
            labels.append({"label": TITLES.get(name, name), "start": round(float(t0 + a), 1), "stop": round(float(t0 + b), 1),
                           "confidence": round(confidence, 2), "kind": name, "score": score,
                           "challenge_label": challenge(name), "group": group, "unfamiliar": bool(far > 1),
                           "sub_labels": [{"label": m, "start": round(float(t0 + a + c), 1), "stop": round(float(t0 + min(a + d, b)), 1)}
                                          for c, d, m in phases(g)]})
    flight = pd.concat(parts, ignore_index=True) if parts else None
    return flight, {"file": Path(path).name, "notes": notes, "removed": removed, "maneuvers": labels}


def main():
    warnings.filterwarnings("ignore")
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("files", nargs="+", type=Path)
    ask.add_argument("--out", type=Path, default=Path("data/labels"))
    ask.add_argument("--no-viewer", action="store_true")
    parser, ask = ask, ask.parse_args()
    if shared := [n for n, count in Counter(stem(p.name) for p in ask.files).items() if count > 1]:
        parser.error(f"these files would overwrite each other's results, rename them or label them separately: {', '.join(shared)}")
    ask.out.mkdir(parents=True, exist_ok=True)
    detector, scorer, done, failed = pickle.loads(MODEL.read_bytes()), Scorer(), [], []
    groups = pickle.loads(GROUPS.read_bytes())
    for path in ask.files:
        try:
            done.append(label(path, detector, scorer, groups))
        except (ValueError, pd.errors.ParserError) as e:
            failed.append({"file": path.name, "error": str(e)})
    scored = [m for _, r in done for m in r["maneuvers"] if m["score"] and m["score"]["distance"] is not None]
    if scored:
        scorer.calibrate(np.array([m["score"]["distance"] for m in scored]), np.array([m["kind"] for m in scored]))
    for m in scored:
        if m["kind"] in scorer.limits:
            m["score"]["letter"] = "EGFU"[np.searchsorted(scorer.limits[m["kind"]], m["score"]["distance"])]
    rows = []
    for flight, r in done:
        name = stem(r["file"])
        for m in r["maneuvers"]:
            m.pop("kind")
            s = m["score"] or {}
            rows.append({"file": r["file"], **{k: m[k] for k in ("label", "start", "stop", "confidence")},
                         "distance": s.get("distance"), "letter": s.get("letter"),
                         **{k: m[k] for k in ("challenge_label", "group", "unfamiliar")}})
        (ask.out / f"{name}.json").write_text(json.dumps(r, indent=1))
        if flight is not None and not ask.no_viewer:
            write_viewer(flight, r["maneuvers"], ask.out / f"{name}.html", title=name)
    pd.DataFrame(rows, columns=["file", "label", "start", "stop", "confidence", "distance", "letter", "challenge_label", "group", "unfamiliar"]).to_csv(ask.out / "summary.csv", index=False)
    pd.DataFrame(failed, columns=["file", "error"]).to_csv(ask.out / "failed.csv", index=False)
    print(f"{len(done)} flights, {len(rows)} maneuvers, {len(failed)} files failed; see {ask.out}/summary.csv")


if __name__ == "__main__":
    main()
