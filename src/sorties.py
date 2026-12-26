"""Challenge task 1, sort good sorties from bad: python src/sorties.py data/mit/Sorted_v2/*/*.tsv --out data/sorted.csv

MIT calls a sortie bad if it has straight lines, jumps, or maneuvers that break physical laws. In its published labels
nearly all bad sorties barely move, and long straight flights are called good (evaluate_pictures.py), so straight or
short flying is only noted. Each check has a fixed limit, so every verdict comes with its reason and nothing is trained. If the files sit in folders named good and
bad, the verdicts are also scored against them.
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from flight import HZ, body_rotation
from mit import conventions, pieces, read

G = 9.81
# The T-6 is limited to about 160 m/s and 7 g; the room above that is for logging noise.
LIMITS = {"speed (m/s)": 200, "acceleration (g)": 10, "force not from the wings (g)": 5, "rotation (deg/s)": 300,
          "flying sideways (% of time)": 35, "position off from velocity (m)": 100, "breaks in the path": 0.5}
LEAST = {"distance covered (m)": 60}
NOTED = {"turning (% of time)": 5, "flight (s)": 100}


def smooth(x):
    return np.column_stack([np.convolve(c, np.ones(HZ) / HZ, "valid") for c in x.T])


def evidence(f):
    """What each check measures, from a flight in the MIT schema at any rate."""
    parts, removed = pieces(f)
    out = {"breaks in the path": removed["teleports"] + removed["time gaps"], "distance covered (m)": np.ptp(f[["xEast", "yNorth"]].to_numpy(), axis=0).max(),
           "flight (s)": sum((np.linalg.norm(p[["vx", "vy", "vz"]], axis=1) > 30).sum() for p in parts) / HZ}
    if removed["time gaps"]:  # already bad, and nothing can be measured across a gap
        return out
    grid = np.arange(f.time.iloc[0], f.time.iloc[-1], 1 / HZ)
    at = lambda c, x: np.interp(grid, f.time, x[c])
    v, p = (np.column_stack([at(c, f) for c in names]) for names in (["vx", "vy", "vz"], ["xEast", "yNorth", "zUp"]))
    if len(grid) < 12 * HZ:
        return out
    angles = np.degrees([np.interp(grid, f.time, np.unwrap(np.radians(f[c]))) for c in ("heading", "pitch", "roll")]).T
    speed, spin = np.linalg.norm(v, axis=1), body_rotation(pd.DataFrame(angles, columns=["heading", "pitch", "roll"])) * HZ
    attitude = Rotation.from_euler("ZYX", angles, degrees=True)
    nose, wing = (attitude.apply(x)[:, [1, 0, 2]] * [1, 1, -1] for x in ([1, 0, 0], [0, 1, 0]))
    fast, steady = speed > 30, smooth(v)
    turning = np.linalg.norm(smooth(spin), axis=1)
    push = np.gradient(smooth(v), 1 / HZ, axis=0) / G + [0, 0, 1]
    held = np.hypot(*((smooth(x) * push).sum(axis=1) for x in (nose, wing)))
    moved, flown = p[10 * HZ:] - p[:-10 * HZ], np.cumsum((v[1:] + v[:-1]) / 2, axis=0) / HZ
    flown = np.vstack([np.zeros(3), flown])
    out |= {"speed (m/s)": np.linalg.norm(steady, axis=1).max(),
            "acceleration (g)": np.linalg.norm(np.diff(steady, axis=0), axis=1).max() * HZ / G,
            "force not from the wings (g)": smooth(held[:, None]).max(),
            "rotation (deg/s)": turning.max(),
            "position off from velocity (m)": np.linalg.norm(moved - (flown[10 * HZ:] - flown[:-10 * HZ]), axis=1).max()}
    if fast.any():
        out["flying sideways (% of time)"] = 100 * ((nose * v).sum(axis=1)[fast] < 0.5 * speed[fast]).mean()
        out["turning (% of time)"] = 100 * (turning[fast[HZ // 2:][:len(turning)]] > 2).mean()
    return out


def judge(found):
    """Suspicion, over 1 is bad, and the reasons, worst first."""
    ratio = {k: found[k] / v for k, v in LIMITS.items() if k in found} | {k: v / max(found[k], 0.01) for k, v in LEAST.items() if k in found}
    return max(ratio.values()), [k for k in sorted(ratio, key=lambda k: -ratio[k]) if ratio[k] > 1]


def sort(path):
    try:
        f, notes = conventions(read(path))
        if len(f) < 2:
            raise ValueError("no usable rows")
        found = evidence(f)
    except OSError as e:
        return {"file": path.name, "folder": path.parent.name, "verdict": "not read", "reasons": str(e)}
    except (ValueError, pd.errors.ParserError) as e:
        return {"file": path.name, "folder": path.parent.name, "verdict": "bad", "suspicion": np.inf, "reasons": f"unreadable: {e}"}
    worst, reasons = judge(found)
    return {"file": path.name, "folder": path.parent.name, "verdict": "bad" if reasons else "good", "suspicion": round(worst, 2),
            "reasons": "; ".join(f"{k} {found[k]:.0f}" for k in reasons),
            "notes": "; ".join(notes + [f"low {k} {found[k]:.0f}" for k, v in NOTED.items() if found.get(k, v) < v])}


def main():
    warnings.filterwarnings("ignore")
    ask = argparse.ArgumentParser(description=__doc__)
    ask.add_argument("files", nargs="+", type=Path)
    ask.add_argument("--out", type=Path, default=Path("data/sorted.csv"))
    ask = ask.parse_args()
    d = pd.DataFrame([sort(p) for p in ask.files])
    if (d.verdict == "not read").all():
        raise SystemExit(f"none of the {len(d)} files could be opened, so {ask.out} was not written; first problem: {d.reasons[0]}")
    d.to_csv(ask.out, index=False)
    print(d.verdict.value_counts().to_string(), "\nsee", ask.out)
    d = d[d.verdict != "not read"]
    truth = d.folder.str.lower().str.extract("(good|bad)")[0]
    if truth.nunique() == 2:
        d, truth = d[truth.notna()], truth.dropna()
        right = {k: (d.verdict == k)[truth == k].mean() for k in ("good", "bad")}
        print(f"against the folders: good kept {right['good']:.1%}, bad caught {right['bad']:.1%}, balanced accuracy {np.mean(list(right.values())):.1%}")


if __name__ == "__main__":
    main()
