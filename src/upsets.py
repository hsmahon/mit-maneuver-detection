"""Stalls and spins by rule, checked against NGAFID (GATS) safety alerts: python src/upsets.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from flight import COLUMNS, FT, HZ, body_rotation, facts

ROOT = Path(__file__).parents[1] / "data/gats"


def upsets(f):
    """A nose-high, slow entry, then the nose falls without being pulled. A spin also keeps rotating steeply nose-down."""
    pitch, up = f.pitch.to_numpy(), f.vz.to_numpy()
    speed = np.sqrt(f.vx**2 + f.vy**2 + f.vz**2).to_numpy()
    slow = speed < 0.8 * np.median(speed[speed > 15]) if (speed > 15).any() else np.zeros(len(f), bool)
    turn = body_rotation(f)
    pull, twist = np.r_[0, np.cumsum(turn[:, 1])], np.r_[0, np.cumsum(np.hypot(turn[:, 0], turn[:, 2]))]
    out, i, n = [], 0, len(f)
    while i < n:
        if not (pitch[i] > 8 and slow[i]):
            i += 1
            continue
        window = slice(i, min(i + 6 * HZ, n))
        low = i + int(pitch[window].argmin())
        if pitch[low] > 0 or pitch[i] - pitch[low] < 15 or pull[low] - pull[i] > 45 or up[low:low + 5 * HZ].min(initial=0) > -7.5:
            i += 1
            continue
        start = i + int(pitch[i:low + 1].argmax())
        stop = low
        while stop < n - 1 and pitch[stop] < 0 and stop - low < 40 * HZ:
            stop += 1
        if speed[stop:stop + 40 * HZ].min(initial=99) < 0.4 * np.median(speed[speed > 15]):  # touching down
            i = stop + 1
            continue
        spin = pitch[start:stop + 1].min() < -45 and twist[stop] - twist[start] > 200 and up[start:stop + 1].min() < -15
        out.append((start / HZ, stop / HZ, "Spin" if spin else "Stall", 0.5))
        i = stop + 2 * HZ
    return out


def combine(f, found):
    """Add stalls and spins to finished detections. A spin entered upright and only moderately nose-high outranks
    the detector, which otherwise calls spins barrel rolls; so does a "roll" that also yaws steeply nose-down."""
    called = upsets(f)
    spins = []
    for a, b, m, q in called:
        i = int(a * HZ)
        if m == "Spin" and f.roll.iloc[max(i - HZ, 0):i + HZ].abs().median() < 45 and f.pitch.iloc[max(i - 10 * HZ, 0):i + 1].max() < 45:
            spins.append((a, b, m, q, b))
    keep = []
    for x in found:
        if any(min(s[1], x[1]) > max(s[0], x[0]) for s in spins):
            continue
        if x[2] in ("Roll", "CanopyRoll", "Split-S"):
            g = facts(f.iloc[int(x[0] * HZ):int(x[1] * HZ) + 1])
            if g["yaw_net"] > 90 and g["pitch_min"] < -45:
                x = (*x[:2], "Spin", *x[3:])
        keep.append(x)
    keep += spins
    keep += [(*u, u[1]) for u in called if not any(min(u[1], x[1]) > max(u[0], x[0]) for x in keep)]
    out = []
    for a, b, m, q, core in sorted(keep):
        if out and m == out[-1][2] == "Spin" and a - out[-1][1] < 2:
            a, _, _, before, _ = out.pop()
            q, core = max(q, before), b
        elif out:
            a = max(a, out[-1][1])
        if b - a >= 1:
            out.append((a, b, m, q, max(core, a + 1)))
    return out


def load_gats(path):
    """1 Hz Garmin log to the MIT schema. Fast rotation is only roughly recovered at this rate."""
    d = pd.read_csv(path, skipinitialspace=True)
    d.columns = d.columns.str.strip()
    d = d[["AltMSL", "GndSpd", "HDG", "Pitch", "Roll", "VSpd", "TRK"]].apply(pd.to_numeric, errors="coerce").ffill().bfill()
    t, grid = np.arange(len(d)), np.arange(0, len(d) - 1, 1 / HZ)
    r = Slerp(t, Rotation.from_euler("ZYX", d[["HDG", "Pitch", "Roll"]].to_numpy(), degrees=True))(grid)
    heading, pitch, roll = r.as_euler("ZYX", degrees=True).T
    track = np.radians(d.TRK)
    vx, vy = (np.interp(grid, t, d.GndSpd * 0.5144 * g(track)) for g in (np.sin, np.cos))
    vz = np.interp(grid, t, np.gradient(d.AltMSL) * FT)
    f = pd.DataFrame(np.column_stack([grid + 1, np.cumsum(vx) / HZ, np.cumsum(vy) / HZ, np.interp(grid, t, d.AltMSL * FT),
                                      vx, vy, vz, heading % 360, pitch, roll]), columns=COLUMNS)
    for c in ("xEast", "yNorth", "zUp"):
        f[c] += 1 - f[c].min()
    return f


def main():
    from aura import aura_flights
    from flight import load_porto, porto_files
    events = pd.read_csv(ROOT / "events.csv")
    events = events[events["name"].str.contains("Spin|Stall")]
    for title, keep in (("odd flights, used for design", 1), ("even flights, untouched", 0)):
        hit, total, found, right, spins, hours = {"Spin": 0, "Stall": 0}, {"Spin": 0, "Stall": 0}, 0, 0, [0, 0], 0
        for path in ROOT.glob("[0-9]*.csv"):
            if int(path.stem) % 2 != keep:
                continue
            f, marks = load_gats(path), events[events.flight_id == int(path.stem)]
            got = upsets(f)
            hours += len(f) / HZ / 3600
            near = [[min(b, y) - max(a, x) > -5 for x, y in zip(marks.start_line, marks.end_line)] for a, b, *_ in got]
            near = np.array(near).reshape(len(got), len(marks))
            found, right = found + len(got), right + near.any(axis=1).sum()
            is_spin = marks["name"].str.contains("Spin").to_numpy()
            for k, m in (("Spin", is_spin), ("Stall", ~is_spin)):
                hit[k] += near[:, m].any(axis=0).sum()
                total[k] += m.sum()
            named = np.array([g[2] == "Spin" for g in got], bool)
            spins[0] += (near[:, is_spin].any(axis=1) & named).sum()
            spins[1] += named.sum()
        print(f"{title}, {hours:.0f} h: spin alerts covered {hit['Spin']}/{total['Spin']}, stall alerts {hit['Stall']}/{total['Stall']}, "
              f"detections near any alert {right}/{found}, called Spin and near a spin alert {spins[0]}/{spins[1]}")
    print("AuraFlight (no stalls marked):", sum(len(upsets(f)) for _, f, _ in aura_flights()), "reported")
    counts = {}
    for path, maneuver, *_ in porto_files():
        c = counts.setdefault(maneuver, [0, 0])
        c[1] += 1
        c[0] += bool(upsets(load_porto(path)))
    print("Porto clips wrongly given one:", {k: f"{a}/{b}" for k, (a, b) in counts.items()})


if __name__ == "__main__":
    main()
