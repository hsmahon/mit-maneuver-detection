"""Read raw sortie files, repair conventions, and cut out sections that are not real flight."""
import csv

import numpy as np
import pandas as pd

from flight import COLUMNS, HZ

NAMES = {"time": ["time"], "xEast": ["xeast", "x"], "yNorth": ["ynorth", "y"], "zUp": ["zup", "z"], "vx": ["vx"], "vy": ["vy"],
         "vz": ["vz"], "heading": ["head", "heading"], "pitch": ["pitch"], "roll": ["roll"]}
SHORTEST = 20


def read(path):
    try:
        raw = pd.read_csv(path, sep=None, engine="python")
    except csv.Error as e:
        raise ValueError(f"{path}: {e}") from None
    keys = {c: str(c).split("(")[0].strip().lower() for c in raw}
    out = {}
    for name, options in NAMES.items():
        found = [c for c, k in keys.items() if k in options]
        if len(found) != 1:
            raise ValueError(f"{path}: expected one column for {name}, found {found} in {list(raw)}")
        out[name] = pd.to_numeric(raw[found[0]], errors="coerce")
    f = pd.DataFrame(out).dropna().sort_values("time", kind="stable").drop_duplicates("time")
    return f.reset_index(drop=True)


def conventions(f):
    """Flip pitch or roll if they disagree with the flight path. Returns the flight and what was found."""
    f, notes = f.copy(), []
    v = np.sqrt(f.vx**2 + f.vy**2 + f.vz**2)
    path = np.degrees(np.arctan2(f.vz, np.hypot(f.vx, f.vy)))
    ok = (v > 20) & (f.roll.abs() < 60)
    if ok.sum() > 50 and np.std(path[ok]) > 1 and np.corrcoef(path[ok], f.pitch[ok])[0, 1] < -0.3:
        f["pitch"] *= -1
        notes.append("pitch was nose-down positive; flipped")
    turn = np.gradient(np.unwrap(np.arctan2(f.vx, f.vy)), f.time)
    ok &= (f.roll.abs() > 5) & (np.abs(turn) < 0.5)
    if ok.sum() > 50 and np.corrcoef(turn[ok], f.roll[ok])[0, 1] < -0.3:
        f["roll"] *= -1
        notes.append("roll was left-bank positive; flipped")
    level = (v > 20) & (path.abs() < 30)
    if level.any():
        error = np.median(np.abs((f.heading - np.degrees(np.arctan2(f.vx, f.vy)) + 180)[level] % 360 - 180))
        if error > 20:
            notes.append(f"WARNING heading is {error:.0f} deg from the direction of travel; check the column order")
    return f, notes


def pieces(f):
    """Continuous flight at 5 Hz, original times kept. Returns the pieces and what was removed."""
    t = f.time.to_numpy()
    p, v = f[["xEast", "yNorth", "zUp"]].to_numpy(), f[["vx", "vy", "vz"]].to_numpy()
    dt = np.diff(t)
    speed = np.linalg.norm(v, axis=1)
    miss = np.linalg.norm(np.diff(p, axis=0) - (v[1:] + v[:-1]) / 2 * dt[:, None], axis=1)
    gap = dt > 2
    jump = ~gap & (miss > 50 + speed[1:] * dt)
    kick = ~gap & ~jump & (np.linalg.norm(np.diff(v, axis=0), axis=1) > 40 + 100 * dt)
    same = np.r_[False, (np.abs(np.diff(f[COLUMNS[1:]].to_numpy(), axis=0)) < 1e-9).all(axis=1)]
    still = speed < 5
    held = np.zeros(len(f), bool)
    edges = np.flatnonzero(np.diff(np.r_[0, same, 0]))
    for a, b in zip(edges[::2], edges[1::2]):
        if t[b - 1] - t[a - 1] > 1:
            held[a:b] = True
    bad = still | held
    out, removed = [], {"time gaps": int(gap.sum()), "teleports": int((jump | kick).sum()),
                        "stopped s": round(float(dt[still[1:]].sum()), 1), "frozen s": round(float(dt[held[1:]].sum()), 1)}
    group = np.cumsum(np.r_[0, gap | jump | kick | (np.diff(bad.astype(int)) != 0)])
    for k in np.unique(group):
        i = np.flatnonzero(group == k)
        if bad[i[0]] or t[i[-1]] - t[i[0]] < SHORTEST:
            continue
        g, grid = f.iloc[i], np.arange(t[i[0]], t[i[-1]], 1 / HZ)
        at = {c: np.interp(grid, g.time, g[c]) for c in COLUMNS[1:7] + ["pitch"]}
        for c in ("heading", "roll"):
            at[c] = np.degrees(np.interp(grid, g.time, np.unwrap(np.radians(g[c]))))
        q = pd.DataFrame({"time": grid, **at})[COLUMNS]
        q["heading"] %= 360
        q["roll"] = (q.roll + 180) % 360 - 180
        out.append(q)
    return out, removed
