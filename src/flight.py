"""Load recordings into the MIT Maneuver ID schema and compute motion facts."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

FT = 0.3048
HZ = 5
COLUMNS = ["time", "xEast", "yNorth", "zUp", "vx", "vy", "vz", "heading", "pitch", "roll"]


def load_porto(path):
    """Porto CSV -> MIT schema: 5 Hz, metres, degrees, nose-up and right-bank positive."""
    raw = pd.read_csv(path).drop_duplicates("time")
    t = raw.time.to_numpy() / 1000
    grid = np.arange(t[0], t[-1], 1 / HZ)

    def at(x):
        return np.interp(grid, t, x)

    def angle_at(x):
        return at(np.unwrap(x.to_numpy()))

    vx, vy, vz = (at(raw[c]) * FT for c in ("velocity_world_x", "velocity_world_z", "velocity_world_y"))
    out = pd.DataFrame({
        "time": grid - t[0] + 1,
        "xEast": np.cumsum(vx) / HZ, "yNorth": np.cumsum(vy) / HZ, "zUp": at(raw.altitude) * FT,
        "vx": vx, "vy": vy, "vz": vz,
        "heading": np.degrees(angle_at(raw.heading)) % 360,
        "pitch": -np.degrees(at(raw.pitch)),
        "roll": -np.degrees(angle_at(raw.bank)),
    })
    out["roll"] = (out.roll + 180) % 360 - 180
    for c in ("xEast", "yNorth", "zUp"):
        out[c] += 1 - out[c].min()
    return out[COLUMNS]


def body_rotation(f):
    """Per-step rotation about the aircraft's own roll, pitch and yaw axes, in degrees."""
    r = Rotation.from_euler("ZYX", f[["heading", "pitch", "roll"]].to_numpy(), degrees=True)
    return np.degrees((r[:-1].inv() * r[1:]).as_rotvec())


def facts(f):
    p, q, r = body_rotation(f).T
    speed = np.sqrt(f.vx**2 + f.vy**2 + f.vz**2).to_numpy()
    ground = np.hypot(f.vx, f.vy)
    track = np.unwrap(np.arctan2(f.vx, f.vy)[ground > 10]) if (ground > 10).any() else np.zeros(1)
    rolled, pulled = np.cumsum(np.abs(p)), np.cumsum(np.maximum(q, 0))
    half_roll = min(np.searchsorted(rolled, rolled[-1] / 2), len(rolled) - 1)
    bank = f.roll.abs()
    reversal = abs((f.heading.iloc[-1] - f.heading.iloc[0] + 180) % 360 - 180)
    return {
        "duration": len(f) / HZ,
        "roll_net": abs(p.sum()), "roll_total": rolled[-1],
        "pitch_net": q.sum(), "pull_total": pulled[-1], "yaw_net": abs(r.sum()),
        "pull_before_roll": pulled[half_roll] / max(pulled[-1], 1),
        "altitude_change": f.zUp.iloc[-1] - f.zUp.iloc[0], "altitude_range": f.zUp.max() - f.zUp.min(),
        "speed_start": speed[0], "speed_end": speed[-1], "speed_min": speed.min(), "speed_max": speed.max(),
        "pitch_max": f.pitch.max(), "pitch_min": f.pitch.min(),
        "bank_max": bank.max(), "bank_median": bank.median(), "inverted": (bank > 135).mean(),
        "heading_change": reversal, "track_turned": abs(np.degrees(track[-1] - track[0])),
    }


def is_moving(f):
    return len(f) >= 10 and np.ptp(f[["heading", "pitch", "roll"]].to_numpy(), axis=0).max() > 1


def porto_files(root=Path(__file__).parents[1] / "data/porto"):
    for path in sorted(root.glob("*_A_*.csv")):
        _, maneuver, _, pilot, _, grade = path.stem.split("_")
        yield path, maneuver, pilot, grade
