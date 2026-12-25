"""Join single-maneuver Porto clips into long practice flights with known start and stop times."""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from flight import COLUMNS, HZ, body_rotation

BACKGROUND = {"Climb", "Approach"}
EXCLUDED = {"TaxiRun&TakeOff", "Landing"}


def active(f, maneuver):
    """Where the maneuver itself sits in a clip: the clips include steady flight before and after."""
    if maneuver == "SteepCurve":
        on = f.roll.abs().to_numpy() > 20
    else:
        spin = np.r_[np.linalg.norm(body_rotation(f), axis=1), 0] * HZ
        on = np.convolve(spin, np.ones(HZ) / HZ, "same") > 10
    where = np.flatnonzero(on)
    return (where[0], where[-1] + 1) if len(where) >= 2 * HZ else None


def state(f):
    return (Rotation.from_euler("ZYX", f[["heading", "pitch", "roll"]].to_numpy(), degrees=True),
            f[["vx", "vy", "vz"]].to_numpy())


def turned(attitude, v, degrees):
    """The same motion flown on a different compass heading."""
    a = np.radians(degrees)
    vx, vy = v[:, 0] * np.cos(a) + v[:, 1] * np.sin(a), v[:, 1] * np.cos(a) - v[:, 0] * np.sin(a)
    return Rotation.from_euler("Z", degrees, degrees=True) * attitude, np.column_stack([vx, vy, v[:, 2]])


def stitch(clips, fillers, rng):
    """clips: [(flight, maneuver, (start, stop))]. Returns one flight and its true segments in seconds."""
    quats, speeds, segments, n = [], [], [], 0

    def add(f):
        nonlocal n
        attitude, v = state(f)
        if quats:
            end = Rotation.from_quat(quats[-1][-1])
            attitude, v = turned(attitude, v, end.as_euler("ZYX", degrees=True)[0] - f.heading.iloc[0])
            gap = Rotation.concatenate([end, attitude[0]])
            steps = max(2 * HZ, int(np.degrees((gap[0].inv() * gap[1]).magnitude()) / 8 * HZ))
            mix = np.arange(1, steps) / steps
            quats.append(Slerp([0, 1], gap)(mix).as_quat())
            speeds.append(speeds[-1][-1] + mix[:, None] * (v[0] - speeds[-1][-1]))
            n += steps - 1
        quats.append(attitude.as_quat())
        speeds.append(v)
        n += len(f)
        return n - len(f)

    def fill():
        f = fillers[rng.integers(len(fillers))]
        size = min(len(f), int(rng.integers(5, 30)) * HZ)
        a = rng.integers(len(f) - size + 1)
        add(f.iloc[a:a + size])

    fill()
    for f, maneuver, (a, b) in clips:
        at = add(f)
        segments.append(((at + a) / HZ, (at + b) / HZ, maneuver))
        fill()
    v = np.concatenate(speeds)
    heading, pitch, roll = Rotation.from_quat(np.concatenate(quats)).as_euler("ZYX", degrees=True).T
    place = np.cumsum(v, axis=0) / HZ
    place += 1 - place.min(axis=0)
    out = pd.DataFrame(np.column_stack([np.arange(n) / HZ + 1, place, v, heading % 360, pitch, roll]), columns=COLUMNS)
    return out, segments
