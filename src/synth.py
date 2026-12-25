"""Generate maneuvers from MIT's published T-6 procedures, with student-like variation.

Attitude follows the procedure; speed comes from trading height for energy, and the flight
path lags the nose by an angle of attack. There is no aerodynamic model behind this.
"""
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation, Slerp

from flight import COLUMNS, HZ

G = 9.81
NEW = ["Loop", "Cloverleaf", "LazyEight", "Chandelle"]
SHARED = ["Immelmann", "Split-S", "HalfCubanEight", "CubanEight", "Roll", "CanopyRoll"]


def euler(heading, pitch, roll):
    return Rotation.from_euler("ZYX", np.column_stack(np.broadcast_arrays(heading, pitch, roll)), degrees=True)


def spin(start, steps, rng):
    """steps: (seconds, roll, pull) about the aircraft's own axes, each flown a little wrong."""
    rates = []
    for seconds, roll, pull in steps:
        n = max(3, int(seconds * rng.uniform(0.75, 1.3) * HZ))
        rates.append(np.tile([roll * rng.normal(1, 0.05), pull * rng.normal(1, 0.06), rng.normal(0, 4)], (n, 1)) / n)
    rates = np.concatenate(rates)
    pad = np.pad(rates, ((2, 2), (0, 0)))
    rates = np.column_stack([np.convolve(c, np.ones(5) / 5, "same") for c in pad.T])
    rates *= 1 + 0.15 * np.convolve(rng.normal(size=len(rates) + 8), np.ones(9) / 3, "valid")[:, None]
    out = [start]
    for r in Rotation.from_rotvec(np.radians(rates)):
        out.append(out[-1] * r)
    return Rotation.concatenate(out)


def cloverleaf(rng, side):
    """Pull to 45 up, roll while pulling to inverted 90 degrees off heading, then pull through."""
    parts, heading = [], 0.0
    for _ in range(rng.integers(1, 5)):
        pull = euler(heading, np.linspace(0, rng.normal(45, 5), int(rng.uniform(3, 6) * HZ)), 0)
        top = euler(heading + side * rng.normal(90, 6), rng.normal(0, 4), rng.normal(180, 6))[0]
        ends = Rotation.concatenate([pull[-1], top])
        over = Slerp([0, 1], ends)(np.linspace(0, 1, int(rng.uniform(5, 9) * HZ)))
        through = spin(top, [(rng.uniform(7, 11), 0, 180)], rng)
        parts += [pull, over, through]
        heading = heading + side * 90 + 180
    return Rotation.concatenate(parts)


def lazy_eight(rng, side):
    high, bank = rng.normal(38, 8), rng.normal(82, 8)
    parts = []
    for leaf, direction in enumerate((side, -side)):
        s = np.linspace(0, 1, int(rng.uniform(14, 26) * HZ))
        s = s - rng.uniform(0.2, 0.7) * np.sin(2 * np.pi * s) / (2 * np.pi)
        turn = s * 180 * rng.normal(1, 0.04)
        low = high * rng.normal(0.85, 0.12)
        pitch = np.where(s < 0.5, high, low) * np.sin(2 * np.pi * s)
        parts.append(euler((side * 180 if leaf else 0) + direction * turn, pitch, direction * bank * np.sin(np.pi * s)))
    return Rotation.concatenate(parts)


def chandelle(rng, side):
    n = int(rng.uniform(15, 45) * HZ)
    s = np.linspace(0, 1, n)
    bank, peak, dive = rng.uniform(30, 65), rng.uniform(15, 45), rng.uniform(0, 15)
    out = np.clip(np.minimum(s / rng.uniform(0.08, 0.2), (1 - s) / 0.25), 0, 1)
    return euler(side * 180 * rng.normal(1, 0.04) * s**rng.uniform(0.9, 1.2), -dive + (peak + dive) * s, side * bank * out)


def attitude(maneuver, rng):
    side = rng.choice([-1, 1])
    half, full = (rng.uniform(1.5, 4), side * 180, rng.uniform(-10, 15)), (rng.uniform(2.5, 6), side * 360, rng.uniform(0, 30))
    over = rng.uniform(8, 14)
    level = euler(0, rng.normal(2, 4), rng.normal(0, 4))[0]
    down = [(over * 0.7, 0, 225), half]
    if maneuver == "Cloverleaf":
        return cloverleaf(rng, side)
    if maneuver == "LazyEight":
        return lazy_eight(rng, side)
    if maneuver == "Chandelle":
        return chandelle(rng, side)
    steps = {
        "Loop": [(over * 1.3, 0, 360)],
        "Immelmann": [(over * 0.7, 0, 180), half],
        "Split-S": [(1.5, 0, 15), half, (over * 0.7, 0, 195)],
        "HalfCubanEight": [*down, (2.5, 0, 45)],
        "CubanEight": [*down, (over * 0.8, 0, 270), half, (2.5, 0, 45)],
        "Roll": [(1.5, 0, 20), full],
        "CanopyRoll": [(2, 0, 20), (rng.uniform(4, 9), side * 360, rng.uniform(60, 140))],
    }[maneuver]
    return spin(level, steps, rng)


def generate(maneuver, rng):
    """Returns a flight in the MIT schema containing just the maneuver."""
    r = attitude(maneuver, rng)
    r = Rotation.from_euler("Z", rng.uniform(0, 360), degrees=True) * r
    lag = np.radians(rng.uniform(1, 7))
    direction = r.apply([np.cos(lag), 0, np.sin(lag)])
    v2, push, speeds = rng.uniform(60, 130) ** 2, rng.uniform(-0.8, 0.8), []
    for down in direction[:, 2]:
        speeds.append(np.sqrt(v2))
        v2 = max(25.0**2, v2 + 2 * speeds[-1] / HZ * (G * down + push))
    north, east, down = (direction * np.array(speeds)[:, None]).T
    heading, pitch, roll = r.as_euler("ZYX", degrees=True).T
    place = np.cumsum(np.column_stack([east, north, -down]), axis=0) / HZ
    place += 1 - place.min(axis=0)
    return pd.DataFrame(np.column_stack([np.arange(len(r)) / HZ + 1, place, east, north, -down, heading % 360, pitch, roll]),
                        columns=COLUMNS)


def turning(rng, bank, degrees, pitch):
    """A turn at the rate its bank gives: heading and bank, pitch, speed, and progress from 0 to 1."""
    speed = rng.uniform(50, 110)
    rate = np.degrees(G * np.tan(np.radians(bank)) / speed)
    n = max(4 * HZ, int(degrees / rate * HZ))
    s = np.arange(n) / HZ
    edge = rng.uniform(1.5, 4)
    shape = np.clip(np.minimum(s / edge, (s[-1] - s) / edge), 0, 1)
    wobble = np.convolve(rng.normal(size=n + 4 * HZ), np.ones(4 * HZ + 1) / (4 * HZ + 1), "valid")
    banked = (bank + rng.uniform(0, 12) * wobble) * shape
    turned = np.cumsum(np.degrees(G * np.tan(np.radians(np.clip(banked, 0, 75))) / speed)) / HZ
    return rng.choice([-1, 1]) * np.array([turned, banked]), np.broadcast_to(pitch, n) + rng.normal(0, 4) * wobble, speed, s / s[-1]


def fly_turn(rng, bank, degrees, climb, loss=0.0, rise=0.0):
    (turned, banked), pitch, speed, s = turning(rng, bank, degrees, climb)
    pitch = pitch + rise * s
    r = euler(rng.uniform(0, 360) + turned, pitch, banked)
    path = np.radians(pitch - rng.uniform(1, 5))
    v = speed * (1 - loss * s)
    heading, _, _ = r.as_euler("ZYX", degrees=True).T
    a = np.radians(heading)
    east, north, up = v * np.cos(path) * np.sin(a), v * np.cos(path) * np.cos(a), v * np.sin(path)
    place = np.cumsum(np.column_stack([east, north, up]), axis=0) / HZ
    place += 1 - place.min(axis=0)
    return pd.DataFrame(np.column_stack([np.arange(len(s)) / HZ + 1, place, east, north, up, heading % 360, pitch, banked]), columns=COLUMNS)


def steep_turn(rng):
    return fly_turn(rng, rng.uniform(43, 65), rng.choice([360, 360, 360, 720]) + rng.normal(0, 12), rng.normal(3, 2))


def ordinary_turn(rng):
    """Pattern and positioning turns, which are not maneuvers."""
    return fly_turn(rng, rng.uniform(10, 38), rng.choice([45, 90, 90, 180, 270, 360]) * rng.uniform(0.7, 1.2),
                    rng.choice([rng.uniform(-6, 0), 3, rng.uniform(5, 11)]), loss=rng.uniform(-0.1, 0.1))


def gentle_chandelle(rng):
    """Flown to the civil standard in light aircraft: less bank and pitch than the T-6 procedure."""
    return fly_turn(rng, rng.uniform(28, 55), 180 * rng.normal(1, 0.05), rng.uniform(0, 7), loss=rng.uniform(0.1, 0.4), rise=rng.uniform(5, 18))
