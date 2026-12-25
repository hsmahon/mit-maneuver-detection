"""Split a detected maneuver into what the aircraft was doing: pulling, rolling, turning, or holding a line."""
import numpy as np

from flight import HZ, body_rotation

BRIEF = 0.8


def phases(f):
    """Returns (start s, stop s, name) covering the whole piece, times from its start."""
    p, q, _ = (np.vstack([body_rotation(f), np.zeros(3)]) * HZ).T
    p, q = (np.convolve(np.pad(x, 2, "edge"), np.ones(5) / 5, "valid") for x in (p, q))
    bank, pitch, up = f.roll.abs().to_numpy(), f.pitch.to_numpy(), f.vz.to_numpy()
    turn = np.degrees(np.gradient(np.unwrap(np.radians(f.heading)))) * HZ
    y = np.full(len(f), "level", object)
    y[pitch > 25], y[pitch < -20] = "nose-high line", "nose-low line"
    turning = (bank > 20) & (bank < 100) & (np.abs(turn) > 2)
    y[turning] = np.where(up > 3, "climbing turn", np.where(up < -3, "descending turn", "level turn"))[turning]
    pulling = (q > 7) & ((bank < 35) | (bank > 125) | (np.abs(pitch) > 60))
    y[pulling] = np.where(up > 0, "pull up", "pull through")[pulling]
    rolling = np.abs(p) > 25
    y[rolling] = np.where(p > 0, "roll right", "roll left")[rolling]
    while True:
        cuts = np.r_[0, np.flatnonzero(y[1:] != y[:-1]) + 1, len(y)]
        sizes = np.diff(cuts)
        k = sizes.argmin()
        if len(sizes) == 1 or sizes[k] >= BRIEF * HZ:
            return [(a / HZ, b / HZ, str(y[a])) for a, b in zip(cuts, cuts[1:])]
        side = k - 1 if k == len(sizes) - 1 or k and sizes[k - 1] >= sizes[k + 1] else k + 1
        y[cuts[k]:cuts[k + 1]] = y[cuts[side]]


def order(found):
    """Pulls and rolls in sequence, repeats joined: an Immelmann is 'PR', a Split-S is 'RP'."""
    s = "".join("P" if n.startswith("pull") else "R" if n.startswith("roll") else "" for *_, n in found)
    return "".join(c for i, c in enumerate(s) if not i or c != s[i - 1])
