"""Score how closely a maneuver followed its published procedure.

Targets come from MIT's procedures. The tolerances are our own guesses: no numeric U/F/G/E
cutoffs have been found, so the letter is provisional until instructor grades are available.
"""
import numpy as np

from flight import HZ, body_rotation

G = 9.81
TOLERANCE = {
    "heading error (deg)": 10, "bank at exit (deg)": 10, "pitch at exit (deg)": 10, "roll amount error (deg)": 20,
    "height not regained (m)": 45, "sideways drift (% of height)": 15, "uneven pull (%)": 35, "uneven roll (%)": 35,
    "short of vertical (deg)": 10, "bank wander (deg)": 5, "height wander (m)": 30, "speed wander (m/s)": 5,
    "highest pitch error (deg)": 10, "highest bank error (deg)": 10, "uneven halves (%)": 20,
}
# heading change, total roll, whether height should be regained
SHAPE = {
    "Loop": (0, 0, True), "Immelmann": (180, 180, False), "Split-S": (180, 180, False),
    "HalfCubanEight": (180, 180, True), "CubanEight": (0, 360, True), "Hammerhead": (180, None, True),
    "Roll": (0, 360, True), "CanopyRoll": (0, 360, True), "Cloverleaf": (None, None, True),
    "LazyEight": (0, None, True), "Chandelle": (180, None, False), "SteepCurve": (None, None, True),
}
OVER_THE_TOP = {"Loop", "Immelmann", "Split-S", "HalfCubanEight", "CubanEight", "Hammerhead"}


def spread(x):
    return 100 * np.std(x) / np.mean(x) if len(x) > 2 else 0.0


def measure(f, maneuver):
    """Deviation from the procedure, by criterion. Zero is perfect."""
    p, q, _ = body_rotation(f).T
    heading, rolled, level = SHAPE[maneuver]
    last = f.iloc[-3:]
    change = abs((f.heading.iloc[-1] - f.heading.iloc[0] + 180) % 360 - 180)
    height = np.ptp(f.zUp)
    out = {"bank at exit (deg)": last.roll.abs().mean()}
    if maneuver != "Chandelle":
        out["pitch at exit (deg)"] = last.pitch.abs().mean()
    if heading is not None:
        out["heading error (deg)"] = abs(change - heading)
    if maneuver == "Cloverleaf":
        out["heading error (deg)"] = abs((change + 45) % 90 - 45)
    if rolled is not None:
        out["roll amount error (deg)"] = abs(abs(p.sum()) - rolled)
    if level:
        out["height not regained (m)"] = abs(f.zUp.iloc[-1] - f.zUp.iloc[0])
    if maneuver in OVER_THE_TOP:
        a = np.radians(f.heading.iloc[0])
        sideways = (f.xEast - f.xEast.iloc[0]) * np.cos(a) - (f.yNorth - f.yNorth.iloc[0]) * np.sin(a)
        out["sideways drift (% of height)"] = 100 * sideways.abs().max() / max(height, 50)
        out["uneven pull (%)"] = spread(q[q * HZ > 5])
    if maneuver in ("Roll", "CanopyRoll"):
        out["uneven roll (%)"] = spread(np.abs(p)[np.abs(p) * HZ > 20])
    if maneuver == "Hammerhead":
        out["short of vertical (deg)"] = 90 - f.pitch.max()
    if maneuver == "SteepCurve":
        middle = f.iloc[len(f) // 5: max(len(f) * 4 // 5, len(f) // 5 + 3)]
        out["bank wander (deg)"] = middle.roll.abs().std()
        out["height wander (m)"] = height
        out["speed wander (m/s)"] = np.ptp(np.sqrt(f.vx**2 + f.vy**2 + f.vz**2))
        del out["bank at exit (deg)"], out["height not regained (m)"]
    if maneuver == "Chandelle":
        out["highest pitch error (deg)"] = max(0, 40 - f.pitch.max(), f.pitch.max() - 45)
        out["highest bank error (deg)"] = abs(f.roll.abs().max() - 60)
    if maneuver == "LazyEight":
        out["highest pitch error (deg)"] = abs(f.pitch.max() - 45)
        out["highest bank error (deg)"] = max(0, 80 - f.roll.abs().max(), f.roll.abs().max() - 90)
        half = len(f) // 2
        a, b = np.ptp(f.zUp[:half]), np.ptp(f.zUp[half:])
        out["uneven halves (%)"] = 100 * abs(a - b) / max(a, b, 1)
    return out


def peak_g(f):
    v = f[["vx", "vy", "vz"]].rolling(HZ, center=True, min_periods=1).mean()
    pull = np.gradient(v.to_numpy(), 1 / HZ, axis=0) + [0, 0, G]
    return np.linalg.norm(pull, axis=1).max() / G


def grade(f, maneuver):
    """Per-criterion deviations in units of tolerance, their capped mean, and a provisional letter."""
    found = {k: v / TOLERANCE[k] for k, v in measure(f, maneuver).items()}
    worst = max(found.values())
    g = peak_g(f)
    letter = "U?" if g > 7 else "E" if worst <= 0.5 else "G" if worst <= 1 else "F"
    return {"deviation": float(np.mean([min(v, 3) for v in found.values()])), "letter": letter, "peak_g": g, "criteria": found}
