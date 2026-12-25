"""Label a single maneuver from motion facts, using only published procedure descriptions."""


def label(x):
    if x["speed_start"] < 20:
        return "TaxiRun&TakeOff"
    if x["speed_end"] < 30 and x["altitude_change"] < 0:
        return "Landing"

    vertical = x["pitch_max"] > 60 or x["pitch_min"] < -60
    if vertical and x["roll_total"] < 540 and x["inverted"] < 0.1 and x["speed_min"] < 30:
        return "Hammerhead" if x["yaw_net"] > 90 else "Tailslide"
    if x["bank_max"] > 135 and x["pull_total"] > 120:
        if x["pull_total"] > 420:
            return "CubanEight"
        if x["roll_net"] < 270:
            if x["pull_total"] > 225:
                return "HalfCubanEight"
            return "Immelmann" if x["pull_before_roll"] > 0.5 else "Split-S"
    if x["bank_max"] > 135 and x["roll_net"] > 270:
        return "Roll" if x["pull_total"] < 60 else "CanopyRoll"
    if x["bank_max"] > 30 and x["track_turned"] > 45:
        return "SteepCurve"
    return "Climb" if x["altitude_change"] > 0 else "Approach"
