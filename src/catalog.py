"""The 18 maneuvers listed at maneuver-id.mit.edu/maneuvers-0, in MIT's order. 0 is anything else.

MIT says the full catalog has "around 30" maneuvers, so this list may grow when their data arrives.
"""
CATALOG = ["None", "Aileron Roll", "Barrel Roll", "Loop", "Immelmann", "Split-S", "Chandelle", "Cloverleaf", "Cuban Eight", "Lazy Eight",
           "Traffic Pattern Stall", "G-Awareness Exercise", "Intentional Spin", "Power-On Stall", "Slow Flight", "ELP", "Take-off",
           "Straight-in Pattern", "Vertical-S"]
STALL = "Stall (power-on or traffic pattern)"  # our data cannot tell MIT's two stalls apart
OURS = {"Roll": "Aileron Roll", "CanopyRoll": "Barrel Roll", "CubanEight": "Cuban Eight", "LazyEight": "Lazy Eight", "Spin": "Intentional Spin",
        "Stall": STALL, "TaxiRun&TakeOff": "Take-off", "Approach": "Straight-in Pattern", "Landing": "Straight-in Pattern",
        **{k: k for k in ("Loop", "Immelmann", "Split-S", "Chandelle", "Cloverleaf")}}


def challenge(name):
    """MIT's name for one of our labels, or None (the word) if MIT does not list it."""
    return OURS.get(name, "None")

