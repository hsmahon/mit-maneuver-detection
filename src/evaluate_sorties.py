"""Check the good/bad sorter on real flights and damaged copies: python src/evaluate_sorties.py [--final]

The limits were chosen on half the flights and pilots. --final uses the other half, plus kinds of damage that were not
considered when choosing them. The damage is our own reading of MIT's description, so this is not a result on MIT's data.
"""
import sys
import warnings
from collections import Counter

import numpy as np
from sklearn.metrics import roc_auc_score

from aura import aura_flights
from evaluate_stitched import load, practice
from flight import HZ
from mit import conventions
from sorties import evidence, judge
from upsets import ROOT, load_gats

PLACE, SPEED = ["xEast", "yNorth", "zUp"], ["vx", "vy", "vz"]


def placed(f):
    """Positions that follow the velocities, normalised the way MIT does."""
    f[PLACE] = np.cumsum(f[SPEED].to_numpy(), axis=0) / HZ
    f[PLACE] += 1 - f[PLACE].min()
    return f


def spot(f, rng):
    """A moment well inside the flight when it is moving."""
    fast = np.flatnonzero(np.linalg.norm(f[SPEED], axis=1) > 30)
    return int(rng.choice(fast[len(fast) // 10:-len(fast) // 10]))


def turn(f, degrees):
    a, vx, vy = np.radians(degrees), f.vx.to_numpy(), f.vy.to_numpy()
    f["vx"], f["vy"] = vx * np.cos(a) + vy * np.sin(a), vy * np.cos(a) - vx * np.sin(a)
    f["heading"] = (f.heading + degrees) % 360


def straight(f, rng):
    wander = lambda size: size * np.interp(np.arange(len(f)), np.arange(0, len(f) + 300, 300), rng.normal(size=len(f) // 300 + 2)[:len(np.arange(0, len(f) + 300, 300))])
    speed, heading = rng.uniform(50, 120), rng.uniform(0, 360) + wander(2)
    f["heading"], f["pitch"], f["roll"] = heading % 360, wander(1), wander(1)
    f["vx"], f["vy"], f["vz"] = speed * np.sin(np.radians(heading)), speed * np.cos(np.radians(heading)), 0.0
    return placed(f)


def jump(f, rng, seconds=0):
    way = rng.normal(size=3) * [1, 1, 0.2]
    size = np.exp(rng.uniform(np.log(100), np.log(5000)))
    done = np.clip((np.arange(len(f)) - spot(f, rng)) / max(seconds * HZ, 1), 0, 1)
    f[PLACE] += done[:, None] * way / np.linalg.norm(way) * size
    return f


def parked(f, rng):
    """Barely leaves the start: sitting still, or circling slowly within a few hundred metres."""
    speed, t = rng.choice([0, 3, 12]) * rng.uniform(0.7, 1.3), np.arange(len(f)) / HZ
    heading = rng.uniform(0, 360) + t * np.degrees(speed / rng.uniform(20, 80))
    f["heading"], f["pitch"], f["roll"] = heading % 360, rng.normal(0, 0.2, len(f)), rng.normal(0, 0.2, len(f))
    f["vx"], f["vy"], f["vz"] = speed * np.sin(np.radians(heading)), speed * np.cos(np.radians(heading)), 0.0
    return placed(f)


def snap(f, rng):
    done = np.clip((np.arange(len(f)) - spot(f, rng)) / (rng.uniform(0.2, 1) * HZ), 0, 1)
    turn(f, done * rng.choice([-1, 1]) * rng.uniform(60, 180))
    return placed(f)


def too_fast(f, rng):
    at, n = spot(f, rng), rng.uniform(20, 60) * HZ
    lift = np.clip(np.minimum(np.arange(len(f)) - at, at + n - np.arange(len(f))) / (5 * HZ), 0, 1)
    f[SPEED] *= (1 + lift * rng.uniform(1.5, 5))[:, None]
    return placed(f)


def whirl(f, rng):
    done = np.clip(np.arange(len(f)) - spot(f, rng), 0, rng.uniform(3, 15) * HZ)
    f["roll"] = (f.roll + done * rng.uniform(300, 800) / HZ + 180) % 360 - 180
    return f


def glide(f, rng):
    return jump(f, rng, seconds=rng.uniform(2, 8))


def swapped(f, rng):
    f[["heading", "pitch", "roll"]] = f[["pitch", "roll", "heading"]].to_numpy()
    return f


def stuck(f, rng):
    f.loc[spot(f, rng):, ["heading", "pitch", "roll"]] = f.loc[0, ["heading", "pitch", "roll"]].to_numpy()
    return f


def feet(f, rng):
    f[SPEED] /= 0.3048
    return f


def backward(f, rng):
    f[PLACE] = f[PLACE].to_numpy()[::-1]
    return f


CONSIDERED, UNSEEN = [straight, jump, snap, too_fast, whirl], [glide, swapped, stuck, feet, backward]
# Added after the held-out half had been looked at. The starter rule finds sorties that hardly move, and its authors
# report it catches 91.5% of MIT's bad ones, so this is probably the commonest kind there.
LATER = [parked]


def flights(side, rng):
    """Real flights and stitched ones from one half of the pilots, cut to 5 to 15 minutes with at least 200 s of flying."""
    out = [("AuraFlight", f) for n, f, _ in aura_flights() if int(n.split("-")[1]) % 2 == side]
    for path in sorted(ROOT.glob("[0-9]*.csv")):
        if int(path.stem) % 2 == side:
            f, made = load_gats(path), 0
            for _ in range(200):
                n = int(rng.uniform(300, 900) * HZ)
                a = rng.integers(max(len(f) - n, 1))
                g = f.iloc[a:a + n].reset_index(drop=True)
                if (np.linalg.norm(g[SPEED], axis=1) > 30).sum() >= 200 * HZ:
                    g["time"] += 1 - g.time.iloc[0]
                    g[PLACE] += 1 - g[PLACE].min()
                    out.append(("NGAFID", g))
                    made += 1
                if made == 3:
                    break
            else:
                print(f"NGAFID {path.stem}: only {made} of 3 pieces have 200 s of flying")
    clips, fillers, _ = load()
    own = set(sorted({c[3] for c in clips})[1 - side::2])
    made = practice([c for c in clips if c[3] in own], [f for f, p in fillers if p in own], rng)
    return out + [("Porto, stitched", f) for f, _ in made]


def starter(f):
    """The rule from the challenge's own starter code (Yan Wu): bad if more than three of these hold."""
    return sum([f.xEast.mean() < 500, f.xEast.std() < 100, f.yNorth.mean() < 500, f.yNorth.std() < 100, f.roll.mean() < 0]) > 3


def main():
    warnings.filterwarnings("ignore")
    final, rng = "--final" in sys.argv, np.random.default_rng(0)
    good = flights(0 if final else 1, rng)
    look = lambda f: judge(evidence(conventions(f)[0]))
    kept = [(s, *look(f), starter(f)) for s, f in good]
    print("held-out half" if final else "half used to choose the limits")
    print(f"{'good flights kept':34s} ours   starter code")
    for s in dict.fromkeys(k[0] for k in kept):
        rows = [k for k in kept if k[0] == s]
        print(f"  {s:20s}{len(rows):4d}      {np.mean([not k[2] for k in rows]):6.1%} {np.mean([not k[3] for k in rows]):6.1%}   wrongly bad for", dict(Counter(r for k in rows for r in k[2])))
    print("damaged copies caught")
    for title, kinds in (("considered", CONSIDERED), *((("not considered", UNSEEN),) if final else ()), ("added later", LATER)):
        caught, scores = [], []
        for kind in kinds:
            rows = [(*look(g := kind(f.copy(), rng)), starter(g)) for _, f in good]
            caught.append([(bool(r[1]), r[2]) for r in rows])
            scores += [r[0] for r in rows]
            print(f"  {kind.__name__:20s}{len(rows):4d}      {np.mean([bool(r[1]) for r in rows]):6.1%} {np.mean([r[2] for r in rows]):6.1%}   caught by", dict(Counter(r for k in rows for r in k[1]).most_common(3)))
        keep, hit = np.mean([[not k[2], not k[3]] for k in kept], axis=0), np.mean(np.concatenate(caught), axis=0)
        auc = roc_auc_score([0] * len(kept) + [1] * len(scores), [k[1] for k in kept] + scores)
        print(f"  {title}: balanced accuracy {(keep[0] + hit[0]) / 2:.1%}, starter code {(keep[1] + hit[1]) / 2:.1%}; AUC {auc:.3f}")


if __name__ == "__main__":
    main()
