"""Draw how the maneuvers relate, with a typical flight of each: python src/family_tree.py OUT.svg

The tree joins the average of each maneuver on MIT's list by distance, using every example we have. It is for people to read and does not change any group or label.
"""
import pickle
import sys
import warnings
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import cophenet, dendrogram, linkage, to_tree
from scipy.spatial.distance import pdist
from scipy.spatial.transform import Rotation

from catalog import STALL, challenge
from cluster import GROUPS, examples
from evaluate_stitched import load
from flight import HZ

ROW, TOP, TREE, NAME, BOX, WIDTH = 92, 96, 380, 400, (620, 400), 1060
UPRIGHT, INVERTED = "#2b7bba", "#e8862e"
TURN, RISE = np.radians([28, 22])
CAMERA = np.array([np.cos(TURN) * np.cos(RISE), -np.sin(TURN) * np.cos(RISE), np.sin(RISE)])
ACROSS = np.array([np.sin(TURN), np.cos(TURN), 0])
SCREEN = np.array([ACROSS, np.cross(ACROSS, -CAMERA)])


def ribbon(f, left, middle, width, height):
    """The path as a strip as wide as the wings, seen from the right of the entry heading and flown left to right."""
    turn = Rotation.from_euler("ZYX", f[["heading", "pitch", "roll"]].to_numpy() - [f.heading.iloc[0], 0, 0], degrees=True)
    wing, top = (turn.apply(v)[:, [1, 0, 2]] * [1, 1, -1] for v in ([0, 1, 0], [0, 0, -1]))
    a = np.radians(f.heading.iloc[0])
    x, y = f.xEast - f.xEast.iloc[0], f.yNorth - f.yNorth.iloc[0]
    path = np.column_stack([x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a), f.zUp - f.zUp.iloc[0]])
    flat, side = path @ SCREEN.T, wing @ SCREEN.T * 8
    room = np.array([width, height]) - 18
    scale = (room / np.maximum(np.ptp(flat, axis=0), 1)).min()
    flat = (flat - (flat.max(axis=0) + flat.min(axis=0)) / 2) * scale
    p, q = (np.column_stack([left + width / 2 + e[:, 0], middle - e[:, 1]]) for e in (flat - side, flat + side))
    seen, near = top @ CAMERA, path @ CAMERA
    out = []
    for i in np.argsort(near[:-1] + near[1:]):
        points = " ".join(f"{u:.1f},{v:.1f}" for u, v in (p[i], p[i + 1], q[i + 1], q[i]))
        color = UPRIGHT if seen[i] + seen[i + 1] > 0 else INVERTED
        out.append(f'<polygon points="{points}" fill="{color}" stroke="{color}" stroke-width=".4" fill-opacity="{0.45 + 0.5 * min(abs(seen[i]), 1):.2f}"/>')
    u, v = left + width / 2 + flat[0, 0], middle - flat[0, 1]
    return "".join(out) + f'<circle cx="{u:.1f}" cy="{v:.1f}" r="3.2" fill="#1c2430"/>'


def members(tree):
    """The set of leaves under every join."""
    return [frozenset(n.pre_order()) for n in to_tree(tree, rd=True)[1] if not n.is_leaf()]


def support(x, kinds, pilots, names, rng, count=500):
    """How often each join comes back when every maneuver's pilots are redrawn at random."""
    seen, flown = Counter(), [[np.flatnonzero((kinds == k) & (pilots == p)) for p in np.unique(pilots[kinds == k])] for k in names]
    for _ in range(count):
        seen.update(members(linkage([x[np.concatenate([g[j] for j in rng.integers(len(g), size=len(g))])].mean(axis=0) for g in flown], "average")))
    return {m: n / count for m, n in seen.items()}


def main():
    warnings.filterwarnings("ignore")
    groups = pickle.loads(GROUPS.read_bytes())
    found = examples(load()[0], np.random.default_rng(0))
    found = [e for e in found if challenge(e[1]) != "None"]
    kinds, real = np.array([challenge(e[1]) for e in found]), np.array([e[3] != "Synthetic" for e in found])
    pilots = np.array([e[2] if r else f"synthetic {i}" for i, (e, r) in enumerate(zip(found, real))])
    x = groups.space(groups.space.raw([e[0] for e in found]))
    names = sorted(set(kinds))
    centres = np.array([x[kinds == k].mean(axis=0) for k in names])
    tree = linkage(centres, "average")
    sure, joins = support(x, kinds, pilots, names, np.random.default_rng(0)), members(tree)
    drawn = dendrogram(tree, no_plot=True)
    order, high = drawn["leaves"], tree[-1, 2]
    y = {k: TOP + ROW * (n + 0.5) for n, k in enumerate(order)}
    at = lambda d: TREE - 340 * d / high
    out, spot = [], {k: (TREE, y[k]) for k in order}
    for n, (a, b, d, _) in enumerate(tree):
        (xa, ya), (xb, yb), xd = spot[int(a)], spot[int(b)], at(d)
        out.append(f'<path d="M{xa:.1f} {ya:.1f}H{xd:.1f}V{yb:.1f}H{xb:.1f}" fill="none" stroke="#66738a" stroke-width="1.6"/>')
        spot[len(order) + n] = xd, (ya + yb) / 2
    for n, m in enumerate(joins):
        px, py = spot[len(order) + n]
        out.append(f'<text x="{px - 5:.1f}" y="{py - 5:.1f}" text-anchor="end" font-size="11" fill="#66738a">{sure.get(m, 0):.0%}</text>')
    for k in order:
        kind = names[k]
        i = np.flatnonzero((kinds == kind) & (real | ~real[kinds == kind].any()))
        i = i[np.linalg.norm(x[i] - centres[k], axis=1).argmin()]
        f, name = found[i][0], "Stall" if kind == STALL else kind
        climb = f.zUp.iloc[-1] - f.zUp.iloc[0]
        note = f"{len(f) / HZ:.0f} s, {abs(climb):.0f} m {'higher' if climb > 0 else 'lower'}"
        out.append(f'<text x="{NAME}" y="{y[k] - 3:.0f}" font-size="16" font-weight="700" fill="#1c2430">{escape(name)}</text>'
                   f'<text x="{NAME}" y="{y[k] + 15:.0f}" font-size="12" fill="#66738a">{note}{"" if real[i] else ", synthetic"}</text>')
        out.append(ribbon(f, BOX[0], y[k], BOX[1], ROW - 6))
        print(f"{name:18s} {'real' if real[i] else 'synthetic':9s} {note}")
    height = TOP + ROW * len(order) + 20
    head = (f'<text x="24" y="34" font-size="22" font-weight="700" fill="#1c2430">Maneuver family tree</text>'
            f'<text x="24" y="57" font-size="13" fill="#4a5566">Maneuvers that join further right are flown more alike. Percentages say how often a join survives redrawing the pilots.</text>'
            f'<text x="24" y="76" font-size="13" fill="#4a5566">Each ribbon is the most typical flight we have, starting at the dot. You see <tspan fill="{UPRIGHT}" font-weight="700">the top of the aircraft</tspan> or <tspan fill="{INVERTED}" font-weight="700">its underside</tspan>. Ribbons are not to a common scale.</text>')
    Path(sys.argv[1]).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" font-family="system-ui,sans-serif">'
                                 f'<rect width="100%" height="100%" fill="#fff"/>{head}{"".join(out)}</svg>')
    print("tree keeps the distances with correlation", round(cophenet(tree, pdist(centres))[0], 2))
    for m, d in zip(joins, tree[:, 2]):
        print(f"  {d:.2f} {sure.get(m, 0):4.0%} {', '.join(names[k] for k in sorted(m))}")


if __name__ == "__main__":
    main()
