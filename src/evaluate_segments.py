"""Start/stop accuracy on AuraFlight, holding out one whole flight at a time."""
import numpy as np

from aura import aura_flights
from segment import NONE, Segmenter, frames, runs, second_labels


def threshold(f):
    """No-label baseline: anything banked, climbing or descending, joined across 3 s gaps."""
    busy = ((f.roll.abs() > 20) | (f.vz.abs() > 2.5)).rolling(15, center=True, min_periods=1).mean() > 0.5
    y = np.where(busy.iloc[::5], "maneuver", NONE).astype(object)
    for a, b, _ in runs(np.where(y == NONE, "gap", NONE).astype(object)):
        if b - a <= 3:
            y[a:b] = "maneuver"
    return [s for s in runs(y) if s[1] - s[0] >= 5]


def match(truth, found, need, labelled=True):
    pairs = []
    for i, (a, b, m) in enumerate(truth):
        for j, (c, d, n) in enumerate(found):
            overlap = max(0, min(b, d) - max(a, c)) / (max(b, d) - min(a, c))
            if overlap >= need and (m == n or not labelled):
                pairs.append((overlap, i, j))
    used_i, used_j, out = set(), set(), []
    for _, i, j in sorted(pairs, reverse=True):
        if i not in used_i and j not in used_j:
            used_i.add(i), used_j.add(j), out.append((i, j))
    return out


def report(name, results, labelled=True):
    truth_n, found_n = sum(len(t) for t, _ in results), sum(len(p) for _, p in results)
    line = f"{name:28s} found {found_n:3d} for {truth_n}"
    for need in (0.5, 0.75):
        hits = [(t[i], p[j]) for t, p in results for i, j in match(t, p, need, labelled)]
        line += f" | IoU {need}: recall {len(hits) / truth_n:.2f} precision {len(hits) / max(found_n, 1):.2f}"
        if need == 0.5 and hits:
            start = [abs(t[0] - p[0]) for t, p in hits]
            stop = [abs(t[1] - p[1]) for t, p in hits]
            line += f" start off {np.median(start):.1f}s stop off {np.median(stop):.1f}s (90%: {np.quantile(start, .9):.0f}/{np.quantile(stop, .9):.0f}s)"
    print(line)


def main():
    flights = []
    for name, f, segments in aura_flights():
        x = frames(f)
        flights.append((name, f, segments, x, second_labels(segments, len(x))))
    print(len(flights), "flights,", sum(len(s) for _, _, s, *_ in flights), "marked maneuvers")
    simple, raw, decoded, right, total = [], [], [], 0, 0
    for k, (_, f, truth, x, y) in enumerate(flights):
        s = Segmenter().fit([(a, b) for i, (*_, a, b) in enumerate(flights) if i != k])
        path = s.predict(x)
        simple.append((truth, threshold(f)))
        raw.append((truth, runs(s.predict(x, decode=False))))
        decoded.append((truth, runs(path)))
        right, total = right + (path == y).sum(), total + len(y)
    report("threshold (labels ignored)", simple, labelled=False)
    report("trained, second by second", raw)
    report("trained, whole flight", decoded)
    print(f"whole-flight decoding: {right / total:.3f} of seconds right")
    for m in sorted({s[2] for t, _ in decoded for s in t}):
        report("  " + m, [([s for s in t if s[2] == m], [s for s in p if s[2] == m]) for t, p in decoded])


if __name__ == "__main__":
    main()
