"""Find maneuvers by scoring whole candidate segments, then keeping the best non-overlapping set.

Speeds are used only relative to the flight itself, so one model can serve different aircraft.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

from flight import HZ, body_rotation, facts
from segment import NONE, Segmenter, frames, runs, second_labels
from stitch import active

LONGEST, SHORTEST = 150, 2
TURNS = {"SteepCurve", "Chandelle", "Turn"}
FULL_TURN, CLIMB_ON = 270, 20


def relative(x):
    """Per-second features without absolute speed or height."""
    typical = x.speed.median()
    speed = [c for c in x if c.startswith("speed") and c != "speed_spread"]
    return x.drop(columns="height").assign(**{c: x[c] / typical for c in speed}, speed_spread=x.speed_spread / typical,
                                          climb=x.climb / typical)


def summary(f, a, b, spin):
    """Facts about seconds a to b, plus how steady the flight is just inside and outside each end."""
    i, j = max(int(a * HZ), 0), min(int(b * HZ) + 1, len(f))
    g = f.iloc[i:j]
    x = facts(g)
    v = max(x["speed_start"], 1)
    for k in ("speed_end", "speed_min", "speed_max"):
        x[k] /= v
    for k in ("altitude_change", "altitude_range"):
        x[k] /= v
    del x["speed_start"]
    bank, pitch = np.abs(f.roll.to_numpy()), f.pitch.to_numpy()
    for name, p, q in (("before", i - 2 * HZ, i), ("first", i, i + 2 * HZ), ("last", j - 2 * HZ, j), ("after", j, j + 2 * HZ)):
        w = slice(max(p, 0), max(min(q, len(f)), 1))
        for label, s in (("bank", bank), ("pitch", pitch), ("spin", spin)):
            x[f"{label}_{name}"] = s[w].mean() if len(s[w]) else -1
    third = max((j - i) // 3, 1)
    for n in range(3):
        x[f"pitch_part{n}"], x[f"bank_part{n}"] = (s[i + n * third:i + (n + 1) * third].mean() for s in (pitch, bank))
    return x


def overlap(s, t):
    return max(0, min(s[1], t[1]) - max(s[0], t[0])) / (max(s[1], t[1]) - min(s[0], t[0]))


def best_set(options):
    """options: (start, stop, name, confidence, value). The non-overlapping set worth most."""
    best, stops = [(0.0, [])], [0]
    for a, b, m, q, worth in sorted(options, key=lambda o: (o[1], o[0])):
        at = np.searchsorted(stops, a, side="right") - 1
        if best[at][0] + worth > best[-1][0]:
            best.append((best[at][0] + worth, best[at][1] + [(a, b, str(m), float(q))])), stops.append(b)
    return best[-1][1]


def circles(f, bank=30):
    """Steep turns by definition: a steady bank held one way, near level, through full circles."""
    roll = f.roll.rolling(HZ, center=True, min_periods=1).median().to_numpy()
    side = np.where(np.abs(roll) > bank, np.where(roll > 0, "R", "L"), NONE).astype(object)
    track, out = np.degrees(np.unwrap(np.arctan2(f.vx, f.vy))), []
    for i, j, _ in runs(side):
        if j - i < 5 * HZ or np.abs(roll[i:j]).max() > 80 or f.pitch.iloc[i:j].abs().max() > 25:
            continue
        while i > 0 and abs(roll[i - 1]) > 5 and roll[i - 1] * roll[i] > 0:
            i -= 1
        while j < len(f) and abs(roll[j]) > 5 and roll[j] * roll[j - 1] > 0:
            j += 1
        turned = np.abs(track[i:j] - track[i])
        if turned[-1] >= FULL_TURN:
            count = max(1, round(turned[-1] / 360))
            cuts = [i + int(np.searchsorted(turned, turned[-1] * k / count)) for k in range(count)] + [j]
            out += [(a / HZ, b / HZ, "SteepCurve", 0.9) for a, b in zip(cuts, cuts[1:])]
    return out


def with_circles(f, found):
    """Only the rule names steep turns. Turns the model saw elsewhere stay as plain turns, and its other maneuvers are kept."""
    keep = []
    for c in circles(f):
        if not any(m != "SteepCurve" and min(b, c[1]) > max(a, c[0]) + 0.2 * (b - a) for a, b, m, _ in found):
            keep.append(c)
    rest = [(a, b, "Turn" if m == "SteepCurve" else m, q) for a, b, m, q in found]
    rest = [x for x in rest if x[2] != "Turn" or not any(min(x[1], c[1]) - max(x[0], c[0]) > 0.3 * (x[1] - x[0]) for c in keep)]
    return sorted(rest + keep)


def finish(f, found):
    """Tidy each detection: (start, stop, name, confidence, stop of the part to grade)."""
    out, found = [], with_circles(f, found)
    up = f.vz.rolling(HZ, center=True, min_periods=1).mean().to_numpy()
    for n, (a, b, m, q) in enumerate(found):
        i, j = int(a * HZ), min(int(b * HZ) + 1, len(f))
        if m not in TURNS and (on := active(f.iloc[i:j], m)):
            i, j = i + on[0], i + on[1]
            a, b = i / HZ, j / HZ
        core = b
        if m == "Chandelle":
            limit = min(j + CLIMB_ON * HZ, len(f), int(found[n + 1][0] * HZ) if n + 1 < len(found) else len(f))
            level = np.flatnonzero(up[j:limit] <= 0)
            if len(level):
                b = max(b, (j + level[0]) / HZ)
        out.append((a, b, m, q, core))
    return out


class Detector:
    """Two judges share one per-second model. The first is precise; the second adds the short rolls it misses."""
    def _spin(self, f):
        return np.r_[np.linalg.norm(body_rotation(f), axis=1), 0] * HZ

    def _candidates(self, f, x, spin):
        p = self.frames.forest.predict_proba(x)
        names = self.frames.forest.classes_
        busy = 1 - p[:, list(names).index(NONE)]
        ends = {0, len(x)}
        path = self.frames.predict(x)
        for y in (path, names[p.argmax(1)], *(np.where(busy > t, "x", NONE) for t in (0.3, 0.5, 0.7))):
            ends.update(np.flatnonzero(y[1:] != y[:-1]) + 1)
        coarse = {float(e) for e in ends}
        moving = np.where(np.convolve(spin, np.ones(HZ) / HZ, "same") > 10, "x", NONE).astype(object)
        ends.update(e / HZ for a, b, _ in runs(moving) if b - a >= HZ for e in (a, b))
        ends = sorted(float(e) for e in ends)
        at = np.interp(ends, np.arange(len(busy) + 1), np.r_[0, np.cumsum(busy)])
        total = dict(zip(ends, at))
        out = [(a, b) for n, a in enumerate(ends) for b in ends[n + 1:]
               if SHORTEST <= b - a <= LONGEST and total[b] - total[a] > 0.35 * (b - a)]
        return out, [a in coarse and b in coarse and b - a >= 3 for a, b in out]

    def fit(self, flights, rng):
        """flights: list of (flight, segments). Half teach the per-second model, half the segment model."""
        half = len(flights) // 2
        self.frames = Segmenter().fit([(x := relative(frames(f)), second_labels(s, len(x))) for f, s in flights[:half]])
        rows, names, fits, strict, strict_names = [], [], [], [], []
        for f, truth in flights[half:]:
            spin = self._spin(f)
            found, coarse = self._candidates(f, relative(frames(f)), spin)
            wrong, wrong_strict, near = 0, 0, dict.fromkeys(truth, 0)
            order = rng.permutation(len(found))
            for (a, b), old in [(t[:2], True) for t in truth] + [(found[i], coarse[i]) for i in order]:
                best = max(truth, key=lambda t: overlap((a, b), t), default=None)
                share = overlap((a, b), best) if best else 0
                if share >= 0.5:
                    near[best] += 1
                else:
                    wrong += 1
                use = near[best] <= 15 if share >= 0.5 else wrong <= 40
                if old and share < 0.55:
                    wrong_strict += 1
                use_strict = old and (share >= 0.75 or share < 0.55 and wrong_strict <= 40)
                if not (use or use_strict):
                    continue
                x = summary(f, a, b, spin)
                if use:
                    rows.append(x), fits.append(share), names.append(best[2] if share >= 0.6 else NONE)
                if use_strict:
                    strict.append(x), strict_names.append(best[2] if share >= 0.75 else NONE)
        rows = pd.DataFrame(rows)
        self.strict = ExtraTreesClassifier(300, min_samples_leaf=2, class_weight="balanced_subsample", max_features=0.4,
                                           random_state=0, n_jobs=2).fit(pd.DataFrame(strict), np.array(strict_names))
        self.forest = ExtraTreesClassifier(250, min_samples_leaf=3, class_weight="balanced_subsample", max_features=0.4,
                                           random_state=0, n_jobs=2).fit(rows, np.array(names))
        self.fit_of = ExtraTreesRegressor(150, min_samples_leaf=5, max_features=0.4, random_state=0, n_jobs=2).fit(rows, fits)
        return self

    def predict(self, f):
        """Returns (start s, stop s, name, confidence)."""
        spin = self._spin(f)
        found, coarse = self._candidates(f, relative(frames(f)), spin)
        if not found:
            return []
        x = pd.DataFrame([summary(f, a, b, spin) for a, b in found])

        def named(forest, rows):
            p, names = forest.predict_proba(rows), forest.classes_
            p[:, list(names).index(NONE)] = 0
            return names[p.argmax(1)], p.max(1), p.sum(1)

        out = []
        at = np.flatnonzero(coarse)
        if len(at):
            m, q, _ = named(self.strict, x.iloc[at])
            out = best_set([(*found[i], m[k], q[k], (q[k] - 0.5) * (found[i][1] - found[i][0]) - (q[k] < 0.9))
                            for k, i in enumerate(at) if q[k] > 0.5])
        m, q, any_ = named(self.forest, x)
        fit = self.fit_of.predict(x)
        more = best_set([(a, b, m[k], q[k] / max(any_[k], 1e-9) * fit[k], (fit[k] - 0.4) * (b - a)) for k, (a, b) in enumerate(found) if fit[k] > 0.4])
        for s in sorted(more, key=lambda s: -s[3]):
            if s[3] > 0.4 and s[2] not in TURNS and all(min(s[1], t[1]) - max(s[0], t[0]) <= 0 for t in out):
                out.append(s)
        return sorted(out)
