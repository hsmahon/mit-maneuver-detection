"""Find maneuver start and stop times by labelling every second, then decoding the whole flight."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

from flight import HZ, body_rotation

NONE = "none"


def frames(f):
    """One row per second: motion now and averaged over windows either side."""
    p, q, r = np.vstack([body_rotation(f), np.zeros(3)]).T * HZ
    turn = np.gradient(np.unwrap(np.radians(f.heading))) * HZ
    base = pd.DataFrame({
        "pitch": f.pitch, "bank": f.roll.abs(), "climb": f.vz, "speed": np.sqrt(f.vx**2 + f.vy**2 + f.vz**2),
        "roll_rate": np.abs(p), "pull": q, "yaw_rate": np.abs(r), "turn": np.abs(np.degrees(turn))})
    out = {}
    for name, x in base.items():
        out[name] = x
        for w in (5, 15, 40):
            mean = x.rolling(w * HZ, min_periods=1).mean()
            out[f"{name}_past{w}"] = mean
            out[f"{name}_next{w}"] = x[::-1].rolling(w * HZ, min_periods=1).mean()[::-1]
        out[f"{name}_spread"] = x.rolling(10 * HZ, center=True, min_periods=1).std().fillna(0)
    height = f.zUp - f.zUp.min()
    out["height"] = height
    return pd.DataFrame(out).iloc[::HZ].reset_index(drop=True)


def second_labels(segments, n):
    y = np.full(n, NONE, dtype=object)
    for a, b, name in segments:
        y[round(a):round(b)] = name
    return y


def runs(y):
    cuts = [0, *(np.flatnonzero(y[1:] != y[:-1]) + 1), len(y)]
    return [(a, b, y[a]) for a, b in zip(cuts, cuts[1:]) if y[a] != NONE]


class Segmenter:
    def fit(self, flights):
        """flights: list of (frames, label per second)."""
        y = np.concatenate([y for _, y in flights])
        self.forest = ExtraTreesClassifier(300, min_samples_leaf=5, class_weight="balanced", random_state=0, n_jobs=2)
        self.forest.fit(pd.concat([x for x, _ in flights]), y)
        names = self.forest.classes_
        counts = np.full((len(names), len(names)), 0.1)
        for _, seq in flights:
            i = np.searchsorted(names, seq)
            np.add.at(counts, (i[:-1], i[1:]), 1)
        self.step = np.log(counts / counts.sum(1, keepdims=True))
        return self

    def predict(self, x, decode=True):
        names, score = self.forest.classes_, np.log(self.forest.predict_proba(x) + 1e-3)
        if not decode:
            return names[score.argmax(1)]
        best, back = score[0], []
        for s in score[1:]:
            options = best[:, None] + self.step
            back.append(options.argmax(0))
            best = options.max(0) + s
        path = [best.argmax()]
        for b in reversed(back):
            path.append(b[path[-1]])
        return names[path[::-1]]
