"""K-means on maneuver shapes, with no labels used to form clusters: python src/cluster.py

With --catalog, tests one group per maneuver in MIT's catalog. With --fit, saves those groups for label.py.

Porto's names and Good/Bad marks are only used afterwards, to see what the clusters mean.
"""
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from catalog import challenge
from evaluate_detect import extra
from evaluate_stitched import load, synthetic
from flight import HZ, body_rotation, facts, is_moving, load_porto, porto_files
from grader import MIRROR
from rules import label
from score import shape
from stitch import BACKGROUND, EXCLUDED
from upsets import ROOT, load_gats, upsets

GROUPS = Path(__file__).parents[1] / "data/clusters.pkl"
LOGGED = ["duration", "roll_total", "roll_net", "pull_total", "yaw_net", "altitude_range", "track_turned"]


def numbers(f):
    x = facts(f)
    v = max(np.sqrt(f.vx**2 + f.vy**2 + f.vz**2).mean(), 1)
    x = {k: a / v if k in ("speed_start", "speed_end", "speed_min", "speed_max", "altitude_change", "altitude_range") else a for k, a in x.items()}
    return {k: np.log1p(max(a, 0)) if k in LOGGED else a for k, a in x.items()}


def one_sided(f):
    """The shape over time, mirrored so that left and right versions look the same."""
    p = body_rotation(f)
    side = p[:, 0] if np.abs(p[:, 0]).sum() > 90 else p[:, 2]
    s = shape(f)
    return (s if side.sum() >= 0 else s * MIRROR[:s.shape[1]]).ravel()


class Space:
    """Puts clips where distance means difference in motion."""

    def __init__(self, use=("facts", "shape")):
        self.use = use

    def raw(self, flights):
        return pd.DataFrame([numbers(f) for f in flights]).to_numpy(), np.array([one_sided(f) for f in flights])

    def fit(self, raw):
        a, b = raw
        self.scale, self.pca = StandardScaler().fit(a), PCA(12, random_state=0).fit(b)
        self.size = np.sqrt(self.pca.explained_variance_.sum())
        return self

    def __call__(self, raw):
        a, b = raw
        parts = {"facts": self.scale.transform(a) / np.sqrt(a.shape[1]), "shape": self.pca.transform(b) / self.size}
        return np.column_stack([parts[k] for k in self.use])


def majority(clusters, names, k):
    """The commonest name in each cluster."""
    return np.array([pd.Series(names[clusters == c]).mode().iloc[0] if (clusters == c).any() else "?" for c in range(k)], object)


def fitted(x, k):
    return KMeans(k, n_init=20, random_state=0).fit(x)


class Groups:
    """One group per maneuver in MIT's catalog, plus None.

    K-means starts from the average of each maneuver's examples. Maneuvers MIT does not list keep their own centres,
    all of which count as None, and so does anything unlike every example.
    """

    def fit(self, flights, kinds, move=False):
        kinds = np.asarray(kinds)
        self.space, self.kinds = Space(), sorted(set(kinds))
        raw = self.space.raw(flights)
        x = self.space.fit(raw)(raw)
        self.centres = np.array([x[kinds == k].mean(axis=0) for k in self.kinds])
        if move:
            self.centres = KMeans(len(self.centres), init=self.centres, n_init=1).fit(x).cluster_centers_
        self.names = np.array([challenge(k) for k in self.kinds], object)
        self.limit = np.quantile(cdist(x, self.centres).min(axis=1), 0.99)
        return self

    def __call__(self, flights):
        """MIT's name for each flight's group, its distance (over 1 is unlike every example), and the closest kind of ours."""
        d = cdist(self.space(self.space.raw(flights)), self.centres)
        near, far = d.argmin(axis=1), d.min(axis=1) / self.limit
        return np.where(far > 1, "None", self.names[near]), far, np.array(self.kinds)[near]


def examples(clips, rng, count=60):
    """Every example we have: (flight, our name for it, pilot, source). Stalls and spins must sit on an NGAFID alert."""
    out = [(f.iloc[a:b].reset_index(drop=True), m, p, "Porto (real, named)") for f, m, (a, b), p in clips]
    for path, m, p, _ in porto_files():
        if m in BACKGROUND | EXCLUDED and is_moving(f := load_porto(path)):
            out.append((f, m, p, "Porto (real, named)"))
    out += [(f, m, "synthetic", "Synthetic") for f, m, *_ in synthetic(rng, count) + extra(rng, count)]
    events = pd.read_csv(ROOT / "events.csv")
    for path in sorted(ROOT.glob("[0-9]*.csv")):
        f, marks = load_gats(path), events[(events.flight_id == int(path.stem)) & events["name"].str.contains("Spin|Stall")]
        for a, b, m, _ in upsets(f):
            if any(m in n and min(b, y) > max(a, x) - 5 for n, x, y in zip(marks["name"], marks.start_line, marks.end_line)):
                out.append((f.iloc[int(a * HZ):int(b * HZ) + 1].reset_index(drop=True), m, f"gats{path.stem}", "NGAFID (real, on an alert)"))
    return [e for e in out if len(e[0]) >= 10]


def check(found):
    """Unseen pilots and flights: is each example put in the right MIT group?"""
    flights, kinds, who, _ = zip(*found)
    truth, kinds, who = np.array([challenge(k) for k in kinds]), np.array(kinds), np.array(who)
    fake = who == "synthetic"
    order = np.random.default_rng(0).permutation(len(who))
    teams = np.where(fake, [f"s{i % 50}" for i in np.argsort(order)], who)
    for move in (False, True):
        got = np.empty(len(who), object)
        for a, b in GroupKFold(5).split(truth, groups=teams):
            got[b] = Groups().fit([flights[i] for i in a], kinds[a], move)([flights[i] for i in b])[0]
        real = ~fake
        print(f"\ncentres {'free to move' if move else 'held at the examples'}: real examples right {(got == truth)[real].mean():.3f}, "
              f"in MIT's list {(got == truth)[real & (truth != 'None')].mean():.3f}, None {(got == truth)[real & (truth == 'None')].mean():.3f}, synthetic {(got == truth)[fake].mean():.3f}")
        t = pd.crosstab(np.where(fake, "(synthetic) ", "") + truth.astype(object), got)
        t.insert(0, "right", [f"{(got == truth)[(truth == n.replace('(synthetic) ', '')) & (fake == n.startswith('('))].mean():.0%}" for n in t.index])
        print(t.to_string())


def main():
    from evaluate_grader import load as graded
    warnings.filterwarnings("ignore")
    clips = load()[0]
    if "--fit" in sys.argv:
        from cluster import Groups as Saved  # so the pickle does not point at __main__
        found = examples(clips, np.random.default_rng(0))
        GROUPS.write_bytes(pickle.dumps(Saved().fit([e[0] for e in found], [e[1] for e in found])))
        return
    if "--catalog" in sys.argv:
        return check(examples(clips, np.random.default_rng(0)))
    flights = [f.iloc[a:b].reset_index(drop=True) for f, _, (a, b), _ in clips]
    names, pilots = np.array([c[1] for c in clips]), np.array([c[3] for c in clips])
    ruled = np.array([label(facts(f)) for f in flights])
    raw = Space().raw(flights)
    pick = lambda i: (raw[0][i], raw[1][i])
    print(len(names), "clips,", len(set(names)), "maneuvers")

    print("\nhow many clusters? (silhouette needs no labels; agreement uses Porto's names)")
    for use in (("facts",), ("shape",), ("facts", "shape")):
        x = Space(use).fit(raw)(raw)
        for k in (4, 6, 8, 9, 10, 12, 16, 24, 40):
            c = fitted(x, k).labels_
            print(f"  {'+'.join(use):12s} K={k:2d} silhouette {silhouette_score(x, c):.2f}  ARI {adjusted_rand_score(names, c):.2f}  "
                  f"NMI {normalized_mutual_info_score(names, c):.2f}  purity {(majority(c, names, k)[c] == names).mean():.3f}")

    print("\nunseen pilots: clusters formed on other pilots, then each cluster given one name")
    print(f"  rules alone {(ruled == names).mean():.3f}")
    folds = list(GroupKFold(5).split(names, groups=pilots))
    for k in (9, 16, 24, 40, 80):
        by_rule, by_name = np.empty(len(names), object), np.empty(len(names), object)
        for a, b in folds:
            s = Space().fit(pick(a))
            m = fitted(s(pick(a)), k)
            c = m.predict(s(pick(b)))
            by_rule[b], by_name[b] = majority(m.labels_, ruled[a], k)[c], majority(m.labels_, names[a], k)[c]
        print(f"  K={k:2d} named by rules (no labels) {(by_rule == names).mean():.3f}   named by Porto's labels {(by_name == names).mean():.3f}")

    x = Space().fit(raw)(raw)
    for k in (9, 16):
        print(f"\nK={k}\n", pd.crosstab(names, fitted(x, k).labels_).to_string())

    print("\nleave one maneuver out: do its clips land far from every cluster of the others?")
    from sklearn.metrics import roc_auc_score
    for m in sorted(set(names)):
        score = np.full(len(names), np.nan)
        for a, b in folds:
            a = a[names[a] != m]
            s = Space().fit(pick(a))
            score[b] = fitted(s(pick(a)), 24).transform(s(pick(b))).min(axis=1)
        print(f"  {m:16s} AUC {roc_auc_score(names == m, score):.2f}")

    print("\nvariations inside a maneuver, and the share of each marked Bad")
    f, spans, kinds, who, bad = graded()
    cut = [g.iloc[a:b].reset_index(drop=True) for g, (a, b) in zip(f, spans)]
    for m in ("Immelmann", "Split-S", "HalfCubanEight", "CubanEight", "Roll", "CanopyRoll"):
        i = np.flatnonzero(kinds == m)
        r = Space().raw([cut[j] for j in i])
        z = Space().fit(r)(r)
        k = max((2, 3, 4), key=lambda k: silhouette_score(z, fitted(z, k).labels_))
        c, d = fitted(z, k).labels_, pd.DataFrame([facts(cut[j]) for j in i])
        print(f"  {m}: K={k}, silhouette {silhouette_score(z, c):.2f}, {bad[i].mean():.0%} Bad overall")
        for n in range(k):
            t = d[c == n].median()
            print(f"    {(c == n).sum():3d} clips, {len(set(who[i][c == n])):2d} pilots, {bad[i][c == n].mean():4.0%} Bad | {t.duration:.0f}s, roll {t.roll_net:.0f}, pull {t.pull_total:.0f}, "
                  f"heading change {t.heading_change:.0f}, height change {t.altitude_change:.0f} m, pitch {t.pitch_min:.0f} to {t.pitch_max:.0f}")


if __name__ == "__main__":
    main()
