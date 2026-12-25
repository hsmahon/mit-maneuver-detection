"""Damage known flights the way MIT describes, and check the loader undoes it: python src/test_mit.py"""
import tempfile
from pathlib import Path

import numpy as np

from aura import aura_flights
from mit import conventions, pieces, read

_, f, _ = next(iter(aura_flights()))
f = f.iloc[500:1700].reset_index(drop=True)
f["time"] += 1 - f.time.iloc[0]
titles = ["time (sec)", " xEast (m)", " yNorth (m)", " zUp (m)", " vx (m/s)", " vy (m/s)", " vz (m/s)", " head (deg)", " pitch (deg)", " roll (deg)"]
bad = f.copy()
bad.loc[400:, ["xEast", "yNorth"]] += 5000
bad.loc[800:849, bad.columns[1:]] = bad.loc[800, bad.columns[1:]].to_numpy()
bad[["pitch", "roll"]] *= -1
with tempfile.TemporaryDirectory() as d:
    path = Path(d) / "12000000001.min.tsv"
    bad.set_axis(titles, axis=1).to_csv(path, sep="\t", index=False)
    g, notes = conventions(read(path))
live = np.r_[0:800, 850:len(f)]
assert len(notes) == 2 and np.allclose(g.pitch[live], f.pitch[live]) and np.allclose(g.roll[live], f.roll[live]), notes
parts, removed = pieces(g)
spans = [(round(p.time.iloc[0], 1), round(p.time.iloc[-1], 1)) for p in parts]
assert removed["teleports"] >= 1 and removed["time gaps"] == 0 and 9 < removed["frozen s"] < 11, removed
assert len(parts) == 3 and abs(spans[0][1] - 80.8) < 0.5 and abs(spans[1][1] - 161) < 0.7 and abs(spans[2][0] - 171) < 0.7, spans
clean, removed = pieces(f)
assert len(clean) == 1 and removed["teleports"] == 0 and removed["frozen s"] == 0, removed
slow = f.iloc[::3].reset_index(drop=True)
assert len(pieces(slow)[0]) == 1 and abs(len(pieces(slow)[0][0]) - len(f)) < 6
print("ok", spans)
