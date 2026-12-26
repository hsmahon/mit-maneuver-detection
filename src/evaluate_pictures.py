"""Compare the good/bad sorter with MIT's own labels, using published pictures: python src/evaluate_pictures.py

The challenge's starter code includes overhead path pictures of sorties already sorted into good and bad:
  git clone --depth 1 https://github.com/Maneuver-Identification/danzhao_maneuverID_tasks data/mit/starter
A picture shows where a sortie went but not its speed or attitude, so only the size and straightness of the path can be
checked. Needs ImageMagick and tesseract, to read the scale. Half the sessions chose the limit; the rest are the check.
"""
import os
import random
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from sorties import LEAST

ROOT = Path(__file__).parents[1] / "data/mit/starter/Task_1/path_imgdata"
MARKER = 60  # a path of fewer pixels than this is one dot
STRAIGHT = 0.005


def magick(path, *how):
    return subprocess.run(["magick", path, "-background", "white", "-alpha", "remove", *how], capture_output=True, check=True).stdout


def scale(path, box, along):
    """Kilometres per pixel from the tick labels in box (width, height, left, top), read along x (0) or y (1)."""
    png = magick(path, "-crop", "{}x{}+{}+{}".format(*box), "+repage", "-resize", "300%", "-bordercolor", "white", "-border", "20", "png:-")
    text = subprocess.run(["tesseract", "-", "-", "--psm", "6", "-c", "tessedit_char_whitelist=0123456789.-x", "tsv"], input=png, capture_output=True, check=True,
                          env=os.environ | {"OMP_THREAD_LIMIT": "1"}).stdout
    rows = [r.split("\t") for r in text.decode().splitlines()[1:]]
    seen = [((int(r[6 + along]) + int(r[8 + along]) / 2) / 3, float(r[11])) for r in rows if len(r) > 11 and re.fullmatch(r"\d+(\.\d+)?", r[11].strip())]
    slopes = [(d - b) / (c - a) * (-1 if along else 1) for a, b in seen for c, d in seen if c - a > 20]
    fits = [(sum(abs(b + s * (-1 if along else 1) * (u - a) - v) <= s * 6 for u, v in seen), s) for s in slopes if s > 0 for a, b in seen]
    return max(fits)[1] if fits else np.nan


def look(path):
    """How far the path reaches in metres, and how thin it is (0 is a straight line)."""
    a = np.frombuffer(magick(path, "-depth", "8", "rgb:-"), np.uint8).reshape(875, 1167, 3).astype(int)
    dark = a.max(axis=2) < 60
    blue = a[:, :, 2] - a[:, :, 0] > 60
    drawn = dark | blue  # the path can run along the frame and hide it
    (left, *_, right), (top, *_, bottom) = np.flatnonzero(drawn.sum(axis=0) > 650), np.flatnonzero(drawn.sum(axis=1) > 650)
    y, x = np.nonzero(blue[top:bottom + 1, left:right + 1])
    if len(x) < MARKER:
        return 0.0, 0.0, hash((x.tobytes(), y.tobytes())), len(x)
    k = np.array([scale(path, (right - left + 90, 32, left - 40, bottom + 4), 0), scale(path, (70, bottom - top + 30, left - 73, top - 15), 1)]) * 1000
    small = np.array([dark[bottom + 38:bottom + 64, right - 60:right + 22], dark[top - 32:top - 5, left:left + 85]], object)
    k *= [0.001 if s.sum() > 25 else 1 for s in small]  # MATLAB writes "x 10^-3" beside the axis
    k = np.where(np.isnan(k), np.nanmin(k) if not np.isnan(k).all() else np.nan, k)
    p = np.array([x, y]) * k[:, None]
    low, high = np.sqrt(np.maximum(np.linalg.eigvalsh(np.cov(p)), 0))
    return np.ptp(p, axis=1).max(), low / max(high, 1e-9), hash((x.tobytes(), y.tobytes())), len(x)


def main():
    paths = sorted(ROOT.glob("*/*.png"))
    with ThreadPoolExecutor(4) as pool:
        d = pd.DataFrame(list(pool.map(look, paths)), columns=["span", "thin", "print", "ink"])
    d["bad"], d["session"] = [p.parent.name == "bad" for p in paths], [p.name[:8] for p in paths]
    names = sorted(set(d.session))
    random.Random(0).shuffle(names)
    held = d.session.isin(names[:len(names) // 2])
    copies = held & (d.ink > 0) & d["print"].isin(set(d["print"][~held]))
    print(f"{len(d)} pictures; {copies.sum()} held-out ones are copies of a picture in the other half and are dropped; {d.span.isna().sum()} without a readable scale are not scored")
    limit = LEAST["distance covered (m)"]
    for title, half in (("half used to choose the limit", d[~held]), ("held-out half", d[held & ~copies])):
        half = half[half.span.notna()]
        called, bad = half.span < limit, half.bad
        print(f"{title}: bad caught {(called & bad).sum()}/{bad.sum()} ({called[bad].mean():.1%}), good kept {(~called & ~bad).sum()}/{(~bad).sum()} ({(~called)[~bad].mean():.1%}), "
              f"balanced accuracy {(called[bad].mean() + (~called)[~bad].mean()) / 2:.1%}, accuracy {(called == bad).mean():.1%}")
        line = (half.thin < STRAIGHT) & (half.span > 3000)
        print(f"  straight paths over 3 km: {line.sum()}, marked bad {bad[line].sum()}")


if __name__ == "__main__":
    main()
