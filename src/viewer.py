"""Self-contained HTML viewer for auto-labelled flights: 3D path, time charts, maneuver list."""
import json
import sys
from html import escape

import numpy as np
import pandas as pd

PAGE = """<!doctype html><meta charset="utf-8"><title>{title}</title>
<style>
body {{ font: 13px sans-serif; margin: 0; display: flex; height: 100vh; color: #222; }}
#side {{ width: 300px; overflow-y: auto; border-right: 1px solid #ccc; padding: 8px; flex-shrink: 0; }}
#main {{ flex: 1; display: flex; flex-direction: column; min-width: 0; }}
#c3d {{ flex: 1; min-height: 0; cursor: grab; }}
#charts {{ height: 46%; display: flex; flex-direction: column; }}
#charts canvas {{ flex: 1; min-height: 0; width: 100%; cursor: crosshair; }}
.m {{ border: 1px solid #ddd; border-left: 5px solid; border-radius: 4px; padding: 6px; margin: 6px 0; cursor: pointer; }}
.m:hover {{ background: #f2f6fb; }}
.m .sub {{ color: #666; font-size: 12px; }}
.note {{ color: #777; font-size: 12px; margin: 4px 0 10px; }}
button {{ margin-bottom: 6px; }}
h1 {{ font-size: 16px; margin: 4px 0; }}
</style>
<div id="side"><h1>{title}</h1>
<div class="note">Labels and letter grades are generated automatically and are provisional.</div>
<button id="reset">Whole flight</button><div id="list"></div></div>
<div id="main"><canvas id="c3d"></canvas><div id="charts"></div></div>
<script>
const D = {data};
const names = ["altitude (m)", "speed (m/s)", "pitch (deg)", "roll (deg)", "heading (deg)"];
const pal = ["#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"];
const cmap = {{}};
let ci = 0;
for (const l of D.labels) if (!(l.label in cmap)) cmap[l.label] = pal[ci++ % pal.length];
const N = D.t.length;

const c3 = document.getElementById("c3d"), ctx3 = c3.getContext("2d");
const charts = names.map(n => {{
  const c = document.createElement("canvas");
  document.getElementById("charts").appendChild(c);
  return c;
}});
let yaw = -0.7, tilt = -0.9, scale = 1, cen = [0, 0, 0], t0 = D.t[0], t1 = D.t[N - 1], hover = -1;

function col(i) {{ return [D.x[i], D.y[i], D.z[i]]; }}
function proj(p) {{
  const x = p[0] - cen[0], y = p[1] - cen[1], z = p[2] - cen[2];
  const cy = Math.cos(yaw), sy = Math.sin(yaw), ct = Math.cos(tilt), st = Math.sin(tilt);
  const a = x * cy + y * sy, b = (-x * sy + y * cy) * ct - z * st;
  return [c3.clientWidth / 2 + a * scale, c3.clientHeight / 2 - b * scale];
}}
function wing(i) {{
  const s = Math.PI / 180, ps = D.hd[i] * s, th = D.pi[i] * s, ph = D.ro[i] * s;
  return [Math.sin(ph) * Math.sin(th) * Math.sin(ps) + Math.cos(ph) * Math.cos(ps),
          Math.sin(ph) * Math.sin(th) * Math.cos(ps) - Math.cos(ph) * Math.sin(ps),
          -Math.sin(ph) * Math.cos(th)];
}}
function idxIn(a, b) {{
  const lo = [], hi = [];
  for (let i = 0; i < N; i++) if (D.t[i] >= a - 1e-9 && D.t[i] <= b + 1e-9) {{ lo.push(i); }}
  return lo;
}}
function strideFor(n, cap) {{ return Math.max(1, Math.ceil(n / cap)); }}
function seg(i0, i1, stride, style, w) {{
  ctx3.strokeStyle = style; ctx3.lineWidth = w; ctx3.beginPath();
  let pen = false, prev = i0;
  for (let i = i0; i <= i1; i += stride) {{
    if (D.t[i] - D.t[prev] > 1) pen = false;
    prev = i;
    const q = proj(col(i));
    pen ? ctx3.lineTo(q[0], q[1]) : ctx3.moveTo(q[0], q[1]);
    pen = true;
  }}
  ctx3.stroke();
}}
function draw3() {{
  const dpr = devicePixelRatio || 1, w = c3.clientWidth, h = c3.clientHeight;
  if (c3.width !== Math.round(w * dpr) || c3.height !== Math.round(h * dpr)) {{ c3.width = w * dpr; c3.height = h * dpr; }}
  ctx3.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx3.clearRect(0, 0, w, h);
  const ids = idxIn(t0, t1);
  if (!ids.length) return;
  const i0 = ids[0], i1 = ids[ids.length - 1];
  seg(i0, i1, strideFor(ids.length, 8000), "#bbb", 1.5);
  for (const l of D.labels) {{
    const ids2 = idxIn(l.start, l.stop);
    if (ids2.length) seg(ids2[0], ids2[ids2.length - 1], strideFor(ids2.length, 8000), cmap[l.label], 3);
  }}
  ctx3.strokeStyle = "#444"; ctx3.lineWidth = 1;
  const step = Math.max(1, Math.round(2 / ((D.t[1] - D.t[0]) || 0.2) / strideFor(ids.length, 8000))) * strideFor(ids.length, 8000);
  for (let i = i0; i <= i1; i += step) {{
    const p = col(i), wv = wing(i), L = 20 / scale;
    const a = proj(p), b = proj([p[0] - wv[0] * L, p[1] - wv[1] * L, p[2] - wv[2] * L]);
    const c = proj([p[0] + wv[0] * L, p[1] + wv[1] * L, p[2] + wv[2] * L]);
    ctx3.beginPath(); ctx3.moveTo(b[0], b[1]); ctx3.lineTo(c[0], c[1]); ctx3.stroke();
    const f = proj([p[0] + Math.cos(D.pi[i] * Math.PI / 180) * Math.sin(D.hd[i] * Math.PI / 180) * L,
                    p[1] + Math.cos(D.pi[i] * Math.PI / 180) * Math.cos(D.hd[i] * Math.PI / 180) * L,
                    p[2] + Math.sin(D.pi[i] * Math.PI / 180) * L]);
    ctx3.beginPath(); ctx3.moveTo(a[0], a[1]); ctx3.lineTo(f[0], f[1]); ctx3.stroke();
  }}
  if (hover >= 0) {{
    const q = proj(col(hover));
    ctx3.fillStyle = "#000"; ctx3.beginPath(); ctx3.arc(q[0], q[1], 4, 0, 7); ctx3.fill();
  }}
}}
function fit(a, b) {{
  const ids = idxIn(a, b);
  if (!ids.length) return;
  let mn = [1e30, 1e30, 1e30], mx = [-1e30, -1e30, -1e30];
  for (const i of ids) {{
    const p = col(i);
    for (let k = 0; k < 3; k++) {{ mn[k] = Math.min(mn[k], p[k]); mx[k] = Math.max(mx[k], p[k]); }}
  }}
  cen = mn.map((v, k) => (v + mx[k]) / 2);
  const span = Math.max(mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2], 50);
  scale = Math.min(c3.clientWidth, c3.clientHeight) / span * 0.8;
}}
function series(k) {{ return [D.z, D.sp, D.pi, D.ro, D.hd][k]; }}
function drawCharts() {{
  charts.forEach((c, k) => {{
    const dpr = devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
    if (c.width !== Math.round(w * dpr) || c.height !== Math.round(h * dpr)) {{ c.width = w * dpr; c.height = h * dpr; }}
    const g = c.getContext("2d");
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.clearRect(0, 0, w, h);
    const v = series(k), pad = 4, lo = t0 - 1, hi = t1 + 1;
    let vmin = 1e30, vmax = -1e30;
    for (let i = 0; i < N; i++) if (D.t[i] >= lo && D.t[i] <= hi) {{ vmin = Math.min(vmin, v[i]); vmax = Math.max(vmax, v[i]); }}
    if (vmax <= vmin) vmax = vmin + 1;
    const X = t => (t - t0) / (t1 - t0 || 1) * w, Y = x => h - pad - (x - vmin) / (vmax - vmin) * (h - 2 * pad);
    for (const l of D.labels) {{
      if (l.stop < t0 || l.start > t1) continue;
      g.fillStyle = cmap[l.label] + "22";
      g.fillRect(X(Math.max(l.start, t0)), 0, X(Math.min(l.stop, t1)) - X(Math.max(l.start, t0)), h);
      for (const s of l.sub_labels || []) {{
        if (s.start >= t0 && s.start <= t1) {{ g.strokeStyle = cmap[l.label]; g.beginPath(); g.moveTo(X(s.start), 0); g.lineTo(X(s.start), h); g.stroke(); }}
        if (s.stop >= t0 && s.stop <= t1) {{ g.strokeStyle = cmap[l.label] + "88"; g.beginPath(); g.moveTo(X(s.stop), 0); g.lineTo(X(s.stop), h); g.stroke(); }}
      }}
    }}
    const ids = idxIn(t0, t1), st = strideFor(ids.length, 4000);
    g.strokeStyle = "#345"; g.lineWidth = 1; g.beginPath();
    let pen = false, prev = ids[0];
    for (let i = ids[0]; i <= ids[ids.length - 1]; i += st) {{
      if (D.t[i] - D.t[prev] > 1) pen = false;
      prev = i;
      pen ? g.lineTo(X(D.t[i]), Y(v[i])) : g.moveTo(X(D.t[i]), Y(v[i]));
      pen = true;
    }}
    g.stroke();
    g.fillStyle = "#555"; g.fillText(names[k] + "   " + v[Math.max(0, hover)].toFixed(1) +
      "   t=" + (hover >= 0 ? D.t[hover].toFixed(1) : "-") + "s", 6, 12);
    if (hover >= 0 && D.t[hover] >= t0 && D.t[hover] <= t1) {{
      g.strokeStyle = "#000"; g.beginPath(); g.moveTo(X(D.t[hover]), 0); g.lineTo(X(D.t[hover]), h); g.stroke();
    }}
  }});
}}
function drawAll() {{ draw3(); drawCharts(); }}
function setWin(a, b, doFit) {{
  t0 = Math.max(D.t[0], a); t1 = Math.min(D.t[N - 1], b);
  if (t1 <= t0) t1 = t0 + 1;
  if (doFit) fit(t0, t1);
  drawAll();
}}
let drag = null;
c3.addEventListener("mousedown", e => drag = [e.clientX, e.clientY, yaw, tilt]);
addEventListener("mouseup", () => drag = null);
addEventListener("mousemove", e => {{
  if (!drag) return;
  yaw = drag[2] + (e.clientX - drag[0]) * 0.01;
  tilt = Math.max(-1.5, Math.min(1.5, drag[3] - (e.clientY - drag[1]) * 0.01));
  draw3();
}});
c3.addEventListener("wheel", e => {{
  e.preventDefault();
  scale *= e.deltaY < 0 ? 1.15 : 1 / 1.15;
  draw3();
}});
charts.forEach(c => c.addEventListener("mousemove", e => {{
  const r = c.getBoundingClientRect(), t = t0 + (e.clientX - r.left) / r.width * (t1 - t0);
  let best = -1, bd = 1e30;
  for (let i = 0; i < N; i++) {{ const d = Math.abs(D.t[i] - t); if (d < bd) {{ bd = d; best = i; }} }}
  hover = best; drawAll();
}}));
charts.forEach(c => c.addEventListener("mouseleave", () => {{ hover = -1; drawAll(); }}));
const list = document.getElementById("list");
function esc(s) {{ const d = document.createElement("div"); d.textContent = s; return d.innerHTML; }}
D.labels.forEach((l, i) => {{
  const d = document.createElement("div");
  d.className = "m"; d.style.borderLeftColor = cmap[l.label];
  let html = "<b>" + esc(l.label) + "</b> " + l.start.toFixed(1) + "s - " + l.stop.toFixed(1) + "s";
  html += "<br>confidence " + (l.confidence == null ? "-" : l.confidence.toFixed(2));
  if (l.score) {{
    if (l.score.letter) html += " &nbsp; letter " + esc(l.score.letter);
    if (l.score.distance != null) html += " &nbsp; distance " + l.score.distance.toFixed(1);
    for (const k in l.score.notes || {{}}) html += "<br>" + esc(k) + ": " + l.score.notes[k];
  }}
  for (const s of l.sub_labels || []) html += "<div class=sub>" + esc(s.label) + " " + s.start.toFixed(1) + "s - " + s.stop.toFixed(1) + "s</div>";
  d.innerHTML = html;
  d.onclick = () => setWin(l.start - (l.stop - l.start) * 0.05, l.stop + (l.stop - l.start) * 0.05, true);
  list.appendChild(d);
}});
if (!D.labels.length) list.innerHTML = "<div class=note>No maneuvers labelled.</div>";
document.getElementById("reset").onclick = () => setWin(D.t[0], D.t[N - 1], true);
addEventListener("resize", () => {{ fit(t0, t1); drawAll(); }});
fit(t0, t1); drawAll();
const m = location.hash.match(/m=([0-9]+)/);
if (m && D.labels[+m[1]]) list.children[+m[1]].click();
</script>
"""


def write_viewer(f, labels, path, title=""):
    """Write a self-contained HTML page visualising flight `f` and its maneuver `labels` to `path`."""
    t = f.time.to_numpy()
    data = {
        "t": np.round(t, 3).tolist(),
        "x": np.round(f.xEast.to_numpy(), 1).tolist(),
        "y": np.round(f.yNorth.to_numpy(), 1).tolist(),
        "z": np.round(f.zUp.to_numpy(), 1).tolist(),
        "sp": np.round(np.sqrt(f.vx**2 + f.vy**2 + f.vz**2), 1).tolist(),
        "pi": np.round(f.pitch.to_numpy(), 1).tolist(),
        "ro": np.round(f.roll.to_numpy(), 1).tolist(),
        "hd": np.round(f.heading.to_numpy(), 1).tolist(),
        "labels": [dict(l) for l in labels],
    }
    for l in data["labels"]:
        l.setdefault("sub_labels", [])
        l.setdefault("score", None)
        l.setdefault("confidence", None)
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    page = PAGE.format(title=escape(title or "Flight"), data=blob)
    with open(path, "w") as out:
        out.write(page)


def main():
    f = pd.read_csv(sys.argv[1])
    with open(sys.argv[2]) as fh:
        labels = json.load(fh)["maneuvers"]
    write_viewer(f, labels, sys.argv[3], title=sys.argv[1])


if __name__ == "__main__":
    main()
