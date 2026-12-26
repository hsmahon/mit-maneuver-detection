"""Draw the K-means groups as one self-contained page: python src/cluster_page.py OUT.html [LABELS_DIR]"""
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.manifold import TSNE

from aura import aura_flights
from catalog import CATALOG, STALL, challenge
from cluster import GROUPS, examples
from evaluate_grader import load as graded
from evaluate_stitched import load
from flight import HZ
from grade import SHAPE
from label import TITLES
from upsets import ROOT, load_gats

NAMES = {"TaxiRun&TakeOff": "Take-off", "HalfCubanEight": "Half Cuban Eight"}

PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Maneuver ID groups</title><style>
body{margin:0;font:14px system-ui,sans-serif;background:#fff;color:#1c2430}main{max-width:1200px;margin:auto;padding:20px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 4px}p{margin:4px 0 12px;color:#4a5566;max-width:80ch}
.bar{display:flex;flex-wrap:wrap;gap:16px;margin:12px 0}select{font:inherit;padding:4px}
.plot{display:flex;gap:16px;flex-wrap:wrap}#wrap{position:relative;flex:1 1 640px;min-width:0}canvas{width:100%;height:600px;border:1px solid #cfd6e0;display:block}
#key button:disabled{color:#66738a;cursor:default}#key{flex:0 0 290px;max-height:600px;overflow:auto}#key button{display:flex;width:100%;gap:8px;align-items:center;border:0;background:none;font:inherit;text-align:left;padding:3px 4px;cursor:pointer;color:inherit}
#key button.on{background:#e6ecf5}#key i{width:12px;height:12px;flex:none;border-radius:50%}#key span:last-child{margin-left:auto;color:#66738a}
#tip{position:absolute;pointer-events:none;background:#1c2430;color:#fff;padding:6px 9px;font-size:13px;display:none;white-space:pre;border-radius:3px}
.scroll{overflow-x:auto}table{border-collapse:collapse;font-size:13px}th,td{padding:4px 7px;text-align:right;border:1px solid #e3e8ef}th:first-child,td:first-child{text-align:left}
</style><main><h1>Maneuver ID challenge groups</h1>
<p>Each dot is one maneuver, placed near others flown in a similar way. Only maneuvers on MIT's list are drawn. The color and number show the group each was put in. Grey dots are maneuvers on the list that were wrongly put in None. Distances between far-apart islands are only approximate.</p>
<div class="bar"><label>Show <select id="src"><option value="">Everything</option><option>Porto (real, named)</option><option>NGAFID (real, on an alert)</option><option>AuraFlight and NGAFID (our labels)</option><option>Synthetic</option></select></label>
<label><input type="checkbox" id="grid" checked> Grid</label></div>
<div class="plot"><div id="wrap"><canvas id="c"></canvas><div id="tip"></div></div><div id="key"></div></div>
<p>Hover over a dot for details. Click a group to highlight it; click again to clear. Dots with a black outline are from AuraFlight or NGAFID flights.</p>
<h2>Do the groups match what was flown?</h2><p>Rows are what each maneuver was named by its source. Columns are the group it landed in. Darker means a larger share of the row. Unlike the graph, this also counts maneuvers that are not on MIT's list, which belong in None.</p><div class="scroll"><table id="t"></table></div></main>
<script>const D=__DATA__,C=__CATALOG__;
const L0=0,R0=0,T0=0,B0=0;
const $=i=>document.getElementById(i),c=$("c"),x=c.getContext("2d");let on=null,at=[];
const NONE="None",tag=g=>C.find(c=>c.n==g)||{i:"",n:g};
const hue=g=>{if(g==NONE)return"#c3c9d3";const i=C.findIndex(c=>c.n==g);return`hsl(${(i*137.5)%360} ${i%2?80:62}% ${[40,55,32][i%3]}%)`};
const names=[...new Set(D.map(d=>d.m))].sort();
const listed=D.filter(d=>d.t),from=L=>L.filter(d=>!$("src").value||d.s==$("src").value),shown=()=>from(listed);
function draw(){const S=shown(),r=devicePixelRatio||1,w=c.clientWidth,h=c.clientHeight;c.width=w*r;c.height=h*r;x.setTransform(r,0,0,r,0,0);
const X=listed.map(d=>d.t[0]),Y=listed.map(d=>d.t[1]),a=Math.min(...X),b=Math.max(...X),e=Math.min(...Y),f=Math.max(...Y);
const px=(b-a)*.03,py=(f-e)*.03,X0=a-px,X1=b+px,Y0=e-py,Y1=f+py,sx=v=>L0+(v-X0)/(X1-X0)*(w-L0-R0),sy=v=>h-B0-(v-Y0)/(Y1-Y0)*(h-T0-B0);
at=S.map(d=>[sx(d.t[0]),sy(d.t[1]),d]);if($("grid").checked)grid(w,h,X0,X1,Y0,Y1,sx,sy);
const loud=d=>on===null||d.g===on;
for(const pass of[false,true])for(const none of[true,false])for(const[p,q,d]of at)if(loud(d)===pass&&(d.g==NONE)===none){x.globalAlpha=pass?.8:.12;x.fillStyle=hue(d.g);x.beginPath();x.arc(p,q,(d.s[0]=="A"||d.s[0]=="N")?4.2:3.2,0,7);x.fill();if((d.s[0]=="A"||d.s[0]=="N")){x.strokeStyle="#111";x.lineWidth=.8;x.stroke()}}
x.globalAlpha=1;tags(w,h)}
function grid(w,h,X0,X1,Y0,Y1,sx,sy){const step=5;x.globalAlpha=1;x.lineWidth=1;
const line=(i,a,b,c,d)=>{x.strokeStyle=i%4?"#edf0f5":"#d3dae5";x.beginPath();x.moveTo(a,b);x.lineTo(c,d);x.stroke()};
for(const heavy of[false,true]){for(let i=Math.ceil(X0/step);i*step<=X1;i++)if(!(i%4)===heavy){const p=Math.round(sx(i*step))+.5;line(i,p,0,p,h)}
for(let i=Math.ceil(Y0/step);i*step<=Y1;i++)if(!(i%4)===heavy){const p=Math.round(sy(i*step))+.5;line(i,0,p,w,p)}}}
// Each maneuver is named where its dots are densest, and again on any other island holding a fair share of them.
function tags(w,h){const L=[];for(const c of C){const m=c.n;let P=at.filter(p=>p[2].g==m);const all=P.length,need=Math.max(8,all*.12);
for(let k=0;k<(m==NONE?1:4)&&P.length;k++){let best=null,n=0;for(const p of P){const q=P.filter(o=>Math.hypot(o[0]-p[0],o[1]-p[1])<45).length;if(q>n)n=q,best=p}
if(k?n<need:n<3)break;const Q=P.filter(o=>Math.hypot(o[0]-best[0],o[1]-best[1])<45),mean=i=>Q.reduce((a,o)=>a+o[i],0)/Q.length;L.push({m:`${c.i} ${c.n.replace(/ \\(.*/,"")}`.trim(),n,x:mean(0),y:mean(1)});
P=P.filter(o=>Math.hypot(o[0]-best[0],o[1]-best[1])>120)}}
x.font="bold 13px system-ui";x.textAlign="center";x.textBaseline="middle";const done=[];
for(const l of L.sort((a,b)=>b.n-a.n)){const W=x.measureText(l.m).width/2+5,H=10,cx=Math.min(Math.max(l.x,L0+W+2),w-R0-W-2);let spot=null;
for(let k=0;k<14&&!spot;k++){const y=l.y+(k%2?1:-1)*Math.ceil(k/2)*21;if(y>T0+H&&y<h-B0-H&&!done.some(d=>Math.abs(d.x-cx)<d.W+W&&Math.abs(d.y-y)<21))spot={m:l.m,x:cx,y,W}}
if(!spot)continue;done.push(spot);x.fillStyle="rgba(255,255,255,.86)";x.fillRect(cx-W,spot.y-H,2*W,2*H);x.fillStyle="#111";x.fillText(l.m,cx,spot.y)}
c.dataset.labels=JSON.stringify(done.map(d=>[d.m,Math.round(d.x),Math.round(d.y),Math.round(d.W)]))}
function key(){const n={},S=shown();for(const d of S)n[d.g]=(n[d.g]||0)+1;
$("key").replaceChildren(...C.map(({i:num,n:v})=>{const b=document.createElement("button"),i=document.createElement("i"),s=document.createElement("span"),k=document.createElement("span");
const any=listed.some(d=>d.g==v);i.style.background=any?hue(v):"#fff";if(!any)i.style.border="1px solid #aeb6c2",b.disabled=true;s.textContent=`${num} ${v}`;k.textContent=any?n[v]||0:"no examples";b.append(i,s,k);b.className=on===v?"on":"";b.onclick=()=>{on=on===v?null:v;key();draw()};return b}))}
function table(){const S=from(D),G=C.filter(c=>D.some(d=>d.g==c.n)),t=$("t");t.replaceChildren();
const row=(v,h)=>{const r=t.insertRow();v.forEach((q,i)=>{const e=document.createElement(h||!i?"th":"td");e.textContent=q||"";r.append(e)});return r};row(["Named as",...G.map(c=>c.n)],1);
for(const m of names){const R=S.filter(d=>d.m==m);if(!R.length)continue;const n=G.map(c=>R.filter(d=>d.g==c.n).length),r=row([m,...n]);n.forEach((q,i)=>{if(q){const s=q/R.length;r.cells[i+1].style.background=`rgba(43,123,186,${.1+.8*s})`;if(s>.6)r.cells[i+1].style.color="#fff"}})}}
function all(){on=null;key();draw();table()}$("src").onchange=all;$("grid").onchange=draw;onresize=draw;
c.onmousemove=e=>{let b=null,m=100;for(const p of at){const d=(p[0]-e.offsetX)**2+(p[1]-e.offsetY)**2;if(d<m)m=d,b=p}const t=$("tip");if(!b)return t.style.display="none";const d=b[2];
t.textContent=`${d.m}\\n${d.s}\\nGroup: ${tag(d.g).i} ${d.g}\\nLasts ${d.n} s${d.b===null?"":d.b?"\\nMarked Bad":"\\nMarked Good"}${d.u?"\\nUnlike every example":""}${d.f?"\\n"+d.f:""}`;t.style.display="block";t.style.left=Math.min(b[0]+12,c.clientWidth-t.offsetWidth-4)+"px";t.style.top=Math.min(b[1]+12,c.clientHeight-t.offsetHeight-4)+"px"};
c.onmouseleave=()=>$("tip").style.display="none";all();</script></html>"""


def labelled(folder):
    """Maneuvers label.py reported in AuraFlight and NGAFID flights."""
    known = {n: f for n, f, _ in aura_flights()} | {f"gats{p.stem}": load_gats(p) for p in ROOT.glob("[0-9]*.csv")}
    for path in sorted(Path(folder).glob("*.json")):
        if path.stem in known:
            f = known[path.stem]
            for m in json.loads(path.read_text())["maneuvers"]:
                g = f[(f.time >= m["start"]) & (f.time <= m["stop"])].reset_index(drop=True)
                if len(g) >= 10:
                    yield g, m["label"], m["challenge_label"], f"{path.stem} at {m['start']:.0f} s"


def main():
    warnings.filterwarnings("ignore")
    out, folder = Path(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else "data/labels_demo"
    clips = load()[0]
    known = examples(clips, np.random.default_rng(0))
    *_, kinds, _, bad = graded()
    marked = [i for i, c in enumerate(clips) if c[1] in SHAPE]
    assert [clips[i][1] for i in marked] == list(kinds)
    marks = dict(zip(marked, map(bool, bad)))
    # Spins and stalls found in NGAFID flights are already among the examples when an alert confirms them.
    real = [e for e in labelled(folder) if e[1] not in ("Spin", "Stall")]
    rows = [(f, TITLES.get(m, NAMES.get(m, m)), s, "") for f, m, _, s in known] + [(f, m, "AuraFlight and NGAFID (our labels)", at) for f, m, _, at in real]
    listed = np.array([challenge(e[1]) for e in known] + [e[2] for e in real]) != "None"
    groups = pickle.loads(GROUPS.read_bytes())
    flights = [r[0] for r in rows]
    group, far, _ = groups(flights)
    near = np.full((len(flights), 2), np.nan)
    near[listed] = TSNE(2, perplexity=35, init="pca", random_state=0).fit_transform(groups.space(groups.space.raw([f for f, k in zip(flights, listed) if k])))
    data = [{"m": m, "s": s, "g": group[i], "u": bool(far[i] > 1), "b": marks.get(i), "n": round(len(f) / HZ), "f": at, "t": near[i].round(2).tolist() if listed[i] else None}
            for i, (f, m, s, at) in enumerate(rows)]
    stalls = [CATALOG.index("Traffic Pattern Stall"), CATALOG.index("Power-On Stall")]
    names = [{"i": i, "n": n} for i, n in enumerate(CATALOG) if i and i not in stalls]
    names = sorted(names + [{"i": "/".join(map(str, stalls)), "n": STALL}], key=lambda c: int(str(c["i"]).split("/")[0])) + [{"i": "", "n": "None"}]
    out.write_text(PAGE.replace("__DATA__", json.dumps(data).replace("</", "<\\/")).replace("__CATALOG__", json.dumps(names)))
    print(listed.sum(), "maneuvers drawn in", out, "and", (~listed).sum(), "not on MIT's list left out of the graph;",
          (group[listed] == "None").sum(), "drawn in grey")


if __name__ == "__main__":
    main()
