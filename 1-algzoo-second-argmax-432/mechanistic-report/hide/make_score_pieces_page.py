"""Interactive page: inputs, full scores and the sum of chosen score pieces, for random quiet final states (2026-11-24).

The scores are an exact sum of ten pieces: one per mode of the resting map (nine) and one for neurons 4, 5, 9.
The page has a checkbox per piece; the third line of every panel is the sum of the ticked pieces.
Output: ../score_pieces_samples.html (Plotly inlined, works offline)
"""
import json

from plotly.offline import get_plotlyjs

from tape_common import *

N_STATES, PER_PAGE = 240, 12
x = sample(4000, 49)
st = prefix_stats(x, 9)
q = st["quiet"]
x, pS, pM = x[q][:N_STATES], st["pS"][q][:N_STATES], st["pM"][q][:N_STATES]
h = run(x)[:, 9]
full = h @ U.T
order = ["alt", "short", "h2", "h3", "level", "runner", "clock", "trans", "echo"]       # tape modes first
pieces = [h[:, ORD] @ projector([n]).T @ U[:, ORD].T for n in order] + [h[:, PULSE] @ U[:, PULSE].T]
assert np.abs(sum(pieces) - full).max() < 1e-6


def label(n):
    lam = LAM[n]
    ang = f" at {abs(np.degrees(np.angle(lam))):.1f}°" if IS_COMPLEX[n] else ""
    val = f"{lam.real:.3f}" if not IS_COMPLEX[n] else f"{abs(lam):.3f}"
    full_name = {"alt": "alternating", "short": "short clock", "h2": "second harmonic", "h3": "third harmonic",
                 "trans": "transient"}.get(n, n)
    return f"{full_name} ({val}{ang})"


data = {
    "x": np.round(x, 3).tolist(), "full": np.round(full, 2).tolist(),
    "pieces": np.round(np.stack(pieces, 1), 3).tolist(),                                  # (state, piece, entry)
    "pS": pS.tolist(), "pM": pM.tolist(),
    "labels": [label(n) for n in order] + ["neurons 4, 5, 9"],
    "tape": [True] * 4 + [False] * 6, "perPage": PER_PAGE,
}

PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Score pieces</title>
<style>
  body { font-family: system-ui, sans-serif; margin: 16px; background: #fff; color: #222; }
  h1 { font-size: 18px; margin: 0 0 6px; }
  p { margin: 4px 0 10px; max-width: 1100px; font-size: 14px; }
  #controls { position: sticky; top: 0; background: #fff; padding: 8px 0; border-bottom: 1px solid #ddd; z-index: 5; }
  #controls label { margin-right: 14px; font-size: 14px; white-space: nowrap; display: inline-block; }
  .group { margin-bottom: 4px; }
  .group b { font-size: 13px; margin-right: 8px; }
  button { margin-right: 6px; font-size: 13px; }
  #grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(400px, 1fr)); gap: 6px; margin-top: 8px; }
  .panel { height: 300px; }
  #summary { font-size: 14px; margin-left: 10px; }
</style></head><body>
<h1>Score pieces on random quiet final states</h1>
<p>Each panel is one quiet final state. Grey: the inputs (left axis). Blue: the full scores U&middot;h<sub>9</sub> (right axis).
Orange: the sum of the ticked pieces of the scores (right axis). The ten pieces add up to the full scores exactly.
In brackets: each mode's eigenvalue (size, and angle for a rotating pair). The grey bar marks the true runner-up.
With x8 and x9 hidden (inputs and scores), "right" and "wrong" are judged on the entries x0 to x7 only.</p>
<div id="controls">
  <div class="group"><b>Tape modes</b><span id="boxesTape"></span></div>
  <div class="group"><b>The rest</b><span id="boxesRest"></span></div>
  <button id="bTape">tape only</button><button id="bAll">all</button><button id="bNone">none</button>
  <button id="bPrev">&larr; previous states</button><button id="bNext">next states &rarr;</button>
  <label style="margin-left:8px"><input type="checkbox" id="hide89"> hide x8 and x9</label>
  <span id="summary"></span>
</div>
<div id="grid"></div>
<script>__PLOTLY__</script>
<script>
const D = __DATA__;
const nP = D.labels.length, per = D.perPage;
let page = 0;
const boxes = [];
D.labels.forEach((lab, k) => {
  const l = document.createElement('label'), c = document.createElement('input');
  c.type = 'checkbox'; c.checked = D.tape[k]; c.onchange = update;
  l.append(c, ' ' + lab); boxes.push(c);
  document.getElementById(D.tape[k] ? 'boxesTape' : 'boxesRest').append(l);
});
const grid = document.getElementById('grid');
for (let j = 0; j < per; j++) { const d = document.createElement('div'); d.className = 'panel'; d.id = 'p' + j; grid.append(d); }
const idx = [...Array(10).keys()];
const hide = document.getElementById('hide89'); hide.onchange = () => draw();
const cut = a => hide.checked ? a.slice(0, 8) : a;
const argmax = a => { a = cut(a); return a.indexOf(Math.max(...a)); };
function chosen(i) {
  const s = Array(10).fill(0);
  boxes.forEach((c, k) => { if (c.checked) D.pieces[i][k].forEach((v, e) => s[e] += v); });
  return s;
}
function title(i, s) {
  const f = argmax(D.full[i]), a = argmax(s);
  const w = (p) => p === D.pS[i] ? 'right' : 'wrong (x' + p + ')';
  return 'state ' + i + ': runner-up x' + D.pS[i] + ', max x' + D.pM[i] + ';  full: ' + w(f) + ',  chosen: ' + w(a);
}
function draw() {
  for (let j = 0; j < per; j++) {
    const i = page * per + j, el = document.getElementById('p' + j);
    if (i >= D.x.length) { Plotly.purge(el); continue; }
    const s = chosen(i);
    Plotly.react(el, [
      {x: cut(idx), y: cut(D.x[i]), name: 'input', mode: 'lines+markers', line: {color: '#444'}, yaxis: 'y'},
      {x: cut(idx), y: cut(D.full[i]), name: 'full score', mode: 'lines+markers', line: {color: '#1f77b4'}, marker: {symbol: 'square'}, yaxis: 'y2'},
      {x: cut(idx), y: cut(s), name: 'chosen pieces', mode: 'lines+markers', line: {color: '#d95f02'}, marker: {symbol: 'triangle-up'}, yaxis: 'y2'},
    ], {
      title: {text: title(i, s), font: {size: 12}}, margin: {l: 45, r: 45, t: 30, b: 35}, showlegend: false,
      legend: {orientation: 'h', x: 0, y: -0.15, font: {size: 10}},
      xaxis: {tickvals: cut(idx), title: {text: 'index of the input', font: {size: 11}}},
      yaxis: {title: {text: 'input', font: {size: 11}}, zeroline: true, zerolinecolor: '#ddd'},
      yaxis2: {title: {text: 'score', font: {size: 11, color: '#1f77b4'}}, overlaying: 'y', side: 'right', showgrid: false, zeroline: false},
      shapes: [{type: 'rect', xref: 'x', yref: 'paper', x0: D.pS[i] - 0.12, x1: D.pS[i] + 0.12, y0: 0, y1: 1, fillcolor: '#ddd', line: {width: 0}, layer: 'below'}],
    }, {displayModeBar: false, responsive: true});
  }
  let ok = 0;
  for (let i = 0; i < D.x.length; i++) ok += argmax(chosen(i)) === D.pS[i];
  document.getElementById('summary').textContent =
    'States ' + (page * per) + ' to ' + (Math.min(D.x.length, (page + 1) * per) - 1) + ' of ' + D.x.length +
    '.  The chosen pieces name the runner-up in ' + ok + ' of all ' + D.x.length + ' states (' + (100 * ok / D.x.length).toFixed(1) + '%).';
}
function update() { draw(); }
const setAll = f => { boxes.forEach((c, k) => c.checked = f(k)); draw(); };
document.getElementById('bTape').onclick = () => setAll(k => D.tape[k]);
document.getElementById('bAll').onclick = () => setAll(k => true);
document.getElementById('bNone').onclick = () => setAll(k => false);
const pages = Math.ceil(D.x.length / per);
document.getElementById('bNext').onclick = () => { page = (page + 1) % pages; draw(); };
document.getElementById('bPrev').onclick = () => { page = (page + pages - 1) % pages; draw(); };
draw();
</script></body></html>
"""
html = PAGE.replace("__PLOTLY__", get_plotlyjs()).replace("__DATA__", json.dumps(data))
(OUT / "score_pieces_samples.html").write_text(html, encoding="utf-8")
print("written", OUT / "score_pieces_samples.html", f"{len(html) / 1e6:.1f} MB")
