"""Interactive figures inside the notebooks: figures of the workshop website, and replays of a training run.

``web_figure`` shows one figure of the website, so it needs the site to be online. The ``replay_*`` functions
draw what the participant's own network did at every step. They contain everything they need.

Each figure lives in its own ``<iframe>``, so its styles and scripts cannot disturb the notebook.
"""

from __future__ import annotations

import base64
import html
import io
import json
import math
import urllib.request
from typing import Mapping, Optional, Sequence, Union

import numpy as np
from IPython.display import HTML, display

__all__ = ['web_figure', 'replay_fit', 'replay_images', 'replay_classes', 'WEBSITE']

WEBSITE = 'https://cldiego.github.io/uom_fse_dl_workshop/'
MAX_FRAMES = 101                                        # more steps than this are thinned out

# Makes the frame exactly as tall as the figure inside it.
_FIT = """<script>{
  const figure = document.getElementById(FIGURE);
  const fit = () => { if (window.frameElement) frameElement.style.height = Math.ceil(figure.getBoundingClientRect().bottom + 17) + "px"; };
  new ResizeObserver(fit).observe(figure); fit();
}</script>"""


def _show(page: str, title: str, height: int) -> None:
    source = html.escape(page).encode('ascii', 'xmlcharrefreplace').decode()
    display(HTML(f'<div><iframe title="{html.escape(title)}" srcdoc="{source}" style="width:100%;max-width:1000px;'
                 f'height:{height}px;border:1px solid #c9c2b2;background:#f6f2e8"></iframe></div>'))


# ------------------------------------------------------------------ website figures
def web_figure(page: str, figure: str, height: int = 640) -> None:
    """Show one interactive figure of the workshop website.

    Args:
        page: Page name, for example ``'cnn'`` for ``sessions/cnn.html``.
        figure: The id of the figure on that page, for example ``'fig-convolution'``.
        height: Height in pixels until the figure has measured itself.
    """
    url = f'{WEBSITE}sessions/{page}.html'
    try:
        with urllib.request.urlopen(url, timeout=10) as response:
            source = response.read().decode('utf-8')
    except OSError:                                     # no connection, or the site is down
        display(HTML(f'The figure did not load. <a href="{url}#{figure}" target="_blank">Open it on the website</a>.'))
        return
    if f'id="{figure}"' not in source:
        raise ValueError(f'There is no figure {figure!r} on {url}')
    head = (f'<base href="{url}" target="_blank"><style>html{{overflow:hidden}} .off,.toslide{{display:none!important}} '
            '.spread{border:0} .in{display:block!important;padding:16px!important}</style>')
    # Hide everything on the page except the figure
    only = f"""<script>
      for (let e = document.getElementById("{figure}"); e !== document.body; e = e.parentElement)
        for (const other of e.parentElement.children) if (other !== e) other.classList.add("off");
    </script>"""
    source = source.replace('<head>', '<head>' + head, 1)
    source = source.replace('</body>', only + _FIT.replace('FIGURE', json.dumps(figure)) + '</body>', 1)
    _show(source, figure, height)


# ------------------------------------------------------------------ replays
def _numbers(values) -> list:
    """Floats with five significant digits. Values that are not finite become null."""
    values = values.detach().cpu().numpy() if hasattr(values, 'detach') else np.asarray(values, dtype=float)
    return [float(f'{v:.5g}') if math.isfinite(v) else None for v in values.ravel().tolist()]


def _thin(n: int) -> list:
    """Indices of at most ``MAX_FRAMES`` of n steps, always with the first and the last."""
    return sorted(set(np.linspace(0, n - 1, min(n, MAX_FRAMES)).round().astype(int).tolist()))


def _replay(kind: str, data: dict, curves: Union[Sequence, Mapping[str, Sequence]], n_frames: int, *, title: str,
            y_label: str, step_name: str, first_step: int, log_y: bool, height: int) -> None:
    curves = curves if isinstance(curves, Mapping) else {y_label: curves}
    lengths = {name: len(values) for name, values in curves.items()}
    if n_frames == 0 or set(lengths.values()) != {n_frames}:
        raise ValueError(f'Every curve needs one value per recorded step: {n_frames} steps, curves {lengths}')
    keep = _thin(n_frames)
    data = dict(data, kind=kind, steps=[i + first_step for i in keep], yLabel=y_label, stepName=step_name, log=log_y,
                curves={name: [row[i] for i in keep] for name, row in ((n, _numbers(v)) for n, v in curves.items())})
    data['frames'] = [data['frames'][i] for i in keep]
    page = (_PAGE.replace('SITE_URL', WEBSITE).replace('FIGURE_TITLE', html.escape(title))
            .replace('FIT_SCRIPT', _FIT.replace('FIGURE', '"replay"'))
            .replace('REPLAY_DATA', json.dumps(data).replace('</', '<\\/')))
    _show(page, title, height)


def replay_fit(x, y, grid, frames: Sequence, losses, *, title: str = 'Your training, step by step', x_label: str = 'x',
               y_label: str = 'y', log_x: bool = False, loss_label: str = 'loss', step_name: str = 'step',
               first_step: int = 0) -> None:
    """Replay how a curve moved towards the data.

    Args:
        x, y: The measured points.
        grid: Where the model was evaluated.
        frames: One array of predictions on ``grid`` for every recorded step.
        losses: One loss per recorded step, or ``{name: losses}`` for several curves.
    """
    frames = [_numbers(f) for f in frames]
    data = dict(x=_numbers(x), y=_numbers(y), grid=_numbers(grid), frames=frames, xName=x_label, yName=y_label, logX=log_x)
    _replay('fit', data, losses, len(frames), title=title, y_label=loss_label, step_name=step_name,
            first_step=first_step, log_y=True, height=520)


def _picture(values, vmin: float, vmax: float, cmap: str) -> str:
    """A ``(H, W)`` array, or a ``(3, H, W)`` photo, as the address of a small PNG."""
    from matplotlib import colormaps
    from PIL import Image
    from .se06_plots import _photo
    if hasattr(values, 'detach') and values.ndim == 3 and len(values) == 3:
        values = _photo(values).transpose(2, 0, 1)      # a colour photo, normalised or not
    else:
        values = np.asarray(values.detach().cpu() if hasattr(values, 'detach') else values, dtype=float)
        values = np.nan_to_num((values - vmin) / (vmax - vmin)).clip(0, 1)
    if values.ndim == 3 and len(values) == 1:
        values = values[0]
    if values.ndim == 2 and cmap != 'gray':
        values = colormaps[cmap](values)[..., :3].transpose(2, 0, 1)
    pixels = (values * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    image = Image.fromarray(pixels if pixels.ndim == 2 else pixels.transpose(1, 2, 0))
    if max(image.size) > 256:
        image.thumbnail((256, 256))
    image.save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buffer.getvalue()).decode()


def replay_images(still: Mapping[str, object], moving: Mapping[str, Sequence], curves, *, vmin: float = 0, vmax: float = 1,
                  cmap: str = 'gray', title: str = 'Your training, step by step', y_label: str = 'loss', log_y: bool = True,
                  step_name: str = 'epoch', first_step: int = 1) -> None:
    """Replay how the output images of a network changed.

    Args:
        still: ``{name: image}``, images that stay the same, such as the input. ``(H, W)``, or a
            photo as a ``(3, H, W)`` tensor, which may be ImageNet-normalised.
        moving: ``{name: images}``, one image per recorded step.
        curves: One value per recorded step, or ``{name: values}``.
        vmin, vmax, cmap: The range of the images, and the colour map for images with one channel.
    """
    counts = {len(images) for images in moving.values()}
    if len(counts) != 1:
        raise ValueError(f'The moving images need the same number of steps, not {sorted(counts)}')
    n = counts.pop()
    wanted = set(_thin(n)) if n else set()
    draw = lambda image: _picture(image, vmin, vmax, cmap)
    frames = [[draw(images[i]) for images in moving.values()] if i in wanted else None for i in range(n)]
    data = dict(still=[[name, draw(image)] for name, image in still.items()], moving=list(moving), frames=frames)
    _replay('images', data, curves, n, title=title, y_label=y_label, step_name=step_name, first_step=first_step,
            log_y=log_y, height=640)


def replay_classes(images: Sequence, names: Sequence[str], frames: Sequence, curves, *, title: str = 'Your training, step by step',
                   y_label: str = 'loss', log_y: bool = True, step_name: str = 'epoch', first_step: int = 1) -> None:
    """Replay the predictions of a classifier for one image of each class.

    Args:
        images: One image per class, in the order of ``names``.
        names: Class names.
        frames: For every recorded step, the scores (logits) with the shape ``(len(names), len(names))``.
        curves: One value per recorded step, or ``{name: values}``.
    """
    probabilities = []
    for scores in frames:
        scores = np.asarray(scores.detach().cpu() if hasattr(scores, 'detach') else scores, dtype=float)
        if scores.shape != (len(names), len(names)):
            raise ValueError(f'Expected scores of shape {(len(names), len(names))}, got {scores.shape}')
        scores = np.exp(scores - scores.max(axis=1, keepdims=True))
        probabilities.append((scores / scores.sum(axis=1, keepdims=True)).round(3).tolist())
    arrays = [np.asarray(image, dtype=float) for image in images]
    data = dict(names=list(names), frames=probabilities,
                images=[_picture(a, a.min(), a.max() if a.max() > a.min() else a.min() + 1, 'gray') for a in arrays])
    _replay('classes', data, curves, len(probabilities), title=title, y_label=y_label, step_name=step_name,
            first_step=first_step, log_y=log_y, height=720)


# The page of a replay. It looks like the website and works without it: only the fonts come from there.
_PAGE = r"""<!DOCTYPE html><html lang="en-GB"><head><meta charset="utf-8"><style>
@font-face{font-family:Archivo;src:url(SITE_URLassets/fonts/archivo-latin.woff2) format("woff2");font-weight:100 900;font-display:swap}
:root{color-scheme:light;--ink:#16130f;--ink-2:#4b463f;--paper:#f6f2e8;--rule:#c9c2b2;--violet:#5a3be6;--violet-2:#c9befb;--red:#e2492c}
*{box-sizing:border-box;min-width:0} html{overflow:hidden}
body{margin:0;padding:16px;background:var(--paper);color:var(--ink);font:15px/1.45 Archivo,"Helvetica Neue",Arial,sans-serif}
figure,h2,h3{margin:0} h2{font-size:20px;line-height:1.2;margin-bottom:14px} h3{font-size:15px;line-height:1.3;margin-bottom:6px}
.bar{display:flex;flex-wrap:wrap;gap:10px 22px;align-items:end;margin-bottom:16px}
button{font:inherit;font-weight:600;min-height:44px;min-width:92px;padding:8px 16px;border:1.5px solid var(--ink);background:var(--ink);color:var(--paper);cursor:pointer}
button:hover{background:var(--violet)} :focus-visible{outline:3px solid var(--violet);outline-offset:2px}
label{display:grid;gap:4px;flex:1 1 170px;font-weight:600} output{float:right;font-variant-numeric:tabular-nums}
input{width:100%;height:32px;margin:0;accent-color:var(--violet);cursor:pointer}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:20px 24px}
.pictures{display:grid;gap:16px;margin-bottom:18px} .pictures img{display:block;width:100%;image-rendering:pixelated;border:1px solid var(--rule)}
.classes{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:16px 24px;margin-bottom:18px}
.card{display:grid;grid-template-columns:92px 1fr;gap:0 12px} .card h3{grid-column:1/3} .card img{width:92px;height:92px}
.row{display:grid;grid-template-columns:92px 1fr;gap:6px;align-items:center;font-size:12px;line-height:15px} .row span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.row i{display:block;height:9px;background:var(--violet-2)} .row.true{font-weight:700} .row.true i{background:var(--violet)} .row.wrong i{background:var(--red)}
svg{display:block;width:100%} svg text{font:13px Archivo,"Helvetica Neue",Arial,sans-serif;fill:var(--ink-2)}
.key{display:flex;flex-wrap:wrap;gap:4px 20px;margin-top:4px;font-size:14px;font-variant-numeric:tabular-nums}
.key i{display:inline-block;width:22px;height:0;border-top:3px solid;margin-right:7px;vertical-align:middle}
</style></head><body><figure id="replay"><h2>FIGURE_TITLE</h2>
<div class="bar"><button type="button" id="play">Play</button><label for="t"><span><span id="unit"></span> <output id="now"></output></span><input type="range" id="t" min="0" step="1"></label></div>
<div id="body"></div></figure>
<script>{
  const D = REPLAY_DATA, $ = id => document.getElementById(id), last = D.frames.length - 1;
  const esc = s => s.replace(/&/g, "&amp;").replace(/</g, "&lt;"), known = a => a.filter(v => v !== null);
  const COLOURS = ["var(--violet)", "var(--red)", "var(--ink)"], DASH = ["", "7 5", "2 4"];
  let i = 0, timer = 0; const draws = [];

  // A chart with axes. draw(X, Y) returns the marks.
  const ticks = (lo, hi) => { const raw = (hi - lo) / 5.5, p = 10 ** Math.floor(Math.log10(raw)), s = [1, 2, 5, 10].find(k => k * p >= raw) * p, out = [];
    for (let k = Math.ceil(lo / s - 1e-9); k * s <= hi * (1 + 1e-9); k++) out.push([k * s, (+(k * s).toPrecision(6)).toLocaleString("en-GB", {maximumFractionDigits: 6})]); return out; };
  const logTicks = (lo, hi) => { const every = Math.max(1, Math.ceil((hi - lo) / 5)), out = []; for (let k = Math.ceil(lo); k <= hi; k += every) out.push([k, Math.abs(k) > 4 ? "1e" + k : (+(10 ** k).toPrecision(1)).toLocaleString("en-GB", {maximumFractionDigits: 4})]); return out; };
  function chart(svg, height, [x0, x1], [y0, y1], xTicks, yTicks, xName, yName, draw) {
    const render = () => { const w = svg.clientWidth; if (!w) return; const l = 54, r = 16, t = 26, b = 44, h = height;
      const X = v => l + (w - l - r) * (v - x0) / (x1 - x0), Y = v => Math.max(-9e3, Math.min(9e3, h - b - (h - t - b) * (v - y0) / (y1 - y0)));
      svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.style.height = h + "px";
      svg.innerHTML = `<clipPath id="${svg.id}-c"><rect x="${l - 7}" y="${t - 5}" width="${w - l - r + 15}" height="${h - t - b + 10}"/></clipPath>`
        + yTicks.map(([v, s]) => `<path d="M${l} ${Y(v)}H${w - r}" stroke="var(--rule)"/><text x="${l - 8}" y="${Y(v) + 4}" text-anchor="end">${s}</text>`).join("")
        + xTicks.map(([v, s]) => `<path d="M${X(v)} ${h - b}v5" stroke="var(--ink)"/><text x="${X(v)}" y="${h - b + 19}" text-anchor="middle">${s}</text>`).join("")
        + `<path d="M${l} ${h - b}H${w - r}" stroke="var(--ink)"/><text x="4" y="13">${esc(yName)}</text><text x="${w - r}" y="${h - 5}" text-anchor="end">${esc(xName)}</text><g clip-path="url(#${svg.id}-c)">${draw(X, Y)}</g>`; };
    new ResizeObserver(render).observe(svg); draws.push(render);
  }
  // A line that is interrupted where the value is missing
  const line = pts => { let on = false, d = ""; for (const p of pts) { if (!p) { on = false; continue; } d += (on ? "L" : "M") + p.map(v => v.toFixed(1)).join(" "); on = true; } return d; };

  // The left or upper part: what the network does at step i
  const curveBox = `<div><svg id="curve" role="img" aria-label="${esc(D.yLabel)} at every ${esc(D.stepName)}"></svg><div class="key" id="key"></div></div>`;
  if (D.kind === "fit") {
    $("body").innerHTML = `<div class="two"><div><svg id="fit" role="img" aria-label="The measurements, and the prediction at this ${esc(D.stepName)}"></svg></div>${curveBox}</div>`;
    const f = D.logX ? Math.log10 : v => v, xs = D.x.map(f), gs = D.grid.map(f), pad = (a, k) => { const lo = Math.min(...a), hi = Math.max(...a), d = (hi - lo || 1) * k; return [lo - d, hi + d]; };
    const xr = pad([...xs, ...gs], .02), yr = pad(D.y, .25);
    const xTicks = D.logX ? [100, 200, 500, 1000, 2000, 5000, 10000, 20000].filter((v, k) => f(v) >= xr[0] && f(v) <= xr[1] && k % 2).map(v => [f(v), v.toLocaleString("en-GB")]) : ticks(...xr);
    chart($("fit"), 320, xr, yr, xTicks, ticks(...yr), D.xName, D.yName, (X, Y) =>
      `<path d="${line(D.frames[i].map((v, k) => v === null ? null : [X(gs[k]), Y(v)]))}" fill="none" stroke="var(--violet)" stroke-width="4"/>`
      + xs.map((x, k) => `<circle cx="${X(x)}" cy="${Y(D.y[k])}" r="5" fill="var(--ink)" stroke="var(--paper)" stroke-width="2"/>`).join(""));
  } else if (D.kind === "images") {
    const all = [...D.still.map(s => s[0]), ...D.moving];
    $("body").innerHTML = `<div class="pictures" style="grid-template-columns:repeat(auto-fit,minmax(min(100%,${Math.max(140, Math.floor(700 / all.length))}px),1fr))">`
      + all.map((name, k) => `<div><h3>${esc(name)}</h3><img id="p${k}" alt="${esc(name)}"></div>`).join("") + `</div>` + curveBox;
    D.still.forEach(([, src], k) => $("p" + k).src = src);
    draws.push(() => D.frames[i].forEach((src, k) => $("p" + (D.still.length + k)).src = src));
  } else {
    $("body").innerHTML = `<div class="classes">` + D.names.map((name, c) => `<div class="card"><h3>${esc(name)}</h3><img src="${D.images[c]}" alt="Example of ${esc(name)}"><div>`
      + D.names.map((other, k) => `<div class="row${k === c ? " true" : ""}" id="r${c}-${k}"><span>${esc(other)}</span><i></i></div>`).join("") + `</div></div>`).join("") + `</div>` + curveBox;
    draws.push(() => D.frames[i].forEach((p, c) => { const top = p.indexOf(Math.max(...p));
      p.forEach((v, k) => { const row = $(`r${c}-${k}`); row.lastChild.style.width = Math.max(1, 100 * v) + "%"; row.classList.toggle("wrong", k === top && k !== c); }); }));
  }

  // The curves
  const names = Object.keys(D.curves), g = D.log ? v => Math.log10(Math.max(v, 1e-12)) : v => v;
  const values = known(names.flatMap(n => D.curves[n])).map(g); if (!values.length) values.push(0);
  let lo = Math.min(...values), hi = Math.max(...values); const m = (hi - lo || 1) * .06; lo -= m; hi += m;
  const powers = D.log ? logTicks(lo, hi) : [], yTicks = !D.log ? ticks(lo, hi) : powers.length > 1 ? powers
    : ticks(10 ** lo, 10 ** hi).filter(([v]) => v > 0).map(([v, s]) => [g(v), s]);
  const s0 = D.steps[0], s1 = Math.max(D.steps[last], s0 + 1);
  chart($("curve"), D.kind === "fit" ? 320 : 230, [s0, s1], [lo, hi], ticks(s0, s1).filter(([v]) => Number.isInteger(v)), yTicks, D.stepName[0].toUpperCase() + D.stepName.slice(1), D.yLabel + (D.log ? " (log scale)" : ""), (X, Y) =>
    names.map((n, c) => { const pts = D.curves[n].map((v, k) => v === null ? null : [X(D.steps[k]), Y(g(v))]), dash = `stroke-dasharray="${DASH[c % 3]}"`;
      return `<path d="${line(pts)}" fill="none" stroke="${COLOURS[c % 3]}" stroke-width="2.5" opacity=".28" ${dash}/><path d="${line(pts.slice(0, i + 1))}" fill="none" stroke="${COLOURS[c % 3]}" stroke-width="3" ${dash}/>`
        + (pts[i] ? `<circle cx="${pts[i][0]}" cy="${pts[i][1]}" r="6" fill="${COLOURS[c % 3]}" stroke="var(--paper)" stroke-width="2"/>` : ""); }).join(""));
  const say = v => v === null ? "not a number: it diverged" : Math.abs(v) >= 1e5 ? v.toExponential(1) : Math.abs(v) >= 100 ? Math.round(v).toLocaleString("en-GB") : v.toPrecision(3);
  draws.push(() => $("key").innerHTML = names.map((n, c) => `<span><i style="border-color:${COLOURS[c % 3]};border-top-style:${["solid", "dashed", "dotted"][c % 3]}"></i>${esc(n)}: <b>${say(D.curves[n][i])}</b></span>`).join(""));

  const show = k => { i = k; $("t").value = k; $("now").textContent = D.steps[k]; draws.forEach(d => d()); };
  const stop = () => { clearInterval(timer); timer = 0; $("play").textContent = "Play"; };
  $("unit").textContent = D.stepName[0].toUpperCase() + D.stepName.slice(1); $("t").max = last;
  $("t").oninput = () => { stop(); show(+$("t").value); };
  $("play").onclick = () => { if (timer) return stop(); if (i === last) show(0); $("play").textContent = "Pause";
    timer = setInterval(() => i < last ? show(i + 1) : stop(), Math.max(60, Math.min(350, 6000 / (last + 1)))); };
  show(0);
}</script>FIT_SCRIPT</body></html>"""
