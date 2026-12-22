// Session 5: a convolution to draw on, output sizes, parameter counts, the shape walk and honest splits.
{
  /* 1. Convolution */
  const N = 16, KERNELS = {sx: [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], sy: [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], blur: Array(3).fill(Array(3).fill(1 / 9)), sharp: [[0, -1, 0], [-1, 5, -1], [0, -1, 0]]};
  let K = KERNELS.sx, img, at = [6, 5], brush = 1;
  const base = (x, y) => .12 + ((x * 7 + y * 13) % 5) * .025;
  const PRESET = {v: (x, y) => Math.exp(-((x - 5 - y * .35) ** 2) * .9), h: (x, y) => Math.exp(-((y - 6 - x * .15) ** 2) * .9), blob: (x, y) => +(Math.hypot(x - 8, y - 8) < 4), none: () => 0};
  const load = k => { img = Array.from({length: N}, (_, y) => Array.from({length: N}, (_, x) => Math.min(1, base(x, y) + .8 * PRESET[k](x, y)))); };
  const conv = (x, y) => K.reduce((s, r, j) => s + r.reduce((t, k, i) => t + k * img[y + j][x + i], 0), 0);
  const grey = v => { const g = Math.round(20 + 225 * Math.max(0, Math.min(1, v))); return `rgb(${g},${g},${g})`; };
  const signed = v => { const a = Math.min(1, Math.abs(v) / (K === KERNELS.sx || K === KERNELS.sy ? 3 : 1)); return v < 0 ? `rgba(226,73,44,${a})` : `rgba(90,59,230,${a})`; };
  const cells = (n, w, fill) => { const c = w / n; let s = ""; for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) s += `<rect x="${x * c}" y="${y * c}" width="${c + .4}" height="${c + .4}" fill="${fill(x, y)}"/>`; return s; };
  const drawIn = plotless($("#cin"), w => w, w => { const c = w / N; return cells(N, w, (x, y) => grey(img[y][x])) + `<rect x="${at[0] * c}" y="${at[1] * c}" width="${3 * c}" height="${3 * c}" fill="none" stroke="var(--orange)" stroke-width="4"/>`; });
  const drawOut = plotless($("#cout"), w => w, w => { const c = w / 14; return `<rect width="${w}" height="${w}" fill="#fff"/>` + cells(14, w, (x, y) => signed(conv(x, y))) + `<rect x="${at[0] * c}" y="${at[1] * c}" width="${c}" height="${c}" fill="none" stroke="var(--orange)" stroke-width="4"/>`; });
  const num = v => (Math.abs(v - Math.round(v)) < 1e-9 ? Math.round(v) : v.toFixed(2)).toString().replace("-", "−");
  const drawMath = plotless($("#cmath"), w => w * .8, (w, h) => { let s = ""; const c = w / 3, r = h / 3; for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) { const v = img[at[1] + j][at[0] + i];
    s += `<rect x="${i * c}" y="${j * r}" width="${c - 2}" height="${r - 2}" fill="${grey(v)}"/><text x="${(i + .5) * c}" y="${(j + .5) * r - 3}" text-anchor="middle" style="fill:${v > .5 ? "#16130f" : "#fff"}">${v.toFixed(2)}</text><text x="${(i + .5) * c}" y="${(j + .5) * r + 15}" text-anchor="middle" style="fill:${v > .5 ? "#16130f" : "#fff"};font-weight:700">× ${num(K[j][i])}</text>`; } return s; });
  const show = () => { drawIn(); drawOut(); drawMath(); $("#csum").textContent = "sum = " + num(+conv(...at).toFixed(2)); };
  const where = (svg, n, e) => { const r = svg.getBoundingClientRect(), f = v => Math.max(0, Math.min(n - 1, Math.floor(v * n))); return [f((e.clientX - r.left) / r.width), f((e.clientY - r.top) / r.height)]; };
  let drawing = false; const paint = e => { const [x, y] = where($("#cin"), N, e); if (e.type === "pointerdown") brush = img[y][x] > .6 ? .15 : 1; img[y][x] = brush; show(); };
  $("#cin").style.cssText += "touch-action:none;cursor:crosshair";
  $("#cin").onpointerdown = e => { drawing = true; $("#cin").setPointerCapture(e.pointerId); paint(e); }; $("#cin").onpointermove = e => { if (drawing) paint(e); }; $("#cin").onpointerup = $("#cin").onpointercancel = () => drawing = false;
  $("#cout").onpointermove = $("#cout").onpointerdown = e => { at = where($("#cout"), 14, e); show(); };
  load("v"); choose("#kernel", v => { K = KERNELS[v]; show(); }); choose("#preset", v => { load(v); show(); }); show();

  /* 2. Output size */
  const S = {w: 8, k: 3, p: 1, s: 1};
  const drawSlide = plotless($("#slide"), () => 74 + Math.max(1, Math.floor((S.w - S.k + 2 * S.p) / S.s) + 1) * 15, w => {
    const n = S.w + 2 * S.p, c = Math.min(46, w / n), out = Math.floor((n - S.k) / S.s) + 1; let s = "";
    for (let i = 0; i < n; i++) { const pad = i < S.p || i >= n - S.p; s += `<rect x="${i * c + 1.5}" y="2" width="${c - 3}" height="34" fill="${pad ? "none" : "var(--blue)"}" stroke="var(--ink)" ${pad ? 'stroke-dasharray="3 3"' : 'stroke-width="0"'}/><text x="${(i + .5) * c}" y="24" text-anchor="middle">${pad ? 0 : i - S.p + 1}</text>`; }
    for (let i = 0; i < out; i++) s += `<rect x="${i * S.s * c + 1.5}" y="${50 + i * 15}" width="${S.k * c - 3}" height="10" fill="var(--violet)"/>`;
    return s;
  });
  function showSize() { const n = S.w + 2 * S.p, out = Math.floor((n - S.k) / S.s) + 1; $("#osize").textContent = out; $("#unused").textContent = n - S.k - (out - 1) * S.s; drawSlide();
    $("#convcode").textContent = `nn.Conv2d(1, 16, kernel_size=${S.k}, padding=${S.p}, stride=${S.s})\n(${S.w} - ${S.k} + 2 * ${S.p}) // ${S.s} + 1   # ${out}`; }
  for (const k of ["w", "k", "p", "s"]) slider("#s" + k, v => v, v => { S[k] = v; showSize(); });

  /* 3. Parameters */
  let ci = 128, co = 256; const fmt = v => v >= 1e9 ? (v / 1e9).toFixed(1) + " billion" : v >= 1e6 ? (v / 1e6).toFixed(1) + " million" : v.toLocaleString("en-GB");
  function showParams() { const std = 9 * ci * co, dw = 9 * ci + ci * co, top = Math.max(std, dw);
    $("#pbars").innerHTML = [["Standard convolution", std, "violet"], ["Depthwise step", 9 * ci, "red"], ["Pointwise step", ci * co, "red"], ["Depthwise and pointwise", dw, "red"]].map(([n, v, c]) => `<div><span>${n}</span><i style="width:${100 * v / top}%;background:var(--${c})"></i><b>${fmt(v)}</b></div>`).join("")
      + `<p style="font-size:15px">A dense layer from every pixel of a 128 by 128 image with ${ci} channel${ci > 1 ? "s" : ""} to only ${co} outputs would need <b>${fmt(128 * 128 * ci * co)}</b> weights.</p>`;
    $("#pshare").textContent = (std / dw).toFixed(1); }
  choose("#cinput", v => { ci = +v; showParams(); }); choose("#coutput", v => { co = +v; showParams(); }); showParams();

  /* 4. Shape walk */
  $("#walktable tbody").innerHTML = [["Input", "(32, 1, 128, 128)", 0], ["Conv2d, ReLU", "(32, 16, 128, 128)", 160], ["MaxPool2d", "(32, 16, 64, 64)", 0], ["Conv2d, ReLU", "(32, 16, 64, 64)", 2320], ["MaxPool2d", "(32, 16, 32, 32)", 0], ["Flatten", "(32, 16384)", 0], ["Linear, ReLU", "(32, 32)", 524320], ["Linear", "(32, 6)", 198]]
    .map(([a, b, c]) => `<tr${c > 1e5 ? ' style="background:var(--pink)"' : ""}><td>${a}</td><td><code>${b}</code></td><td class="num-col">${c.toLocaleString("en-GB")}</td></tr>`).join("") + `<tr><td><b>Total</b></td><td></td><td class="num-col"><b>526,998</b></td></tr>`;

  /* 5. Specimens */
  let by = "tile"; const TEST = new Set([1, 6, 12, 17, 23, 30, 34, 41, 45, 52, 58, 61, 66, 73, 77, 80, 84, 89]);
  const isTest = (s, t) => by === "tile" ? TEST.has(s * 9 + t) : s === 3 || s === 7;
  const drawSpec = plotless($("#spec5"), w => { const c = w / 5; return 2 * c + 10; }, w => { const c = w / 5, t = (c - 18) / 3; let s = "";
    for (let k = 0; k < 10; k++) for (let i = 0; i < 9; i++) s += `<rect x="${(k % 5) * c + (i % 3) * t}" y="${Math.floor(k / 5) * c + Math.floor(i / 3) * t}" width="${t - 2}" height="${t - 2}" fill="var(--${isTest(k, i) ? "red" : "violet-2"})"/>`; return s; });
  const showSpec = () => { let n = 0; for (let k = 0; k < 10; k++) { const m = [...Array(9).keys()].filter(i => isTest(k, i)).length; n += m > 0 && m < 9; } $("#both").textContent = n; drawSpec(); };
  choose("#tiles", v => { by = v; showSpec(); }); showSpec();
}
