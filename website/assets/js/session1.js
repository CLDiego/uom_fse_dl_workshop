// Session 1: tensor shapes, heart rate, autograd, gradient descent and batches.
{
  const fmt = s => s.length === 1 ? `(${s[0]},)` : `(${s.join(", ")})`;

  /* 1. Shapes */
  const START = [200, 200];
  const last2 = f => s => [...s.slice(0, -2), ...f(s.slice(-2))];
  const OPS = [
    ["x[..., 40:160, 20:180]", s => s.length > 1 && s.at(-2) >= 160 && s.at(-1) >= 180, last2(() => [120, 160])],
    ["x[..., ::2, ::2]", s => s.length > 1 && s.at(-2) > 9 && s.at(-1) > 9, last2(([h, w]) => [Math.ceil(h / 2), Math.ceil(w / 2)])],
    ["x.unsqueeze(0)", s => s.length < 5, s => [1, ...s]],
    ["x.unsqueeze(1)", s => s.length < 5, s => [s[0], 1, ...s.slice(1)]],
    ["torch.stack([x] * 32)", s => s.length < 5 && !s.includes(32), s => [32, ...s]],
    ["x.squeeze(0)", s => s.length > 1 && s[0] === 1, s => s.slice(1)],
    ["x.mean(dim=0)", s => s.length > 1, s => s.slice(1)],
    ["x.flatten()", s => s.length > 1, s => [s.reduce((a, b) => a * b)]],
  ];
  let steps = [];
  const shapeNow = () => steps.reduce((s, i) => OPS[i][2](s), START);
  const drawBlocks = plotless($("#blocks"), 170, (w, h) => {
    const s = shapeNow(), hw = s.length > 1 ? s.slice(-2) : [6, s[0]], lead = s.length > 1 ? s.slice(0, -2) : [];
    const n = lead.reduce((a, b) => a * b, 1), shown = Math.min(n, 10), k = Math.min(110 / Math.max(hw[0], 1), 200 / hw[1]), bw = Math.max(5, hw[1] * k), bh = Math.max(5, hw[0] * k), gap = Math.min(16, (w - bw - 130) / Math.max(1, shown));
    return Array.from({length: shown}, (_, i) => `<rect x="${4 + (shown - 1 - i) * gap}" y="${8 + (shown - 1 - i) * 3}" width="${bw}" height="${bh}" fill="var(--orange)" stroke="var(--ink)" stroke-width="1.5"/>`).join("")
      + `<text class="lab" x="4" y="${h - 8}">${n > 1 ? `${n} layers of ${hw.join(" by ")}` : s.length > 1 ? `1 layer of ${hw.join(" by ")}` : `${s[0].toLocaleString("en-GB")} numbers in a row`}</text>`;
  });
  function showShape() {
    const s = shapeNow(); $("#shape").textContent = fmt(s);
    $("#ops").innerHTML = OPS.map(([code, ok], i) => `<button type="button" class="btn" data-i="${i}"${ok(s) ? "" : " disabled"}>${code}</button>`).join("");
    $("#history").innerHTML = `<span class="c"># x is one image: (200, 200)</span>\n` + (steps.length ? steps.map(i => `x = ${OPS[i][0]}`).join("\n") : "");
    const goal = fmt(s) === "(32, 1, 200, 200)", ok = s.length === 4 && s[1] === 1, v = $("#ready");
    v.style.setProperty("--c", ok ? "var(--green)" : "var(--shade)");
    v.innerHTML = goal ? "<b>That is the batch</b>32 images, 1 channel, 200 by 200 pixels." : ok ? "<b>A network accepts this</b>Batch, channels, height and width are all there."
      : `<b>Not ready for a network</b>${s.length < 4 ? `It has ${s.length} dimension${s.length > 1 ? "s" : ""}, and a network for images expects 4.` : s.length > 4 ? "It has 5 dimensions. Remove one." : `Position 1 is the channel. It should be 1 for a grey image, and it is ${s[1]}.`}`;
    drawBlocks();
  }
  $("#ops").onclick = e => { const b = e.target.closest("button"); if (b) { steps.push(+b.dataset.i); showShape(); $("#ops").querySelector(`[data-i="${b.dataset.i}"]`).focus(); } };
  $("#undo").onclick = () => { steps.pop(); showShape(); };
  $("#clear").onclick = () => { steps = []; showShape(); };
  showShape();

  /* 2. Heart rate */
  let who = "normal", ms = 50, rms = [], freq = [], power = [], peak = 0;
  function analyse() {
    const e = HEART[who], L = Math.round(ms / 5), hop = Math.max(1, Math.floor(L / 2)); rms = [];
    for (let i = 0; i + L <= e.length; i += hop) { let s = 0; for (let j = i; j < i + L; j++) s += e[j] ** 2; rms.push(Math.sqrt(s / L) / 1e4); }
    const n = rms.length, mean = rms.reduce((a, b) => a + b) / n, T = n * hop * .005; freq = []; power = [];
    for (let k = 1; k / T < 3.6 && k <= n / 2; k++) { let a = 0, b = 0; rms.forEach((v, i) => { const t = 2 * Math.PI * k * i / n; a += (v - mean) * Math.cos(t); b += (v - mean) * Math.sin(t); }); freq.push(k / T); power.push(Math.hypot(a, b)); }
    const top = Math.max(...power); power = power.map(p => p / top);
    peak = freq.reduce((best, f, i) => f > .7 && f < 3 && (best < 0 || power[i] > power[best]) ? i : best, -1);
    $("#bpm").textContent = Math.round(60 * freq[peak]);
    $("#nframes").textContent = fmt([n, L * 20]); $("#nrms").textContent = fmt([n]);
  }
  const drawLoud = plot($("#loud"), {height: 220, x: [0, 6], y: [0, 1], xTicks: [[0], [2], [4], [6]], yTicks: [[0, "0"], [1, "max"]], xLabel: "Time (s)", yLabel: ""}, p => {
    const hop = Math.max(1, Math.floor(Math.round(ms / 5) / 2)) * .005, top = Math.max(...rms);
    const pts = rms.map((v, i) => [p.X(i * hop + ms / 2000), p.Y(.95 * v / top)]);
    p.inside.innerHTML = `<rect x="${p.X(.5)}" y="${p.Y(1)}" width="${p.X(ms / 1000) - p.X(0)}" height="${p.Y(0) - p.Y(1)}" fill="var(--orange)" opacity=".55"/><path d="${path(pts)}" fill="none" stroke="var(--violet)" stroke-width="2.5"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(.5)}" y="${p.Y(1) - 8}">one frame</text>`;
  });
  const drawSpec = plot($("#spec"), {height: 220, x: [0, 3.5], y: [0, 1.08], xTicks: [[0], [1], [2], [3]], yTicks: [[0, "0"], [1, "max"]], xLabel: "Frequency (Hz)", yLabel: ""}, p => {
    p.inside.innerHTML = freq.map((f, i) => `<path d="M${p.X(f)} ${p.Y(0)}V${p.Y(power[i])}" stroke="var(--${i === peak ? "red" : "violet"})" stroke-width="${i === peak ? 5 : 3}"/>`).join("");
    p.over.innerHTML = `<text class="lab" x="${p.X(freq[peak]) + 9}" y="${p.Y(power[peak]) + 6}">${freq[peak].toFixed(2)} Hz = ${Math.round(60 * freq[peak])} per minute</text>`;
  });
  const showHeart = () => { analyse(); drawLoud(); drawSpec(); };
  choose("#who", v => { who = v; showHeart(); });
  slider("#frame", v => v + " ms", v => { ms = v; showHeart(); });

  /* 3. Autograd */
  let v0 = 10; const K = 1.225 * .9 * .5, F = v => .5 * K * v * v;
  const drawDrag = plot($("#drag"), {height: 380, x: [0, 22], y: [0, 130], xTicks: [[0], [5], [10], [15], [20]], yTicks: [[0], [50], [100]], xLabel: "Speed (m/s)", yLabel: "Drag (N)"}, p => {
    const g = K * v0, at = v => F(v0) + g * (v - v0);
    p.inside.innerHTML = `<path d="${path([0, 22].map(v => [p.X(v), p.Y(at(v))]))}" stroke="var(--red)" stroke-width="3" stroke-dasharray="8 6"/>
      <path d="${path(Array.from({length: 45}, (_, i) => [p.X(i / 2), p.Y(F(i / 2))]))}" fill="none" stroke="var(--violet)" stroke-width="4"/><circle cx="${p.X(v0)}" cy="${p.Y(F(v0))}" r="8" fill="var(--red)" stroke="var(--paper)" stroke-width="2"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(v0) - 14}" y="${p.Y(F(v0)) - 12}" text-anchor="end">slope ${g.toFixed(2)}</text>`;
  });
  slider("#speed", v => v + " m/s", v => { v0 = v; $("#force").textContent = F(v).toFixed(1); $("#grad").textContent = (K * v).toFixed(2); drawDrag(); });

  /* 4. Gradient descent on the drag coefficient */
  const noise = [.3, -1.1, .8, -.2, 1.3, -.7, .1, .9, -1.4, .5, -.4, 1.0, -.6, .2, -.9, 1.1, -.3, .6, -.8, .1];
  const V = noise.map((_, i) => 5 + 20 * i / 19), q = V.map(v => .5 * 1.225 * v * v * .5), D = q.map((x, i) => x * .82 * (1 + .05 * noise[i]));
  let track = [];
  function learn(lr) {
    let c = .1; track = [c];
    for (let i = 0; i < 200; i++) { c -= lr * q.reduce((s, x, j) => s + 2 * (x * c - D[j]) * x, 0) / 20; track.push(c); if (Math.abs(c) > 1e6) break; }
    $("#cd").textContent = Math.abs(c) > 1e3 ? "diverged" : c.toFixed(2); drawHist(); drawFitDrag();
  }
  const drawFitDrag = plot($("#fitdrag"), {height: 340, x: [4, 26], y: [0, 190], xTicks: [[5], [15], [25]], yTicks: [[0], [50], [100], [150]], xLabel: "Speed (m/s)", yLabel: "Drag (N)"}, p => {
    const c = track.at(-1);
    p.inside.innerHTML = (Math.abs(c) < 1e3 ? `<path d="${path(V.map((v, i) => [p.X(v), p.Y(q[i] * c)]))}" fill="none" stroke="var(--violet)" stroke-width="4"/>` : "")
      + V.map((v, i) => `<circle cx="${p.X(v)}" cy="${p.Y(D[i])}" r="5" fill="var(--ink)" stroke="var(--paper)" stroke-width="2"/>`).join("");
  });
  const drawHist = plot($("#hist"), {height: 340, x: [0, 200], y: [0, 1.6], xTicks: [[0], [100], [200]], yTicks: [[0, "0"], [.5], [1], [1.5]], xLabel: "Step", yLabel: "Estimated drag coefficient"}, p => {
    p.inside.innerHTML = `<path d="M${p.X(0)} ${p.Y(.82)}H${p.X(200)}" stroke="var(--red)" stroke-width="2.5" stroke-dasharray="8 6"/><path d="${path(track.map((c, i) => [p.X(i), p.Y(Math.max(-9, Math.min(9, c)))]))}" fill="none" stroke="var(--violet)" stroke-width="3.5"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(200)}" y="${p.Y(.82) - 9}" text-anchor="end">true value</text>`;
  });
  choose("#rate", v => learn(+v)); learn(1e-5);

  /* 5. Batches */
  let size = 256;
  const drawDeal = plotless($("#deal"), 150, (w, h) => {
    const n = Math.ceil(8000 / size), rows = n > 60 ? 5 : n > 20 ? 3 : 2, per = Math.ceil(n / rows), cw = w / per, ch = (h - 6) / rows;
    return Array.from({length: n}, (_, i) => { const part = i === n - 1 ? (8000 - size * (n - 1)) / size : 1;
      return `<rect x="${(i % per) * cw}" y="${Math.floor(i / per) * ch}" width="${Math.max(2, (cw - 2) * part)}" height="${ch - 3}" fill="var(--${part < 1 ? "red" : "violet"})"/>`; }).join("");
  });
  slider("#batch", v => (2 ** v).toLocaleString("en-GB"), v => { size = 2 ** v; const n = Math.ceil(8000 / size); $("#nb").textContent = n; $("#last").textContent = (8000 - size * (n - 1)).toLocaleString("en-GB"); $("#bshape").textContent = `(${size}, 30)`; drawDeal(); });
}
