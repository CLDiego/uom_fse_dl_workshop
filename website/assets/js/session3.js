// Session 3: leakage between segments, early stopping, the five upgrades, the schedule and the alarm.
{
  /* 1. Segments of 13 recordings */
  const R = 13, S = 9; let how = "segment", picks = new Set(), seed = 5;
  const rand = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const pickSome = (n, from) => { const a = [...from]; const out = []; while (out.length < n) out.push(...a.splice(Math.floor(rand() * a.length), 1)); return out; };
  function chooseVal() {
    picks = new Set(how === "segment" ? pickSome(27, Array(R * S).keys()) : pickSome(3, Array(R).keys()).flatMap(r => Array.from({length: S}, (_, i) => r * S + i)));
    const leak = [...picks].filter(heard).length; $("#leaked").textContent = leak; $("#nval").textContent = picks.size; drawSegments();
  }
  // Segments 3 s long that start every 1.5 s: only direct neighbours overlap
  const heard = k => [k - 1, k + 1].some(j => j >= 0 && j < R * S && Math.floor(j / S) === Math.floor(k / S) && !picks.has(j));
  const drawSegments = plotless($("#segments"), 13 * 27 + 26, w => {
    const l = 34, u = (w - l) / 15; let s = "";
    for (let k = 0; k < R * S; k++) { const r = Math.floor(k / S), i = k % S, color = picks.has(k) ? heard(k) ? "red" : "green" : "violet-2";
      s += `<rect x="${l + i * 1.5 * u}" y="${r * 27 + (i % 2) * 11}" width="${3 * u - 3}" height="9" fill="var(--${color})"/>`; }
    for (let r = 0; r < R; r++) s += `<text x="0" y="${r * 27 + 15}">${r + 1}</text>`;
    return s + `<text x="${l}" y="${R * 27 + 18}">0 s</text><text x="${w}" y="${R * 27 + 18}" text-anchor="end">15 s</text>`;
  });
  choose("#how", v => { how = v; chooseVal(); }); $("#again").onclick = chooseVal; chooseVal();

  /* 2. Early stopping */
  const EPOCHS = 800; let g = 7; const u = () => (g = (g * 1103515245 + 12345) % 2147483648) / 2147483648;
  const gauss = () => Math.sqrt(-2 * Math.log(u() + 1e-9)) * Math.cos(6.2832 * u());
  const toX = f => (Math.log10(f) - 3.2) / .55, toY = d => (d - 121) / 5.4;
  const data = SPECTRA["39.6"].map(([f, d]) => [f, d + 1.5 * gauss()]), train = data.filter((_, i) => i % 2 === 0), val = data.filter((_, i) => i % 2);
  let runs = {}, H = 32, patience = 60, best = 0, stop = 0;
  function run(size) {
    if (runs[size]) return runs[size];
    const net = new TinyNet(size, "tanh", 1), xs = train.map(d => toX(d[0])), ys = train.map(d => toY(d[1]));
    const loss = set => set.reduce((s, [f, d]) => s + (net.predict(toX(f)) - toY(d)) ** 2, 0) / set.length, tr = [], va = [], weights = [];
    for (let e = 0; e < EPOCHS; e++) { net.step(xs, ys, .01); tr.push(loss(train)); va.push(loss(val)); weights.push(net.p.slice()); }
    return runs[size] = {net, tr, va, weights};
  }
  const drawCurves = plot($("#curves"), {height: 330, x: [0, EPOCHS], y: [-3, .4], xTicks: [[0], [200], [400], [600], [800]], yTicks: [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"]], xLabel: "Epoch", yLabel: "Loss (log scale)"}, p => {
    const {tr, va} = run(H), line = a => path(a.map((v, i) => [p.X(i + 1), p.Y(Math.log10(v))]));
    p.inside.innerHTML = `<rect x="${p.X(stop)}" y="0" width="${p.X(EPOCHS) - p.X(stop)}" height="${p.h}" fill="var(--shade)"/><path d="${line(tr)}" fill="none" stroke="var(--violet)" stroke-width="3"/><path d="${line(va)}" fill="none" stroke="var(--red)" stroke-width="3" stroke-dasharray="7 4"/><path d="M${p.X(stop)} 0V${p.h}" stroke="var(--ink)" stroke-width="2"/><circle cx="${p.X(best)}" cy="${p.Y(Math.log10(va[best - 1]))}" r="7" fill="var(--red)" stroke="var(--paper)" stroke-width="2"/>`;
    const end = stop > EPOCHS * .75;
    p.over.innerHTML = `<text class="lab" x="${p.X(stop) + (end ? -8 : 8)}" y="${p.m.t + 14}" text-anchor="${end ? "end" : "start"}">stop</text>`;
  });
  const drawSaved = plot($("#saved"), {height: 300, x: [170, 15000], y: [104, 134], log: true, xTicks: [[200], [1000, "1,000"], [10000, "10,000"]], yTicks: [[110], [120], [130]], xLabel: "Frequency (Hz)", yLabel: "Sound pressure level (dB)"}, p => {
    const {net, weights} = run(H), curve = e => { net.p = weights[e - 1]; return path(Array.from({length: 150}, (_, i) => { const f = 190 * 10 ** (i * 1.85 / 149); return [p.X(f), p.Y(net.predict(toX(f)) * 5.4 + 121)]; })); };
    p.inside.innerHTML = `<path d="${curve(EPOCHS)}" fill="none" stroke="var(--ink-2)" stroke-width="2" stroke-dasharray="3 4"/><path d="${curve(best)}" fill="none" stroke="var(--violet)" stroke-width="4"/>`
      + data.map(([f, d], i) => `<circle cx="${p.X(f)}" cy="${p.Y(d)}" r="5" fill="${i % 2 ? "var(--paper)" : "var(--ink)"}" stroke="${i % 2 ? "var(--red)" : "var(--paper)"}" stroke-width="2.5"/>`).join("");
    p.over.innerHTML = `<text x="${p.w - 20}" y="${p.m.t + 12}" text-anchor="end">Violet: saved network. Dotted: after 800 epochs.</text>`;
  });
  function showStop() {
    const {va} = run(H); let waited = 0; best = 1; stop = EPOCHS;
    for (let e = 1; e <= EPOCHS; e++) { if (va[e - 1] < va[best - 1] || e === 1) { best = e; waited = 0; } else if (++waited === patience) { stop = e; break; } }
    $("#best").textContent = best; $("#stopped").textContent = stop; $("#worse").textContent = "× " + (va[EPOCHS - 1] / Math.min(...va)).toFixed(1); drawCurves(); drawSaved();
  }
  choose("#size", v => { H = +v; showStop(); }); slider("#patience", v => v + " epochs", v => { patience = v; showStop(); });

  /* 3. Upgrades */
  stepList("#ups", "#upwhat", [
    ["AdamW(params, lr=1e-3, weight_decay=1e-2)", "AdamW", "Adam gives every weight its own step size. AdamW also pulls the weights gently towards zero, which works against overfitting. It is the usual default.", "Adam with weight_decay is not the same thing. It mixes the decay into the gradient. Use AdamW."],
    ["scheduler.step()", "Learning-rate schedule", "Start with small steps, make large ones, and finish with small ones. The next figure lets you shape the curve.", "Forgetting to call it. The learning rate then stays at its first value, which is a tenth of what you wanted."],
    ["clip_grad_norm_(model.parameters(), 1.0)", "Gradient clipping", "Limit the total size of the gradients, so that one bad batch cannot ruin the run.", "Clip after backward() and before step(). Anywhere else it does nothing useful."],
    ["if waited == patience: break", "Early stopping", "Count the epochs without a new lowest validation loss. When you have waited long enough, end the run.", "Do not combine it with OneCycleLR. The validation loss jumps while the learning rate is high, and you may stop before the best part."],
    ["torch.save(state, \"best.pt\")", "Checkpoint", "Save the weights, the optimizer state and the epoch every time the validation loss improves. You keep the best model and can continue after a crash.", "Saving only the last epoch. By then the network may be overfitted."],
  ]);

  /* 4. Schedule */
  const RATES = [[1e-4, "1e-4"], [1e-3, "1e-3"], [1e-2, "1e-2"]]; let warm = 5, top = 1;
  const factor = e => e < warm ? .1 + .9 * e / warm : .5 * (1 + Math.cos(Math.PI * (e - warm) / (150 - warm)));
  const drawLr = plot($("#lrplot"), {height: 340, x: [0, 150], y: [0, 1.08], xTicks: [[0], [50], [100], [150]], yTicks: [[0, "0"], [.5, "half"], [1, "max"]], xLabel: "Epoch", yLabel: "Learning rate"}, p => {
    p.inside.innerHTML = `<rect x="${p.X(0)}" y="0" width="${p.X(warm) - p.X(0)}" height="${p.h}" fill="var(--violet-2)" opacity=".6"/><path d="${path(Array.from({length: 301}, (_, i) => [p.X(i / 2), p.Y(factor(i / 2))]))}" fill="none" stroke="var(--violet)" stroke-width="4"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(warm) + 10}" y="${p.Y(1) - 8}">${RATES[top][1]} at epoch ${warm}</text>`;
  });
  function showLr() { drawLr(); $("#lrcode").textContent = `optimizer = torch.optim.AdamW(model.parameters(), lr=${RATES[top][1]}, weight_decay=1e-2)
ramp = LinearLR(optimizer, start_factor=0.1, total_iters=${warm})
decay = CosineAnnealingLR(optimizer, T_max=${150 - warm})
scheduler = SequentialLR(optimizer, [ramp, decay], milestones=[${warm}])

# after each epoch
scheduler.step()`; }
  slider("#warm", v => v, v => { warm = v; showLr(); }); slider("#maxlr", v => RATES[v][1], v => { top = v; showLr(); });

  /* 5. Alarm threshold: normal distributions of the (log) error */
  const pdf = (x, m) => Math.exp(-((x - m) ** 2) / 2), ABN = 2.68; let q = 95, prev = 5, shift = 1.26;
  const cdf = x => { const t = 1 / (1 + .2316419 * Math.abs(x)), d = .3989423 * Math.exp(-x * x / 2), v = 1 - d * t * (.3193815 + t * (-.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274)))); return x < 0 ? 1 - v : v; };
  const quantile = v => { let a = -4, b = 4; for (let i = 0; i < 50; i++) { const m = (a + b) / 2; cdf(m) < v ? a = m : b = m; } return a; };
  const drawDist = plot($("#dist"), {height: 320, x: [-3.2, 6], y: [0, 1.15], xTicks: [], yTicks: [], xLabel: "Reconstruction error", yLabel: "How common"}, p => {
    const t = quantile(q / 100), area = (m, from) => { const a = Array.from({length: 121}, (_, i) => from + (6 - from) * i / 120); return `M${p.X(from)} ${p.Y(0)}L` + a.map(x => `${p.X(x)} ${p.Y(pdf(x, m))}`).join("L") + `L${p.X(6)} ${p.Y(0)}Z`; };
    p.inside.innerHTML = [[shift, "violet"], [ABN, "red"]].map(([m, c]) => `<path d="${area(m, -3.2)}" fill="none" stroke="var(--${c})" stroke-width="3"/><path d="${area(m, t)}" fill="var(--${c})" opacity=".35"/>`).join("") + `<path d="M${p.X(t)} ${p.m.t}V${p.Y(0)}" stroke="var(--ink)" stroke-width="3"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(t) + 8}" y="${p.m.t + 4}">alarm</text><text class="lab" x="${p.X(t) - 8}" y="${p.m.t + 4}" text-anchor="end">silence</text>`;
  });
  function showAlarm() { const t = quantile(q / 100), rec = 1 - cdf(t - ABN), fa = 1 - cdf(t - shift), P = prev / 100, pct = v => Math.round(100 * v) + "%";
    $("#recall").textContent = pct(rec); $("#fpr").textContent = pct(fa); $("#ppv").textContent = pct(rec * P / (rec * P + fa * (1 - P))); drawDist(); }
  slider("#thr", v => v + "%", v => { q = v; showAlarm(); }); slider("#prev", v => v + "%", v => { prev = v; showAlarm(); }); choose("#place", v => { shift = +v; showAlarm(); });
}
