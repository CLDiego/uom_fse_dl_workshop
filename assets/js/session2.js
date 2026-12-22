// Session 2: gradient descent on one neuron, a network trained in the browser, and two ways to split the data.
{
  const raw = SPECTRA["39.6"], N = raw.length;
  const stat = a => { const m = a.reduce((s, v) => s + v, 0) / a.length; return [m, Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length)]; };
  const [mx, sx] = stat(raw.map(p => Math.log10(p[0]))), [my, sy] = stat(raw.map(p => p[1]));
  const xs = raw.map(p => (Math.log10(p[0]) - mx) / sx), ys = raw.map(p => (p[1] - my) / sy);
  const toHz = x => 10 ** (x * sx + mx), toDb = y => y * sy + my;
  const lossOf = f => xs.reduce((s, x, i) => s + (f(x) - ys[i]) ** 2, 0) / N;
  const slope = xs.reduce((s, x, i) => s + x * ys[i], 0) / N;            // best weight, because x and y are standardised
  const bestLine = lossOf(x => slope * x);
  const grid = Array.from({length: 121}, (_, i) => -1.85 + i * 3.7 / 120);
  const axes = {height: 380, x: [170, 15000], y: [105, 135], log: true, xLabel: "Frequency (Hz)", yLabel: "Sound pressure level (dB)",
    xTicks: [[200], [1000, "1,000"], [10000, "10,000"]], yTicks: [[110], [120], [130]]};
  const points = (p, r = 5) => raw.map(([f, s]) => `<circle cx="${p.X(f)}" cy="${p.Y(s)}" r="${r}" fill="var(--ink)" stroke="var(--paper)" stroke-width="2"><title>${s} dB at ${f} Hz</title></circle>`).join("");
  const say = v => v > 999 ? "over 999" : v.toFixed(2);

  /* 1. One neuron */
  let w = 0.9, b = 0.8, lr = 0.05, trail = [[w, b]];
  const W = $("#w"), B = $("#b");
  const drawLine = plot($("#fit1"), axes, p => {
    p.inside.innerHTML = raw.map(([f, s], i) => `<path d="M${p.X(f)} ${p.Y(s)}V${p.Y(toDb(w * xs[i] + b))}" stroke="var(--red)" stroke-width="2"/>`).join("")
      + `<path d="${path(grid.map(x => [p.X(toHz(x)), p.Y(toDb(w * x + b))]))}" fill="none" stroke="var(--violet)" stroke-width="4"/>` + points(p);
  });
  const drawMap = plot($("#map1"), {square: true, x: [-2.2, 2.2], y: [-2.2, 2.2], xLabel: "Weight w", yLabel: "Bias b",
    xTicks: [[-2, "−2"], [0], [2]], yTicks: [[-2, "−2"], [0], [2]]}, p => {
    const r = v => p.X(v) - p.X(0);
    p.inside.innerHTML = [2.6, 2.1, 1.6, 1.1, .65, .3].map((v, i) => `<circle cx="${p.X(slope)}" cy="${p.Y(0)}" r="${r(v)}" fill="var(--violet)" fill-opacity="${.07 + i * .035}" stroke="var(--violet)" stroke-opacity=".35"/>`).join("")
      + `<path d="${path(trail.map(([a, c]) => [p.X(a), p.Y(c)]))}" fill="none" stroke="var(--ink)" stroke-width="2"/>`
      + trail.map(([a, c]) => `<circle cx="${p.X(a)}" cy="${p.Y(c)}" r="3" fill="var(--ink)"/>`).join("")
      + `<circle cx="${p.X(w)}" cy="${p.Y(b)}" r="8" fill="var(--red)" stroke="var(--paper)" stroke-width="2"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(slope)}" y="${p.Y(0) + 5}" text-anchor="middle">lowest loss</text>`;
  });
  function show1() {
    W.value = w; B.value = b; $("#wo").textContent = w.toFixed(2); $("#bo").textContent = b.toFixed(2);
    $("#loss1").textContent = say(lossOf(x => w * x + b)); $("#steps1").textContent = trail.length - 1; drawLine(); drawMap();
  }
  const step = () => { if (Math.abs(w) > 1e3) return;
    let gw = 0, gb = 0; xs.forEach((x, i) => { const e = w * x + b - ys[i]; gw += 2 * e * x / N; gb += 2 * e / N; }); w -= lr * gw; b -= lr * gb; trail.push([w, b]); };
  for (const el of [W, B]) el.oninput = () => { w = +W.value; b = +B.value; trail = [[w, b]]; show1(); };
  $("#one").onclick = () => { step(); show1(); };
  $("#twenty").onclick = () => { for (let i = 0; i < 20; i++) step(); show1(); };
  $("#reset1").onclick = () => { w = 0.9; b = 0.8; trail = [[w, b]]; show1(); };
  $("#lr").onclick = e => { const t = e.target.closest("button"); if (t) { lr = +t.dataset.v; press(e.currentTarget, t); } };
  $$(".best").forEach(e => e.textContent = bestLine.toFixed(2));
  show1();

  /* 2. A network: one input, one hidden layer, one output, trained with Adam */
  let H = 8, act = "relu", net, curve, seed = 2, timer = 0;
  const TOTAL = 1500, predict = x => net.predict(x);
  const fresh = () => { net = new TinyNet(H, act, seed); curve = [[0, lossOf(predict)]]; };
  const trainStep = () => { net.step(xs, ys, .02); if (net.t % 10 === 0) curve.push([net.t, lossOf(predict)]); };
  const drawFit = plot($("#fit2"), axes, p => {
    p.inside.innerHTML = `<path d="${path(grid.map(x => [p.X(toHz(x)), p.Y(toDb(slope * x))]))}" fill="none" stroke="var(--red)" stroke-width="2.5" stroke-dasharray="8 6"/>`
      + `<path d="${path(grid.map(x => [p.X(toHz(x)), p.Y(toDb(predict(x)))]))}" fill="none" stroke="var(--violet)" stroke-width="4"/>` + points(p);
  });
  const drawCurve = plot($("#curve2"), {height: 380, x: [0, TOTAL], y: [-3, .5], xLabel: "Training step", yLabel: "Loss (log scale)",
    xTicks: [[0], [500], [1000, "1,000"], [1500, "1,500"]], yTicks: [[-3, "0.001"], [-2, "0.01"], [-1, "0.1"], [0, "1"]]}, p => {
    const L = Math.log10(bestLine);
    p.inside.innerHTML = `<path d="M${p.X(0)} ${p.Y(L)}H${p.X(TOTAL)}" stroke="var(--red)" stroke-width="2.5" stroke-dasharray="8 6"/>
      <path d="${path(curve.map(([t, l]) => [p.X(t), p.Y(Math.log10(l))]))}" fill="none" stroke="var(--violet)" stroke-width="3"/>`;
    p.over.innerHTML = `<text class="lab" x="${p.X(TOTAL)}" y="${p.Y(L) - 9}" text-anchor="end">best straight line</text>`;
  });
  function show2() {
    const l = lossOf(predict); $("#loss2").textContent = l < .01 ? l.toFixed(4) : l.toFixed(2); $("#params").textContent = 3 * H + 1;
    $("#rmse").textContent = (Math.sqrt(l) * sy).toFixed(1) + " dB"; drawFit(); drawCurve();
  }
  function train(animate = !matchMedia("(prefers-reduced-motion:reduce)").matches) {
    cancelAnimationFrame(timer); fresh();
    if (!animate) { while (net.t < TOTAL) trainStep(); return show2(); }
    (function tick() { for (let i = 0; i < 10; i++) trainStep(); show2(); if (net.t < TOTAL) timer = requestAnimationFrame(tick); })();
  }
  $("#neurons").onclick = e => { const t = e.target.closest("button"); if (t) { H = +t.dataset.v; press(e.currentTarget, t); train(); } };
  $("#act").onclick = e => { const t = e.target.closest("button"); if (t) { act = t.dataset.v; press(e.currentTarget, t); train(); } };
  $("#train").onclick = () => { seed++; train(); };
  train(false);

  /* 3. The five steps */
  const STEPS = [
    ["optimizer.zero_grad()", "Reset", "PyTorch adds new gradients to the old ones. Clear them before each batch.", "Leave it out and every step also follows the gradients of all earlier batches. Nothing crashes, but the training is wrong."],
    ["pred = model(xb)", "Predict", "Send one batch forward through the network. PyTorch records each operation, so that it can differentiate them later.", "Call model(xb), not model.forward(xb). The second form skips hooks that other tools rely on."],
    ["loss = loss_fn(pred, yb)", "Measure the loss", "Turn all the mistakes in the batch into a single number. For regression this is usually the mean squared error.", "Check that pred and yb have the same shape. Shapes (64, 1) and (64,) broadcast to (64, 64) and give a wrong loss."],
    ["loss.backward()", "Find the gradients", "Work backwards through the recorded operations. Each weight receives a gradient: which way, and how strongly, it changes the loss.", "This does not change any weight. If the loss never moves, check that step 5 is there."],
    ["optimizer.step()", "Update", "Move every weight a small step against its gradient. The learning rate sets the size of the step.", "Give the optimizer the parameters of the model that you are training. If you create a new model, create a new optimizer as well."],
  ];
  stepList("#recipe", "#what", STEPS);

  /* 4. Random split against grouped split: one column for each run, one square for each row of the table */
  let mode = "random", fold = 0;
  const S = $("#runs"), isTest = (run, i) => mode === "random" ? RUNS[run][0][i] === "1" : RUNS[run][1] === fold;
  function drawRuns() {
    const wide = S.clientWidth; if (!wide) return;
    const rows = wide < 640 ? 3 : 1, per = Math.ceil(106 / rows), c = wide / per, tall = 19.6 * c, d = ["", ""];
    RUNS.forEach(([r], run) => { for (let i = 0; i < r.length; i++) { const x = (run % per) * c, y = (Math.floor(run / per) + 1) * tall - (i + 1) * c;
      d[+isTest(run, i)] += `M${x.toFixed(1)} ${y.toFixed(1)}h${(c * .84).toFixed(1)}v${(c * .84).toFixed(1)}h-${(c * .84).toFixed(1)}z`; } });
    S.setAttribute("viewBox", `0 0 ${wide} ${rows * tall}`); S.style.height = rows * tall + "px";
    S.innerHTML = `<path d="${d[0]}" fill="var(--violet-2)"/><path d="${d[1]}" fill="var(--red)"/>`;
    S.onpointermove = e => { const q = S.getBoundingClientRect(), run = Math.floor((e.clientY - q.top) / tall) * per + Math.floor((e.clientX - q.left) / c), r = RUNS[run];
      if (r) { const n = [...r[0]].filter((_, i) => isTest(run, i)).length; $("#runinfo").textContent = `Run ${run + 1}: ${r[0].length} measurements, ${r[0].length - n} for training and ${n} for testing.`; } };
    const shared = RUNS.filter((r, run) => { const n = [...r[0]].filter((_, i) => isTest(run, i)).length; return n && n < r[0].length; }).length;
    $("#shared").textContent = shared; $("#r2").textContent = mode === "random" ? "0.95" : "0.85";
    $("#r2note").textContent = mode === "random" ? "R² of the network in the notebook" : "average R² over the five groups, and about 0.70 in the hardest";
    $("#answers").textContent = mode === "random" ? "Can the model fill gaps in runs we already measured?" : "Can the model predict a run we have not measured yet?";
    $("#nextfold").hidden = mode === "random"; $("#nextfold").textContent = `Group ${fold + 1} of 5: show the next`;
  }
  $("#split").onclick = e => { const t = e.target.closest("button"); if (t) { mode = t.dataset.v; press(e.currentTarget, t); drawRuns(); } };
  $("#nextfold").onclick = () => { fold = (fold + 1) % 5; drawRuns(); };
  new ResizeObserver(drawRuns).observe(S);
}
