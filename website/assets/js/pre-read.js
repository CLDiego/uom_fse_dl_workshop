// Pre-read: self-test, a class line by line, axes, broadcasting and overfitting.
{
  /* 1. Self-test. The first answer in each list is the right one; "order" is how they are shown. */
  const QUIZ = [
    {part: "Part 2, Python", time: 10, q: "What does Python call when you write <code>data[3]</code>?", a: ["data.__getitem__(3)", "data.__init__(3)", "data.__len__()"], order: [1, 0, 2],
      why: "Square brackets call <code>__getitem__</code>. A PyTorch dataset is a class with this method."},
    {part: "Part 3, NumPy", time: 15, q: "<code>a</code> has the shape (6, 3). What is the shape of <code>a.mean(axis=0)</code>?", a: ["(3,)", "(6,)", "(1, 6)"], order: [1, 2, 0],
      why: "Axis 0 disappears, and 3 values are left: one for each column."},
    {part: "Part 4, Pandas", time: 10, q: "Which line keeps the rows with a temperature above 25?", a: ['df[df["T"] > 25]', 'df["T"] > 25', 'df["T" > 25]'], order: [2, 1, 0],
      why: "The comparison gives True or False for every row. Put it inside the brackets of <code>df[...]</code> to select the rows."},
    {part: "Part 5, machine learning ideas", time: 20, q: "The training error is almost zero, and the validation error is high. What happened?", a: ["The model overfits", "The model underfits", "The learning rate is too small"], order: [0, 2, 1],
      why: "It has learned the training rows by heart, noise included, so it fails on new ones."},
  ];
  const given = QUIZ.map(() => null);
  $("#quiz").innerHTML = QUIZ.map((x, i) => `<div style="padding-block:18px;border-bottom:1px solid var(--rule)"><h3 id="q${i}">${i + 1}. ${x.q}</h3>
    <div class="ops" role="group" aria-labelledby="q${i}" style="margin-top:12px" data-i="${i}">${x.order.map(k => `<button type="button" class="btn" data-k="${k}" aria-pressed="false">${escapeHtml(x.a[k])}</button>`).join("")}<button type="button" class="btn" data-k="-1" aria-pressed="false">I am not sure</button></div>
    <p id="a${i}" aria-live="polite" style="margin-top:12px" hidden></p></div>`).join("");
  function showPlan() {
    const done = given.filter(v => v !== null).length, todo = QUIZ.filter((_, i) => given[i] !== null && given[i] !== 0), v = $("#plan");
    v.style.setProperty("--c", done === QUIZ.length ? "var(--green)" : "var(--shade)");
    v.innerHTML = done < QUIZ.length ? `<b>${done} of ${QUIZ.length} answered</b>Your plan appears here.`
      : `<b>About ${5 + todo.reduce((s, x) => s + x.time, 0)} minutes</b>Do Part 1, set-up${todo.length ? `, and then ${todo.map(x => x.part).join("; ")}.` : ". You know the rest. Part 3 is still good practice for Session 1."}`;
  }
  $("#quiz").onclick = e => { const b = e.target.closest("button"); if (!b) return;
    const box = b.parentNode, i = +box.dataset.i, out = $("#a" + i); press(box, b); given[i] = +b.dataset.k; out.hidden = false;
    out.innerHTML = `<b>${given[i] === 0 ? "Yes." : `Do ${QUIZ[i].part}.`}</b> ${QUIZ[i].why}`; showPlan(); };
  showPlan();

  /* 2. A class */
  stepList("#classlist", "#classwhat", [
    ["class Recordings:", "Name the class", "A class is a plan for objects. It keeps data together with the functions that use it. By convention, its name starts with a capital letter.", "NameError: you used the class before you ran the cell that defines it."],
    ["def __init__(self, signals, labels):", "Set up a new object", "Python runs this once, when you write Recordings(signals, labels). You never call __init__ by its name.", "TypeError, missing 1 required positional argument: you left out one of the inputs."],
    ["self.labels = labels", "Store data on the object", "self is the object itself. Whatever you store on it is available in every other method.", "AttributeError, no attribute 'labels': you wrote labels = labels and forgot self."],
    ["def __len__(self):", "Answer len(data)", "Python runs this when you write len(data). PyTorch uses it to find out how many samples there are.", "TypeError, object has no len(): the method is missing, or its name has only one underscore on each side."],
    ["def __getitem__(self, i):", "Answer data[i]", "Python runs this when you write data[1]. Here it returns two things, a signal and its label.", "The method returns None: the return is missing."],
  ]);

  /* 3. Axes */
  const T = [[2, 4, 6], [1, 1, 4], [3, 5, 7], [6, 2, 1]];
  const OPS = {mean: v => v.reduce((a, b) => a + b) / v.length, sum: v => v.reduce((a, b) => a + b), max: v => Math.max(...v)};
  let op = "mean", axis = "0";
  const nice = v => String(+v.toFixed(2));
  const drawTable = plotless($("#table"), w => Math.min(56, w / 7) * 6.2 + 8, w => {
    const c = Math.min(100, w / 5.2), h = Math.min(56, w / 7), x0 = 4, y0 = 6, f = OPS[op];
    const cell = (x, y, t, fill, ink = "var(--ink)") => `<rect x="${x}" y="${y}" width="${c}" height="${h}" fill="${fill}" stroke="var(--ink)" stroke-width="1.5"/><text x="${x + c / 2}" y="${y + h / 2 + 6}" text-anchor="middle" style="font:18px var(--mono);fill:${ink}">${t}</text>`;
    const tone = (r, k) => axis === "0" ? ["var(--violet-2)", "var(--paper)", "var(--violet-2)"][k] : axis === "1" ? (r % 2 ? "var(--paper)" : "var(--violet-2)") : "var(--violet-2)";
    let s = T.map((row, r) => row.map((v, k) => cell(x0 + k * c, y0 + r * h, v, tone(r, k))).join("")).join("");
    const out = (x, y, v) => cell(x, y, nice(v), "var(--violet)", "#fff");
    if (axis === "0") s += [0, 1, 2].map(k => out(x0 + k * c, y0 + 4.9 * h, f(T.map(r => r[k]))) + `<path d="M${x0 + (k + .5) * c} ${y0 + 4.15 * h}v${.45 * h}m-5 -6l5 6l5 -6" fill="none" stroke="var(--red)" stroke-width="2.5"/>`).join("");
    else if (axis === "1") s += T.map((r, i) => out(x0 + 3.8 * c, y0 + i * h, f(r)) + `<path d="M${x0 + 3.12 * c} ${y0 + (i + .5) * h}h${.5 * c}m-6 -5l6 5l-6 5" fill="none" stroke="var(--red)" stroke-width="2.5"/>`).join("");
    else s += out(x0 + c, y0 + 4.9 * h, f(T.flat())) + `<path d="M${x0 + 1.5 * c} ${y0 + 4.15 * h}v${.45 * h}m-5 -6l5 6l5 -6" fill="none" stroke="var(--red)" stroke-width="2.5"/>`;
    return s;
  });
  const showAxis = () => { $("#axis-shape").textContent = `a.${op}(${axis && "axis=" + axis}): (4, 3) → ${{0: "(3,)", 1: "(4,)"}[axis] || "one number"}`; drawTable(); };
  choose("#op", v => { op = v; showAxis(); }); choose("#axis", v => { axis = v; showAxis(); });
  showAxis();

  /* 4. Broadcasting */
  const A = [[4, 3], [64, 1], [32, 3, 200, 200]], B = [[3], [64], [64, 1], [3, 1, 1], [4]];
  const fmt = s => s.length === 1 ? `(${s[0]},)` : `(${s.join(", ")})`;
  const fill = (id, list, first) => $(id).insertAdjacentHTML("beforeend", list.map((s, i) => `<button type="button" data-v="${i}" aria-pressed="${i === first}">${fmt(s)}</button>`).join(""));
  fill("#shape-a", A, 0); fill("#shape-b", B, 0);
  let a = A[0], b = B[0];
  const line = () => { const n = Math.max(a.length, b.length), pad = s => [...Array(n - s.length).fill(null), ...s];
    return pad(a).map((x, i) => { const y = pad(b)[i], p = x ?? 1, q = y ?? 1; return {x, y, ok: p === q || p === 1 || q === 1, out: Math.max(p, q)}; }); };
  const drawFit = plotless($("#fit"), 220, w => {
    const L = line(), c = Math.min(110, (w - 60) / 4 - 8), x0 = 60 + (4 - L.length) * (c + 8);
    const box = (x, y, t, fill, ink = "var(--ink)", dash = false) => `<rect x="${x}" y="${y}" width="${c}" height="50" fill="${fill}" stroke="var(--ink)" stroke-width="1.5"${dash ? ' stroke-dasharray="5 4"' : ""}/><text x="${x + c / 2}" y="${y + 32}" text-anchor="middle" style="font:19px var(--mono);fill:${ink}">${t}</text>`;
    return ["a", "b", "a − b"].map((t, r) => `<text class="lab" x="2" y="${36 + r * 76 - (r ? 8 : 0)}" style="font-size:16px">${t}</text>`).join("")
      + L.map((d, i) => { const x = x0 + i * (c + 8), y = v => v === null ? [1, "none", "var(--ink-2)", true] : [v, d.ok ? "var(--violet-2)" : "var(--orange)"];
        return box(x, 4, ...y(d.x)) + box(x, 72, ...y(d.y)) + box(x, 156, d.ok ? d.out : "✕", d.ok ? "var(--violet)" : "var(--ink)", "#fff"); }).join("");
  });
  function showFit() {
    const L = line(), ok = L.every(d => d.ok), out = L.map(d => d.out), v = $("#fits");
    const trap = ok && [a, b].every(s => s.reduce((p, q) => p * q) < out.reduce((p, q) => p * q));
    v.style.setProperty("--c", !ok || trap ? "var(--orange)" : "var(--green)");
    const bad = L.find(d => !d.ok);
    v.innerHTML = !ok ? `<b>Error</b>${bad.x} and ${bad.y} are different, and neither of them is 1.`
      : trap ? `<b>${fmt(out)}: is that what you want?</b>Both arrays are stretched. ${out.reduce((p, q) => p * q).toLocaleString("en-GB")} differences, and no error message.`
      : `<b>${fmt(out)}</b>${fmt(a) === fmt(b) ? "The shapes are the same, so every element meets its partner." : `${fmt(b)} is stretched to fit ${fmt(a)}.`}`;
    drawFit();
  }
  choose("#shape-a", v => { a = A[v]; showFit(); }); choose("#shape-b", v => { b = B[v]; showFit(); });
  showFit();

  /* 5. Overfitting: least squares with Chebyshev polynomials, solved by modified Gram-Schmidt */
  function polyfit(rows, degree) {
    const xs = rows.map(r => r[0]), lo = Math.min(...xs), hi = Math.max(...xs), n = degree + 1;
    const basis = x => { const t = (2 * x - lo - hi) / (hi - lo), out = [1, t]; while (out.length < n) out.push(2 * t * out.at(-1) - out.at(-2)); return out; };
    const cols = Array.from({length: n}, (_, k) => xs.map(x => basis(x)[k])), R = cols.map(() => Array(n).fill(0)), y = rows.map(r => r[1]), z = [];
    const dot = (p, q) => p.reduce((s, v, i) => s + v * q[i], 0);
    for (let k = 0; k < n; k++) {
      R[k][k] = Math.sqrt(dot(cols[k], cols[k])); cols[k] = cols[k].map(v => v / R[k][k]);
      for (let j = k + 1; j < n; j++) { R[k][j] = dot(cols[k], cols[j]); cols[j] = cols[j].map((v, i) => v - R[k][j] * cols[k][i]); }
      z[k] = dot(cols[k], y); y.forEach((v, i) => y[i] = v - z[k] * cols[k][i]);
    }
    const w = Array(n).fill(0);
    for (let k = n - 1; k >= 0; k--) w[k] = (z[k] - w.reduce((s, v, j) => j > k ? s + v * R[k][j] : s, 0)) / R[k][k];
    return Object.assign(x => dot(w, basis(x)), {lo, hi});
  }
  const mse = (m, rows) => rows.reduce((s, [x, y]) => s + (m(x) - y) ** 2, 0) / rows.length;
  let rows = 20, degree = 1, fits = [];
  const sets = () => [EXPERIMENTS.slice(0, rows), EXPERIMENTS.slice(rows, rows + 40)];
  const refit = () => { const [tr, va] = sets(); fits = Array.from({length: 12}, (_, i) => { const m = polyfit(tr, i + 1); return {m, train: mse(m, tr), val: mse(m, va)}; }); };
  refit();
  const drawCurve = plot($("#curve"), {height: 340, x: [0, 10], y: [0, 9], xTicks: [[0], [2], [4], [6], [8], [10]], yTicks: [[0], [3], [6], [9]], xLabel: "Concentration (mM)", yLabel: "Rate (mM/s)"}, p => {
    const [tr, va] = sets(), m = fits[degree - 1].m, dots = (set, colour, r) => set.map(([x, y]) => `<circle cx="${p.X(x)}" cy="${p.Y(y)}" r="${r}" fill="var(--${colour})" stroke="var(--ink)"/>`).join("");
    const pts = Array.from({length: 240}, (_, i) => { const x = m.lo + (m.hi - m.lo) * i / 239; return [p.X(x), p.Y(Math.max(-3, Math.min(14, m(x))))]; });
    p.inside.innerHTML = dots(va, "orange", 4.5) + dots(tr, "violet", 6) + `<path d="${path(pts)}" fill="none" stroke="var(--ink)" stroke-width="3.5"/>`;
  });
  const drawErrors = plot($("#errors"), {height: 230, x: [.5, 12.5], y: [-1.3, 1], xTicks: [[1], [3], [6], [9], [12]], yTicks: [[-1, "0.1"], [0, "1"], [1, "10"]], xLabel: "Degree", yLabel: ""}, p => {
    const pts = k => fits.map((f, i) => [p.X(i + 1), p.Y(Math.log10(f[k]))]);
    p.inside.innerHTML = `<rect x="${p.X(degree - .4)}" y="0" width="${p.X(.8) - p.X(0)}" height="${p.h - p.m.b}" fill="var(--shade)"/>` + [["train", "violet"], ["val", "orange"]].map(([k, c]) =>
      `<path d="${path(pts(k))}" fill="none" stroke="var(--${c})" stroke-width="3"/>` + pts(k).map(([x, y]) => `<circle cx="${x}" cy="${y}" r="4.5" fill="var(--${c})" stroke="var(--ink)"/>`).join("")).join("");
  });
  function showFitted() {
    const f = fits[degree - 1], best = Math.min(...fits.map(v => v.val));
    $("#etrain").textContent = f.train.toFixed(2); $("#eval").textContent = f.val.toFixed(2);
    const [state, why] = f.val < 1.4 * best ? ["Good", "close to the lowest validation error"] : f.train > 1.5 * fits[2].train ? ["Underfits", "too simple: both errors are high"] : ["Overfits", "it follows the noise of the training rows"];
    $("#state").textContent = state; $("#why").textContent = why; drawCurve(); drawErrors();
  }
  choose("#rows", v => { rows = +v; refit(); showFitted(); });
  slider("#degree", v => v, v => { degree = v; showFitted(); });

  /* 6. The checklist keeps its ticks in this browser */
  const boxes = $$("#ready-list input"), KEY = "workshop-ready"; let saved = "";
  try { saved = localStorage.getItem(KEY) || ""; } catch {}
  boxes.forEach((el, i) => { el.checked = saved[i] === "1"; el.onchange = () => { try { localStorage.setItem(KEY, boxes.map(x => +x.checked).join("")); } catch {} }; });
}
