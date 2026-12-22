// Session 1: tensor shapes, heart rate, autograd, gradient descent and batches.
const fmt = s => s.length === 1 ? `(${s[0]},)` : `(${s.join(", ")})`;
{
  /* 1. Shapes. The tensor is kept as small sheets, one square for 10 by 10 pixels: sheets[image][channel][row][column].
     batch and channel are the sizes of these dimensions, or null while the tensor does not have them. */
  const N = 20, noise = (k, y, x) => { const v = Math.sin(k * 91.7 + y * 12.99 + x * 78.23) * 43758.5; return v - Math.floor(v); };
  const surface = k => { const a = .25 + (k * .37) % .9, x0 = 2 + (k * 5) % 13, cy = 4 + (k * 7) % 12, cx = 5 + (k * 11) % 11;
    return [[.30, .55], [.05, .5], [-.12, .45]].map(([rust, scratch]) => Array.from({length: N}, (_, y) => Array.from({length: N}, (_, x) =>
      Math.max(0, Math.min(1, .42 + .12 * noise(k, y, x) + scratch * Math.exp(-((x - x0 - a * y) ** 2) * .8) + rust * Math.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 9)))))); };
  const map2 = (sheets, f) => sheets.map(image => image.map(f));
  const average = all => all[0].map((r, y) => r.map((_, x) => all.reduce((s, a) => s + a[y][x], 0) / all.length));
  const photo = (k, colour) => colour ? surface(k) : [average(surface(k))];
  const shapeOf = t => t.flat ? [t.flat.length * 100] : [t.batch, t.channel, t.sheets[0][0].length * 10, t.sheets[0][0][0].length * 10].filter(n => n !== null);
  const rows = t => t.flat ? 0 : t.sheets[0][0].length, columns = t => t.flat ? 0 : t.sheets[0][0][0].length, size = t => shapeOf(t).length;
  const first = t => t.batch ?? t.channel;
  const same = n => n === 1 ? " There was only one, so no value changed." : "";
  // Each operation: [group, name, code, when it is possible, new tensor, what happened]
  const OPS = [
    ["Change the image", "Crop", "x[..., 40:160, 20:180]", t => rows(t) >= 16 && columns(t) >= 18, t => ({...t, sheets: map2(t.sheets, s => s.slice(4, 16).map(r => r.slice(2, 18)))}),
      () => "Only the last two dimensions changed. The dashed line shows the size of the original."],
    ["Change the image", "Every second pixel", "x[..., ::2, ::2]", t => rows(t) >= 10 && columns(t) >= 10, t => ({...t, sheets: map2(t.sheets, s => s.filter((_, i) => i % 2 === 0).map(r => r.filter((_, i) => i % 2 === 0)))}),
      () => "Height and width are halved. You see the same picture with a quarter of the pixels."],
    ["Add a dimension", "At the front", "x.unsqueeze(0)", t => !t.flat && size(t) < 4, t => size(t) === 2 ? {...t, channel: 1} : t.batch === null ? {...t, batch: 1} : {batch: 1, channel: t.batch, sheets: [t.sheets.map(i => i[0])]},
      (t, old) => size(t) === 3 ? "A dimension of size 1 is now at the front. No pixel changed. The flat sheet has a depth: 1 channel." : t.channel > 3 ? `The new 1 is at the front, so the ${t.channel} images are now read as ${t.channel} channels of one image.` : "A dimension of size 1 is now at the front. No pixel changed. The frame is a batch that holds 1 image."],
    ["Add a dimension", "In position 1", "x.unsqueeze(1)", t => !t.flat && size(t) === 3, t => t.batch !== null ? {...t, channel: 1} : {batch: t.channel, channel: 1, sheets: t.sheets[0].map(s => [s])},
      (t, old) => old.batch !== null ? `The new 1 is between the batch and the height. Each of the ${t.batch} images now has a depth: 1 channel.` : t.batch === 1 ? "The new 1 is in position 1, so it is the channel. The 1 before it is now the batch." : `The new 1 is in position 1, so the ${t.batch} channels are now read as ${t.batch} separate images.`],
    ["Add a dimension", "Join 32 images", "torch.stack(images)", t => !t.flat && t.batch === null && (t.channel ?? 1) <= 3, (t, redo) => ({...t, batch: 32, sheets: Array.from({length: 32}, (_, k) => redo(k))}),
      () => "32 images of the same shape are joined along a new dimension at the front. That is the batch."],
    ["Remove a dimension", "Drop a size of 1", "x.squeeze(0)", t => !t.flat && size(t) > 2 && first(t) === 1, t => t.batch !== null ? {...t, batch: null} : {...t, channel: null},
      () => "The 1 at the front is gone. No pixel changed."],
    ["Remove a dimension", "Average over the first", "x.mean(dim=0)", t => !t.flat && size(t) > 2, t => t.batch !== null ? {batch: null, channel: t.channel, sheets: [t.sheets[0].map((_, c) => average(t.sheets.map(i => i[c])))]} : {batch: null, channel: null, sheets: [[average(t.sheets[0])]]},
      (t, old) => old.batch !== null ? `The ${old.batch} image${old.batch > 1 ? "s are" : " is"} averaged pixel by pixel, and the batch dimension is gone.${same(old.batch)}` : `The ${old.channel} channel${old.channel > 1 ? "s are" : " is"} averaged pixel by pixel, and the channel dimension is gone.${same(old.channel)}`],
    ["Remove a dimension", "One long row", "x.flatten()", t => !t.flat, t => ({flat: t.sheets.flat(3), across: columns(t), images: t.batch}),
      (t, old) => "All rows now lie one behind the other. The values are the same, but height and width are gone."],
  ];
  let steps = [], colour = false, tensor, before;
  // The tensor after some operations on photo k. A stack prepares 32 different photos in the same way.
  const after = (list, k = 0) => list.reduce((t, i, n) => OPS[i][4](t, j => after(list.slice(0, n), j).sheets[0]), {batch: null, channel: colour ? 3 : null, sheets: [photo(k, colour)]});
  const picture = (sheet, tint) => { const c = document.createElement("canvas"); c.width = sheet[0].length; c.height = sheet.length; const g = c.getContext("2d"), im = g.createImageData(c.width, c.height);
    sheet.flat().forEach((v, i) => im.data.set([...[0, 1, 2].map(j => 255 * v * (tint === undefined || tint === j ? 1 : .25)), 255], i * 4)); g.putImageData(im, 0, 0); return c.toDataURL(); };
  // One image: a flat sheet without channels, or one block for each channel, from back to front
  function block(sheets, channels, x, y, k, deep) {
    const w = sheets[0][0].length * 10 * k, h = sheets[0].length * 10 * k, face = (s, x, y, tint) => `<image href="${picture(s, tint)}" x="${x}" y="${y}" width="${w}" height="${h}" preserveAspectRatio="none" style="image-rendering:pixelated"/><rect x="${x}" y="${y}" width="${w}" height="${h}" fill="none" stroke="var(--ink)" stroke-width="${k > .4 ? 1.5 : 1}"/>`;
    if (channels === null) return face(sheets[0], x, y);
    const n = Math.min(channels, 8), gap = channels === 3 ? deep * .45 : 0;
    return Array.from({length: n}, (_, j) => { const c = n - 1 - j, X = x + c * (deep + gap), Y = y - c * (deep + gap) * .7, d = deep, e = deep * .7;
      return `<path d="M${X} ${Y}l${d} ${-e}h${w}l${-d} ${e}zM${X + w} ${Y}l${d} ${-e}v${h}l${-d} ${e}z" fill="var(--pink)" stroke="var(--ink)" stroke-linejoin="round"/>` + face(sheets[c], X, Y, channels === 3 ? c : undefined); }).join("");
  }
  const drawBlocks = plotless($("#blocks"), 300, (w, H) => {
    const t = tensor, label = (x, y, s, more = "") => `<text class="lab" x="${x}" y="${y}" ${more}>${s}</text>`;
    if (t.flat) { const cell = Math.max(7, Math.min(16, w / (t.across * 2.4))), n = Math.ceil(w / cell); let s = "";
      for (let i = 0; i < n; i++) { const g = Math.round(255 * t.flat[i % t.flat.length]); s += `<rect x="${i * cell}" y="130" width="${cell + .3}" height="34" fill="rgb(${g},${g},${g})"/>`; }
      for (let r = 0; r * t.across < n; r++) s += `<path d="M${r * t.across * cell + 1} 118v58" stroke="var(--red)" stroke-width="3"/>` + (w - r * t.across * cell > 50 ? label(r * t.across * cell + 8, 122, `row ${r + 1}`) : "");
      return s + label(0, 205, `${(t.flat.length * 100).toLocaleString("en-GB")} values in one row. Here you see the start.`); }
    const h = rows(t) * 10, wide = columns(t) * 10, c = t.channel, big = t.batch === null || t.batch === 1;
    if (big) {
      const k = .95, deep = c > 3 ? 8 : 16, n = c === null ? 0 : Math.min(c, 8), step = c === 3 ? deep * 1.45 : deep, top = 38 + (n ? (n * step) * .7 : 0), k2 = Math.min(k, (H - 34 - top) / 200, (w - 164 - n * step) / 200), x = 66, y = top;
      const side = x + wide * k2 + n * step + 10;
      return (t.batch === 1 ? `<rect x="2" y="24" width="${Math.min(w - 4, Math.max(side + 84, 250))}" height="${H - 28}" fill="none" stroke="var(--orange)" stroke-width="5"/>` + label(2, 14, "batch: a frame around 1 image") : "")
        + (h < 200 || wide < 200 ? `<rect x="${x}" y="${y}" width="${200 * k2}" height="${200 * k2}" fill="none" stroke="var(--ink-2)" stroke-dasharray="5 5"/>` : "")
        + block(t.sheets[0], c, x, y, k2, deep) + label(x - 8, y + h * k2 / 2 + 5, h, 'text-anchor="end"') + label(x + wide * k2 / 2, y + h * k2 + 18, wide, 'text-anchor="middle"')
        + (c !== null ? label(side, y - n * step * .35 + 5, `${c} channel${c > 1 ? "s" : ""}`) + (c > 8 ? label(side, y - n * step * .35 + 23, "(8 drawn)") : "") : label(side, y + 14, "flat sheet"));
    }
    const across = t.batch === 32 ? 8 : 3, down = t.batch === 32 ? 4 : 1, cw = Math.min((w - 20) / across, t.batch === 32 ? 82 : 190), ch = (H - 34) / down, n = c === null ? 0 : c;
    const deep = t.batch === 32 ? (cw > 60 ? 5 : 2.5) : 14, step = n > 1 ? deep * 1.45 : deep, k = Math.min((cw - 10 - n * step) / 200, (ch - 9 - n * step * .7) / 200), tall = h * k + n * step * .7 + 9;
    return `<rect x="2" y="24" width="${cw * across + 14}" height="${tall * down + 8}" fill="none" stroke="var(--orange)" stroke-width="5"/>` + label(2, 14, `batch: a frame around ${t.batch} images${c === null ? ", all flat" : `, each with ${c} channel${c > 1 ? "s" : ""}`}`)
      + t.sheets.map((image, i) => block(image, c, 12 + (i % across) * cw, 31 + Math.floor(i / across) * tall + n * step * .7, k, deep)).join("");
  });
  function verdict(t) {
    if (t.flat) return ["orange", "The picture is gone", t.images > 1 ? `The pixels of all ${t.images} images are in one row. To keep the images apart, write x.flatten(1).` : "A linear layer can use a row of numbers. A convolution needs height and width."];
    if (size(t) === 4) return t.channel > 3 ? ["orange", "It runs, but it is wrong", `PyTorch reads one image with ${t.channel} channels. Undo, and add the channel in position 1.`]
      : colour && t.batch === 3 ? ["orange", "It runs, but it is wrong", "PyTorch reads three grey images instead of one colour image. Undo, and add the batch at the front."]
      : t.batch === 32 ? ["green", "That is the batch", `32 images, ${t.channel} channel${t.channel > 1 ? "s" : ""}, ${rows(t) * 10} by ${columns(t) * 10} pixels.`] : ["green", "A network accepts this", "It is a batch with a single image."];
    return ["shade", "Not ready for a network", t.batch === null && t.channel === null ? "The batch and the channel are missing." : t.batch === null ? "The batch is missing." : "The channel is missing. It belongs in position 1, after the batch."];
  }
  function showShape() {
    tensor = after(steps); before = steps.length ? after(steps.slice(0, -1)) : tensor;
    const names = tensor.flat ? [["values", shapeOf(tensor)[0]]] : [["batch", tensor.batch], ["channel", tensor.channel], ["height", rows(tensor) * 10], ["width", columns(tensor) * 10]];
    const old = before.flat ? {} : {batch: before.batch, channel: before.channel, height: rows(before) * 10, width: columns(before) * 10}; let at = 0;
    $("#shape").innerHTML = `<p class="shape">${fmt(shapeOf(tensor))}</p><ol>` + names.map(([name, n]) => n === null ? `<li class="none"><b>–</b><span>no ${name}</span></li>`
      : `<li class="${name}${steps.length && old[name] !== n ? " new" : ""}"><b>${n.toLocaleString("en-GB")}</b><span>${name}</span><small>dim ${at++}</small></li>`).join("") + "</ol>";
    $("#ops").innerHTML = [...new Set(OPS.map(o => o[0]))].map(group => `<div><p>${group}</p><div class="ops">${OPS.map(([g, name, code, ok], i) => g === group
      ? `<button type="button" class="btn" data-i="${i}"${ok(tensor) ? "" : " disabled"}><span>${name}</span>${code}</button>` : "").join("")}</div></div>`).join("");
    $("#history").innerHTML = `<span class="c"># x is one ${colour ? "colour" : "grey"} image: ${fmt(shapeOf(after([])))}</span>\n` + steps.map(i => `x = ${OPS[i][2]}${i === 4 ? `   <span class="c"># 32 images, each prepared like x</span>` : ""}`).join("\n");
    $("#happened").textContent = steps.length ? OPS[steps.at(-1)][5](tensor, before) : colour ? "Three sheets, one each for red, green and blue: the image already has channels." : "One flat sheet of numbers: height and width, and nothing else.";
    const [c, head, text] = verdict(tensor); $("#ready").style.setProperty("--c", `var(--${c})`); $("#ready").innerHTML = `<b>${head}</b>${text}`;
    $("#undo").disabled = $("#clear").disabled = !steps.length; drawBlocks();
  }
  $("#ops").onclick = e => { const b = e.target.closest("button"); if (b) { steps.push(+b.dataset.i); showShape(); $("#ops").querySelector(`[data-i="${b.dataset.i}"]`).focus({preventScroll: true}); } };
  $("#undo").onclick = () => { steps.pop(); showShape(); };
  $("#clear").onclick = () => { steps = []; showShape(); };
  choose("#start", v => { colour = v === "colour"; steps = []; showShape(); });
  showShape();
}
{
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
