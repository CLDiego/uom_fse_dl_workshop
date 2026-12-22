// Session 6: Dice against accuracy, the U-Net, aligned masks and the two training phases.
{
  /* 1. A drawn crack with invented probabilities */
  const W = 120, H = 75, truth = new Uint8Array(W * H), prob = new Float32Array(W * H), shade = new Float32Array(W * H);
  let seed = 11; const rnd = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  const CRACK = [[0, 58], [14, 50], [25, 53], [38, 38], [52, 42], [66, 27], [80, 31], [94, 16], [108, 19], [119, 8]], BRANCH = [[52, 42], [58, 55], [70, 62], [74, 74]];
  const near = (x, y, line) => { let best = 99, t = 0; line.slice(1).forEach(([bx, by], i) => { const [ax, ay] = line[i], u = Math.max(0, Math.min(1, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2))), d = Math.hypot(x - ax - u * (bx - ax), y - ay - u * (by - ay)); if (d < best) { best = d; t = (i + u) / (line.length - 1); } }); return [best, t]; };
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const [d, t] = near(x, y, CRACK), [b, u] = near(x, y, BRANCH), i = y * W + x, joint = Math.abs(y - 68 + x * .02);
    truth[i] = d < 1.25 || b < .8;
    const wave = .72 + .28 * Math.sin(t * 19), main = Math.exp(-((d / 1.7) ** 2)) * wave, side = Math.exp(-((b / 1.5) ** 2)) * (.62 - .45 * u), line = x < 46 ? .42 * Math.exp(-((joint / 1.1) ** 2)) : 0;
    prob[i] = Math.min(.97, Math.max(main, side, line) + .07 * rnd());
    shade[i] = 168 + 22 * rnd() + 8 * Math.sin(x / 9) * Math.cos(y / 7) - 118 * Math.exp(-((d / 1.1) ** 2)) - 85 * Math.exp(-((b / .9) ** 2)) - 34 * Math.exp(-((joint / 1.2) ** 2));
  }
  const paint = (id, color) => { const c = $(id).getContext("2d"), im = c.createImageData(W, H); for (let i = 0; i < W * H; i++) im.data.set([...color(i), 255], i * 4); c.putImageData(im, 0, 0); };
  paint("#photo", i => [shade[i], shade[i] * .98, shade[i] * .94]);
  const cut = slider("#cut", v => v.toFixed(2), t => {
    let tp = 0, fn = 0, fp = 0; for (let i = 0; i < W * H; i++) { const p = prob[i] > t; tp += p && truth[i]; fn += !p && truth[i]; fp += p && !truth[i]; }
    paint("#errors", i => { const p = prob[i] > t, g = 226 + (shade[i] - 170) * .25; return p && truth[i] ? [90, 59, 230] : truth[i] ? [226, 73, 44] : p ? [242, 194, 48] : [g, g * .985, g * .95]; });
    $("#acc").textContent = (100 * (1 - (fn + fp) / (W * H))).toFixed(1) + "%"; $("#dice").textContent = (2 * tp / (2 * tp + fn + fp)).toFixed(2); $("#iou").textContent = (tp / (tp + fn + fp)).toFixed(2);
  });
  $("#never").onclick = () => { cut.value = 1; cut.oninput(); };

  /* 2. U-Net. [x, y, title, shape, text]. Positions run from 0 to 1 across the drawing */
  const U = [
    [0, 0, "Input stage", "(32, 256, 256)", "Two 3 by 3 convolutions turn 3 colours into 32 feature maps at full resolution."],
    [.1, 1, "Down 1", "(64, 128, 128)", "Max pooling halves the height and width. Two convolutions double the channels."],
    [.2, 2, "Down 2", "(128, 64, 64)", "Each step sees a larger part of the photo."],
    [.3, 3, "Down 3", "(256, 32, 32)", "This is the skip that the first decoder step receives."],
    [.45, 4, "Bottom", "(512, 16, 16)", "Most channels, least detail. The network knows what is there, but only roughly where."],
    [.6, 3, "Up 1", "(256, 32, 32)", "Double the size: (512, 16, 16) becomes (256, 32, 32). Join the skip: (512, 32, 32). Two convolutions reduce it to 256 channels."],
    [.7, 2, "Up 2", "(128, 64, 64)", "Upsample to (128, 64, 64), join the skip to get 256 channels, reduce to 128."],
    [.8, 1, "Up 3", "(64, 128, 128)", "Upsample to (64, 128, 128), join the skip to get 128 channels, reduce to 64."],
    [.9, 0, "Up 4 and output", "(1, 256, 256)", "Join the last skip, reduce to 32 channels, then a 1 by 1 convolution gives one logit for each pixel. A sigmoid turns it into a probability."],
  ]; let sel = 5;
  const drawU = plotless($("#u"), 330, w => { const X = u => u * (w - 8) / 1, bw = i => [.085, .085, .085, .085, .1, .085, .085, .085, .085][i] * w, Y = l => 10 + l * 66; let s = "";
    for (let i = 0; i < 4; i++) { const j = 8 - i; s += `<path d="M${X(U[i][0]) + bw(i)} ${Y(i) + 22}H${X(U[j][0]) - 4}" stroke="var(--${sel === j ? "red" : "ink"})" stroke-width="${sel === j ? 5 : 2}" stroke-dasharray="7 5"/>`; }
    s += `<text x="${w / 2}" y="${Y(0) + 13}" text-anchor="middle">skip connections</text>`;
    U.forEach(([x, l], i) => { if (i < 8) { const [a, m] = U[i + 1]; s += `<path d="M${X(x) + bw(i) / 2} ${Y(l) + 22}L${X(a) + bw(i + 1) / 2} ${Y(m) + 22}" stroke="var(--ink)" stroke-width="3"/>`; } });
    U.forEach(([x, l, name], i) => { s += `<g tabindex="0" role="button" aria-label="${name}" data-i="${i}" style="cursor:pointer"><rect x="${X(x)}" y="${Y(l)}" width="${bw(i)}" height="44" fill="var(--${i === sel ? "orange" : i < 5 ? "blue" : "pink"})" stroke="var(--ink)" stroke-width="2"/><text class="lab" x="${X(x) + bw(i) / 2}" y="${Y(l) + 27}" text-anchor="middle" style="pointer-events:none">${[32, 64, 128, 256, 512, 256, 128, 64, 1][i]}</text></g>`; });
    return s; });
  const pickU = i => { sel = i; const [, , n, sh, t] = U[i]; $("#uinfo").innerHTML = `<b>${n}: ${sh}</b>${t}`; drawU(); };
  $("#u").onclick = e => { const g = e.target.closest("[data-i]"); if (g) pickU(+g.dataset.i); };
  $("#u").onkeydown = e => { const g = e.target.closest("[data-i]"); if (g && /^(Enter| )$/.test(e.key)) { e.preventDefault(); pickU(+g.dataset.i); $(`[data-i="${sel}"]`, $("#u")).focus(); } };
  pickU(5);

  /* 3. Flip */
  let fi = 0, fm = 0; const LINE = "M20 150 70 120 105 132 160 78 215 92 270 40 320 52 380 18";
  const drawFlip = plotless($("#flipdemo"), w => w * .42, () => { const tf = f => f ? 'transform="translate(400 0) scale(-1 1)"' : "";
    return `<g transform="scale(${$("#flipdemo").clientWidth / 400})"><rect width="400" height="168" fill="#c3bfb5"/><g ${tf(fi)}><path d="${LINE}" fill="none" stroke="#3a3631" stroke-width="7" stroke-linejoin="round"/></g><g ${tf(fm)}><path d="${LINE}" fill="none" stroke="var(--red)" stroke-width="17" stroke-linejoin="round" opacity=".45"/></g></g>`; });
  const showFlip = () => { drawFlip(); const ok = fi === fm; $("#aligned").style.setProperty("--c", `var(--${ok ? "green" : "orange"})`); $("#aligned").innerHTML = ok ? "<b>Aligned</b>The red mask still covers the crack." : "<b>Wrong labels</b>The network now learns that cracks are where they are not."; };
  $("#flipboth").onclick = () => { fm = fi = 1 - fi; showFlip(); }; $("#flipone").onclick = () => { fi = 1 - fi; showFlip(); }; showFlip();

  /* 4. Phases */
  const PH = [
    [["shade", "Encoder: frozen", "ResNet-18 with ImageNet weights. Nothing changes."], ["pink", "Decoder: <span style=\"white-space:nowrap\">1e-3</span>", "New layers, large steps. 5 epochs."], `for p in model.encoder_parameters():
    p.requires_grad = False
optimizer = torch.optim.AdamW(model.decoder_parameters(), lr=1e-3, weight_decay=1e-4)`],
    [["blue", "Encoder: <span style=\"white-space:nowrap\">1e-4</span>", "It already knows a lot, so it takes small steps."], ["pink", "Decoder: <span style=\"white-space:nowrap\">1e-3</span>", "Still ten times faster. 25 epochs."], `for p in model.encoder_parameters():
    p.requires_grad = True
optimizer = torch.optim.AdamW([
    {"params": model.encoder_parameters(), "lr": 1e-4},
    {"params": model.decoder_parameters(), "lr": 1e-3},
], weight_decay=1e-4)`],
    [["pink", "Encoder: <span style=\"white-space:nowrap\">1e-3</span>", "Random weights. It has to learn edges and textures from 300 photos."], ["pink", "Decoder: <span style=\"white-space:nowrap\">1e-3</span>", "Everything learns from the start. 30 epochs."], `model = UNet()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)`]];
  const showPhase = i => { ["#enc", "#dec"].forEach((id, k) => { const [c, h, t] = PH[i][k]; $(id).style.setProperty("--c", `var(--${c})`); $(id).innerHTML = `<b>${h}</b>${t}`; }); $("#phasecode").textContent = PH[i][2]; };
  choose("#phase", v => showPhase(+v)); showPhase(0);

  /* 5. Validation Dice */
  plot($("#gainplot"), {height: 340, x: [1, 30], y: [.45, .82], xTicks: [[1], [10], [20], [30]], yTicks: [[.5], [.6], [.7], [.8]], xLabel: "Epoch", yLabel: "Validation Dice"}, p => {
    p.inside.innerHTML = `<rect x="${p.X(1)}" y="0" width="${p.X(5) - p.X(1)}" height="${p.h}" fill="var(--violet-2)" opacity=".5"/>` + [["scratch", "red", 'stroke-dasharray="8 5"'], ["pretrained", "violet", ""]].map(([k, c, d]) => `<path d="${path(DICE[k].map((v, i) => [p.X(i + 1), p.Y(v)]))}" fill="none" stroke="var(--${c})" stroke-width="3.5" ${d}/>`).join("");
    p.over.innerHTML = `<text class="lab" x="${p.X(1) + 4}" y="${p.m.t + 14}">frozen</text>`;
  });
}
