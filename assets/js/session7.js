// Session 7: attention between words, patches, few labels, anomaly scores and a guide to choosing.
{
  /* 1. Attention */
  const WORDS = ["rust", "corrosion", "crack", "fracture", "cloud", "sky"], E = [[2, .2, 0, .1], [1.8, .4, 0, 0], [.3, 2, 0, .1], [.2, 1.7, .1, 0], [0, 0, 2, .5], [.1, 0, 1.8, .8]];
  let q = 4, scaled = true;
  const weights = () => E.map(a => { const s = E.map(b => a.reduce((t, v, i) => t + v * b[i], 0) / (scaled ? 2 : 1)).map(Math.exp), n = s.reduce((x, y) => x + y); return s.map(v => v / n); });
  const drawRays = plotless($("#rays"), 210, w => { const r = weights()[q], X = i => (i + .5) * w / 6; const small = w < 460 ? 11 : 15;
    return r.map((v, i) => `<path d="M${X(q)} 44C${X(q)} 100 ${X(i)} 90 ${X(i)} 150" fill="none" stroke="var(--violet)" stroke-width="${1 + 26 * v}" opacity="${.35 + .65 * v}"/>`).join("")
      + `<text class="lab" x="${X(q)}" y="30" text-anchor="middle" style="font-size:${small + 4}px">${WORDS[q]}</text>` + r.map((v, i) => `<text class="lab" x="${X(i)}" y="174" text-anchor="middle" style="font-size:${small}px">${WORDS[i]}</text><text x="${X(i)}" y="195" text-anchor="middle">${Math.round(100 * v)}%</text>`).join(""); });
  function showWords() { drawRays(); $("#wtable").innerHTML = `<tr><th></th>${WORDS.map(w => `<th style="text-align:center;padding:8px 6px">${w}</th>`).join("")}</tr>` + weights().map((r, i) => `<tr${i === q ? ' style="outline:3px solid var(--ink);outline-offset:-3px"' : ""}><th style="padding-left:10px">${WORDS[i]}</th>${r.map(v => `<td style="padding:10px 6px;text-align:center;background:rgba(90,59,230,${v});color:${v > .5 ? "#fff" : "inherit"}">${v.toFixed(2)}</td>`).join("")}</tr>`).join(""); }
  $("#word").insertAdjacentHTML("beforeend", WORDS.map((w, i) => `<button type="button" data-v="${i}" aria-pressed="${i === q}">${w}</button>`).join(""));
  choose("#word", v => { q = +v; showWords(); }); choose("#scale", v => { scaled = v === "1"; showWords(); }); showWords();

  /* 2. Patches */
  let size = 224, patch = 16; const big = v => v >= 1e9 ? (v / 1e9).toFixed(1) + " billion" : v >= 1e6 ? (v / 1e6).toFixed(v < 1e7 ? 1 : 0) + " million" : v.toLocaleString("en-GB");
  const drawCut = plotless($("#cutup"), w => Math.min(w - 90, 380), (w, h) => { const n = size / patch, c = h / n, gap = c > 8 ? 2 : c > 4 ? 1 : .25; let d = ["", ""];
    if (n > 128) { const k = 128, cc = h / k; for (let y = 0; y < k; y++) for (let x = 0; x < k; x++) d[+(Math.abs(x - 22 - y * .55 - 6 * Math.sin(y / 13)) < 5)] += `M${x * cc} ${y * cc}h${cc * .8}v${cc * .8}h${-cc * .8}z`; return `<path d="${d[0]}" fill="var(--violet-2)"/><path d="${d[1]}" fill="var(--violet)"/><text x="${h + 12}" y="20">${n} by ${n}, drawn</text><text x="${h + 12}" y="38">as 128 by 128</text>`; }
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const u = (x + .5) / n * 128, v = (y + .5) / n * 128; d[+(Math.abs(u - 22 - v * .55 - 6 * Math.sin(v / 13)) < Math.max(5, 40 / n))] += `M${(x * c).toFixed(1)} ${(y * c).toFixed(1)}h${(c - gap).toFixed(2)}v${(c - gap).toFixed(2)}h${(gap - c).toFixed(2)}z`; }
    return `<path d="${d[0]}" fill="var(--violet-2)"/><path d="${d[1]}" fill="var(--violet)"/><text x="${h + 12}" y="20">${n} by ${n}</text><text x="${h + 12}" y="38">patches</text>`; });
  const showCut = () => { const n = (size / patch) ** 2; $("#ntok").textContent = n.toLocaleString("en-GB"); $("#npair").textContent = big(n * n); $("#tlen").textContent = (patch * patch).toLocaleString("en-GB"); drawCut(); };
  choose("#isize", v => { size = +v; showCut(); }); choose("#psize", v => { patch = +v; showCut(); }); showCut();

  /* 3. Few labels */
  const SHOTS = Object.keys(FEW_SHOT), mean = a => a.reduce((x, y) => x + y) / a.length;
  plot($("#fewplot"), {height: 380, x: [-.4, 4.4], y: [70, 101], xTicks: SHOTS.map((s, i) => [i, s]), yTicks: [[70, "70%"], [80, "80%"], [90, "90%"], [100, "100%"]], xLabel: "Labelled images per class", yLabel: "Test accuracy"}, p => {
    p.inside.innerHTML = `<path d="${path(SHOTS.map((s, i) => [p.X(i), p.Y(mean(FEW_SHOT[s]))]))}" fill="none" stroke="var(--violet)" stroke-width="3.5"/>` + SHOTS.map((s, i) => FEW_SHOT[s].map((v, k) => `<circle cx="${p.X(i) + (k - 1) * 9}" cy="${p.Y(v)}" r="6" fill="var(--red)" stroke="var(--paper)" stroke-width="2"><title>${v}%</title></circle>`).join("")).join("");
    p.over.innerHTML = `<text class="lab" x="${p.X(0) + 24}" y="${p.Y(79.3) + 5}">one dot for each random choice</text>`;
  });
  $("#fewtable").innerHTML = `<tr><th>Labels per class</th>${SHOTS.map(s => `<th class="num-col">${s}</th>`).join("")}</tr><tr><td>Average of three</td>${SHOTS.map(s => `<td class="num-col">${mean(FEW_SHOT[s]).toFixed(1)}%</td>`).join("")}</tr>`;

  /* 4. Metal nuts */
  let limit = 32; const KINDS = ["good", "bent", "color", "flip", "scratch"];
  const drawNuts = plotless($("#nutplot"), 5 * 58 + 34, w => { const l = 74, X = v => l + (w - l - 12) * (v - 20) / 31; let s = `<rect x="${X(limit)}" y="0" width="${Math.max(0, w - X(limit))}" height="290" fill="var(--orange)" opacity=".28"/>`;
    KINDS.forEach((k, r) => { s += `<text class="lab" x="0" y="${r * 58 + 33}">${k === "color" ? "colour" : k}</text><path d="M${l} ${r * 58 + 57}H${w}" stroke="var(--rule)"/>` + NUTS[k].map((v, i) => `<circle cx="${X(v)}" cy="${r * 58 + 16 + (i * 13) % 27}" r="5.5" fill="var(--${k === "good" ? "violet" : "red"})" stroke="var(--paper)" stroke-width="1.5"><title>score ${v}</title></circle>`).join(""); });
    return s + `<path d="M${X(limit)} 0V290" stroke="var(--ink)" stroke-width="3"/>` + [20, 30, 40, 50].map(v => `<text x="${X(v)}" y="308" text-anchor="middle">${v}</text>`).join("") + `<text x="${w}" y="322" text-anchor="end">Anomaly score</text>`; });
  slider("#lim", v => v.toFixed(1), v => { limit = v; const over = k => NUTS[k].filter(x => x > v).length; $("#caught").textContent = over("bent") + over("color") + over("flip") + over("scratch"); $("#falsea").textContent = over("good"); drawNuts(); });

  /* 5. Which approach */
  const CASES = [["Only normal samples", "Memory bank on frozen features", "Nothing to train. Remember normal patches from DINOv2 and flag what is far away. This is the method above."],
    ["Under 50 labels per class", "Frozen DINOv2 and a linear classifier", "Strong features that are hard to overfit. Also the right choice for a quick check of whether your idea can work."],
    ["50 to 5,000 labels", "Fine-tune a pretrained CNN or U-Net", "It learns your own domain, and trains quickly on one GPU. See Sessions 5 and 6."],
    ["More than 5,000 labels", "Fine-tune a Vision Transformer", "It keeps improving with more data, and sees structure across the whole image."],
    ["It must run on an instrument", "A compact CNN such as MobileNet", "Small and fast enough for real time. The one in Session 5 has about 135,000 parameters."],
    ["A table of numbers", "Boosted trees first", "On small tables, gradient-boosted trees train in seconds and often match a network. See Session 2."]];
  $("#mydata").innerHTML = CASES.map(([n], i) => `<button type="button" class="btn" style="font-family:var(--sans);font-weight:600" data-v="${i}" aria-pressed="${!i}">${n}</button>`).join("");
  const advise = i => $("#advice").innerHTML = `<b>${CASES[i][1]}</b>${CASES[i][2]}`; choose("#mydata", v => advise(+v)); advise(0);
}
