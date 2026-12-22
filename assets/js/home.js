// The drawing on each poster tile, and the schedule.
{
  const set = (id, html) => { const el = document.getElementById(id); if (el) el.innerHTML = html; };
  const line = (pts, w, extra = "") => `<polyline points="${pts.map(p => p.map(v => v.toFixed(1)).join()).join(" ")}" fill="none" stroke="currentColor" stroke-width="${w}" ${extra}/>`;

  // Title: a network with three inputs, two hidden layers and one output
  { const L = [3, 5, 5, 1].map((n, l) => Array.from({length: n}, (_, i) => [14 + l * 90.6, 65 + (i - (n - 1) / 2) * 27]));
    set("art0", L.slice(1).map((B, l) => L[l].map((a, i) => B.map((b, j) => `<path d="M${a}L${b}" stroke="currentColor" stroke-width="${.6 + (i * 5 + j * 3 + l) % 4}"/>`).join("")).join("")).join("")
      + L.flat().map((p, i) => `<circle cx="${p[0]}" cy="${p[1]}" r="10.5" fill="${["var(--paper)", "currentColor", "var(--violet)"][i % 3]}" stroke="currentColor" stroke-width="3"/>`).join("")); }

  // 1: a real heart-sound recording
  set("art1", Array.from({length: 100}, (_, i) => Math.max(...HEART.normal.slice(i * 6, i * 6 + 6)) / Math.max(...HEART.normal)).map((v, i) => `<rect x="${i * 2.4}" y="${50 - 48 * v}" width="1.5" height="${96 * v}" fill="currentColor"/>`).join(""));

  // 2: one measured noise spectrum and the straight line that cannot follow it
  { const d = SPECTRA["39.6"], X = f => 14 + 212 * Math.log10(f / 200) / Math.log10(62.5), Y = s => 92 - 82 * (s - 109) / 21;
    set("art2", line([[14, 24], [226, 78]], 3, 'stroke-dasharray="7 6"') + line(d.map(([f, s]) => [X(f), Y(s)]), 6, 'stroke-linejoin="round"')
      + d.map(([f, s]) => `<circle cx="${X(f)}" cy="${Y(s)}" r="5.5" fill="var(--paper)" stroke="currentColor" stroke-width="2.5"/>`).join("")); }

  // 3: training loss falls, validation loss turns back up
  { const t = [...Array(40).keys()], X = i => 6 + i * 5.8;
    set("art3", line(t.map(i => [X(i), 92 - 80 * Math.exp(-i / 9)]), 6) + line(t.map(i => [X(i), 82 - 70 * Math.exp(-i / 7) - .045 * Math.max(0, i - 14) ** 2]), 6, 'stroke-dasharray="10 7"')
      + `<path d="M${X(16)} 4V96" stroke="currentColor" stroke-width="2"/>`); }

  // 5: a kernel sliding over a scratch
  { const N = 16, M = 10; let s = "";
    for (let y = 0; y < M; y++) for (let x = 0; x < N; x++) {
      const d = Math.abs(x - (4 + y * .75)), v = 26 + 200 * Math.exp(-d * d * 1.3) + ((x * 7 + y * 13) % 5) * 9;
      s += `<rect x="${x * 10}" y="${y * 10}" width="9.4" height="9.4" fill="rgb(${v},${v * .97},${v * .92})"/>`; }
    const still = matchMedia("(prefers-reduced-motion:reduce)").matches, stops = [];
    for (let y = 1; y < 8; y += 2) for (let x = 1; x < 13; x += 2) stops.push(`${x * 10} ${y * 10}`);
    set("art5", s + `<g transform="translate(70 30)"><path d="M0 0h29.4v29.4h-29.4z" fill="none" stroke="#ff6a45" stroke-width="3"/>${still ? "" :
      `<animateTransform attributeName="transform" type="translate" calcMode="discrete" dur="9s" repeatCount="indefinite" values="${stops.join(";")}"/>`}</g>`); }

  // 6: a crack and its mask
  { const c = "M2 70 28 58 41 66 66 40 84 48 104 30 120 34 142 12 158 18", b = "M66 40 72 62 66 78 78 96";
    set("art6", `<path d="${c}${b}" fill="none" stroke="currentColor" stroke-width="15" stroke-linejoin="round" opacity=".22"/><path d="${c}${b}" fill="none" stroke="currentColor" stroke-width="5" stroke-linejoin="bevel"/>`); }

  // 7: one patch attends to the others
  { let s = "", q = [2, 2], w = [[0,1,.5],[1,4,.9],[3,1,.35],[4,3,.7],[6,1,.95],[7,3,.45],[5,4,.3]];
    for (let y = 0; y < 5; y++) for (let x = 0; x < 8; x++) { const h = w.find(v => v[0] === x && v[1] === y);
      s += `<rect x="${x * 20 + 1}" y="${y * 20 + 1}" width="18" height="18" fill="currentColor" opacity="${x === q[0] && y === q[1] ? 1 : h ? .15 + h[2] * .6 : .12}"/>`; }
    set("art7", s + w.map(([x, y, a]) => `<path d="M50 50Q${(50 + x * 20 + 10) / 2} ${Math.min(50, y * 20) - 16} ${x * 20 + 10} ${y * 20 + 10}" fill="none" stroke="currentColor" stroke-width="${1 + a * 3}"/>`).join("")); }

  // Schedule
  const other = [[1,"12:00 – 12:15","Welcome, set-up and troubleshooting"],[1,"14:15 – 14:30","Break"],[1,"15:45 – 16:00","Break"],[1,"16:45 – 17:00","Questions and close of Day 1"],
    [2,"12:00 – 12:10","Set-up and recap"],[2,"13:25 – 13:40","Break"],[2,"14:55 – 15:10","Break"],[2,"16:25 – 17:00","Wrap-up: your own research, GPU computing on CSF3, questions"]];
  document.getElementById("day0").innerHTML = `<li><span>At home</span><span><a href="${LINKS.page(PRE)}">0. ${PRE.name}</a><small>${PRE.note}</small></span></li>`;
  for (const day of [1, 2]) document.getElementById("day" + day).innerHTML = [
    ...SESSIONS.filter(s => s.day === day).map(s => [s.time, `<a href="${LINKS.page(s)}">${s.n}. ${s.name}</a><small>${s.note}</small>`]),
    ...other.filter(o => o[0] === day).map(o => [o[1], o[2]])]
    .sort((a, b) => a[0] < b[0] ? -1 : 1).map(([t, h]) => `<li><span>${t}</span><span>${h}</span></li>`).join("");
}
