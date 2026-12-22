// A small SVG plotting helper: scales, axes and redraw on resize.
function plot(svg, {height, x, y, xTicks, yTicks, xLabel, yLabel, log = false, square = false}, draw) {
  const f = log ? Math.log10 : v => v;
  function render() {
    const w = svg.clientWidth; if (!w) return;
    const h = square ? w : height, m = {l: 46, r: 20, t: 26, b: 44};
    const X = v => m.l + (w - m.l - m.r) * (f(v) - f(x[0])) / (f(x[1]) - f(x[0]));
    const Y = v => h - m.b - (h - m.t - m.b) * (v - y[0]) / (y[1] - y[0]);
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.style.height = h + "px";
    const id = svg.id + "-clip";
    svg.innerHTML = `<clipPath id="${id}"><rect x="${m.l}" y="${m.t}" width="${w - m.l - m.r}" height="${h - m.t - m.b}"/></clipPath>`
      + yTicks.map(([v, t]) => `<path d="M${m.l} ${Y(v)}H${w - m.r}" stroke="var(--rule)"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${t ?? v}</text>`).join("")
      + xTicks.map(([v, t]) => `<path d="M${X(v)} ${h - m.b}v5" stroke="var(--ink)"/><text x="${X(v)}" y="${h - m.b + 19}" text-anchor="middle">${t ?? v}</text>`).join("")
      + `<path d="M${m.l} ${h - m.b}H${w - m.r}" stroke="var(--ink)"/><text x="${m.l - 38}" y="13">${yLabel}</text><text x="${w - m.r}" y="${h - 5}" text-anchor="end">${xLabel}</text>`
      + `<g clip-path="url(#${id})"></g><g></g>`;
    const [inside, over] = svg.querySelectorAll(":scope > g");
    draw({X, Y, w, h, m, inside, over});
  }
  new ResizeObserver(render).observe(svg);
  return render;
}
const path = pts => "M" + pts.map(p => p.map(v => v.toFixed(1)).join(" ")).join("L");
// An SVG without axes. draw(width, height) returns its contents.
function plotless(svg, height, draw) {
  const render = () => { const w = svg.clientWidth; if (!w) return; const h = typeof height === "function" ? height(w) : height;
    svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.style.height = h + "px"; svg.innerHTML = draw(w, h); };
  new ResizeObserver(render).observe(svg);
  return render;
}
