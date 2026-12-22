// A network with one input, one hidden layer and one output, trained with Adam on the full batch.
const ACT = {none: [z => z, () => 1], relu: [z => Math.max(0, z), z => +(z > 0)], tanh: [Math.tanh, z => 1 - Math.tanh(z) ** 2]};
class TinyNet {
  constructor(H, act, seed) {
    let s = seed * 7919 + 17; const rnd = () => { s = (s * 1103515245 + 12345) % 2147483648; return s / 1073741824 - 1; };
    const n = 3 * H + 1, p = new Float64Array(n);                      // input weights, hidden biases, output weights, output bias
    for (let i = 0; i < H; i++) { p[i] = (i % 2 ? -1 : 1) * (1 + rnd() / 2); p[H + i] = rnd(); p[2 * H + i] = rnd() / Math.sqrt(H); }  // each neuron starts with its bend inside the data
    Object.assign(this, {H, act, p, m: new Float64Array(n), v: new Float64Array(n), t: 0});
  }
  predict(x) { const {H, p} = this, f = ACT[this.act][0]; let o = p[3 * H]; for (let i = 0; i < H; i++) o += p[2 * H + i] * f(p[i] * x + p[H + i]); return o; }
  step(xs, ys, lr) {
    const {H, p, m, v} = this, [f, df] = ACT[this.act], g = new Float64Array(p.length), N = xs.length;
    for (let k = 0; k < N; k++) { const e = 2 * (this.predict(xs[k]) - ys[k]) / N;
      for (let i = 0; i < H; i++) { const z = p[i] * xs[k] + p[H + i], d = e * p[2 * H + i] * df(z); g[i] += d * xs[k]; g[H + i] += d; g[2 * H + i] += e * f(z); }
      g[3 * H] += e; }
    this.t++;
    for (let i = 0; i < p.length; i++) { m[i] = .9 * m[i] + .1 * g[i]; v[i] = .999 * v[i] + .001 * g[i] ** 2;
      p[i] -= lr * (m[i] / (1 - .9 ** this.t)) / (Math.sqrt(v[i] / (1 - .999 ** this.t)) + 1e-8); }
  }
}
