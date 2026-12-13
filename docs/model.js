// Forward pass of the small 1-D CNN, written in plain JavaScript.
// Weights come from Keras (see notebook 05). A window is an array of 128 rows x 6 channels.
const HAR = (() => {
  let M = null;
  function conv1d(x, L) {            // x: [T][Cin]; Keras kernel layout [k][Cin][Cout], 'same' padding
    const T = x.length, k = L.k, cin = L.cin, cout = L.cout, pad = Math.floor((k - 1) / 2);
    const W = L.kernel, out = new Array(T);
    for (let t = 0; t < T; t++) {
      const row = new Float32Array(cout);
      for (let o = 0; o < cout; o++) row[o] = L.bias[o];
      for (let j = 0; j < k; j++) {
        const tt = t + j - pad; if (tt < 0 || tt >= T) continue;
        const xin = x[tt];
        for (let c = 0; c < cin; c++) {
          const v = xin[c]; if (v === 0) continue;
          const base = (j * cin + c) * cout;
          for (let o = 0; o < cout; o++) row[o] += v * W[base + o];
        }
      }
      for (let o = 0; o < cout; o++) if (row[o] < 0) row[o] = 0;   // ReLU
      out[t] = row;
    }
    return out;
  }
  function maxpool(x, size) {
    const out = [], n = Math.floor(x.length / size);
    for (let i = 0; i < n; i++) {
      const r = Float32Array.from(x[i * size]);
      for (let j = 1; j < size; j++) { const s = x[i * size + j]; for (let c = 0; c < r.length; c++) if (s[c] > r[c]) r[c] = s[c]; }
      out.push(r);
    }
    return out;
  }
  function gap(x) {
    const r = new Float32Array(x[0].length);
    for (const row of x) for (let c = 0; c < r.length; c++) r[c] += row[c];
    for (let c = 0; c < r.length; c++) r[c] /= x.length;
    return r;
  }
  function dense(v, L) {
    const out = new Float32Array(L.cout);
    for (let o = 0; o < L.cout; o++) { let s = L.bias[o]; for (let i = 0; i < L.cin; i++) s += v[i] * L.kernel[i * L.cout + o]; out[o] = s; }
    return out;
  }
  function softmax(z) { const m = Math.max(...z); const e = z.map(v => Math.exp(v - m)); const s = e.reduce((a, b) => a + b, 0); return Array.from(e, v => v / s); }
  async function load(url) { M = await (await fetch(url)).json(); return M; }
  function predict(win) {            // win: [128][6] in g and rad/s, dataset axes
    let x = win.map(r => Float32Array.from(r, (v, c) => (v - M.mean[c]) / M.std[c]));
    let v = null;
    for (const L of M.layers) {
      if (L.type === "conv1d") x = conv1d(x, L);
      else if (L.type === "maxpool") x = maxpool(x, L.size);
      else if (L.type === "gap") v = gap(x);
      else if (L.type === "dense") v = dense(v, L);
    }
    return softmax(v);
  }
  return { load, predict, get model() { return M; } };
})();
