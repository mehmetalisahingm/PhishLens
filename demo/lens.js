/* PhishLens: tarayıcıda çalışan CNN çıkarımı (bağımlılık yok). Ağırlıklar scripts/export_web_model.py ile üretilir. */
(function (root) {
  "use strict";
  const PAD = 0, UNK = 1;

  function f32(a) { return Float32Array.from(a); }

  function prepare(m) {
    return Object.assign({}, m, {
      embW: f32(m.embed.w),
      convs: m.convs.map(c => Object.assign({}, c, { w: f32(c.w), b: f32(c.b) })),
      fc1: Object.assign({}, m.fc1, { w: f32(m.fc1.w), b: f32(m.fc1.b) }),
      fc2: Object.assign({}, m.fc2, { w: f32(m.fc2.w), b: f32(m.fc2.b) }),
    });
  }

  /* URL → sabit uzunlukta id dizisi (Python CharVocab.encode ile aynı: kod noktası, sondan kes, sağdan doldur). */
  function encode(m, url) {
    const chars = Array.from(url).slice(0, m.maxLen);
    const ids = new Int32Array(m.maxLen);
    for (let i = 0; i < chars.length; i++) {
      const id = m.vocab[chars[i]];
      ids[i] = id === undefined ? UNK : id;
    }
    return { ids, chars };
  }

  function conv(inp, L, inC, c) {
    const out = new Float32Array(L * c.outC), k = c.k, pad = k >> 1, w = c.w;
    for (let t = 0; t < L; t++) {
      for (let o = 0; o < c.outC; o++) {
        let s = c.b[o];
        for (let kk = 0; kk < k; kk++) {
          const tt = t + kk - pad;
          if (tt < 0 || tt >= L) continue;
          let wi = (o * k + kk) * inC, ii = tt * inC;
          for (let ch = 0; ch < inC; ch++) s += w[wi++] * inp[ii++];
        }
        out[t * c.outC + o] = s > 0 ? s : 0;
      }
    }
    return out;
  }

  function maxPool(x, L, C) {
    const out = new Float32Array(C).fill(-Infinity);
    for (let t = 0; t < L; t++) for (let c = 0; c < C; c++) { const v = x[t * C + c]; if (v > out[c]) out[c] = v; }
    return out;
  }

  function dense(x, d, relu) {
    const out = new Float32Array(d.out);
    for (let o = 0; o < d.out; o++) {
      let s = d.b[o];
      for (let i = 0; i < d.in; i++) s += d.w[o * d.in + i] * x[i];
      out[o] = relu && s < 0 ? 0 : s;
    }
    return out;
  }

  /* z = logit(kimlik avı) − logit(meşru); olasılık = sigmoid(z). */
  function logit(m, ids) {
    const L = m.maxLen, d = m.embed.d, e = new Float32Array(L * d);
    for (let t = 0; t < L; t++) e.set(m.embW.subarray(ids[t] * d, ids[t] * d + d), t * d);
    let feat;
    if (m.arch === "stack") {
      let h = e, inC = d;
      for (const c of m.convs) { h = conv(h, L, inC, c); inC = c.outC; }
      feat = maxPool(h, L, inC);
    } else {
      const parts = m.convs.map(c => maxPool(conv(e, L, d, c), L, c.outC));
      feat = new Float32Array(parts.reduce((s, p) => s + p.length, 0));
      let off = 0; for (const p of parts) { feat.set(p, off); off += p.length; }
    }
    const l = dense(dense(feat, m.fc1, true), m.fc2, false);
    return l[1] - l[0];
  }

  const prob = z => 1 / (1 + Math.exp(-z));

  /* Her karakteri sırayla UNK yaparak z'nin ne kadar değiştiğini ölçer (pozitif = karakter kimlik avı yönünde iter). */
  function occlusionStep(m, ids, zFull, i) {
    const saved = ids[i]; ids[i] = UNK;
    const z = logit(m, ids); ids[i] = saved;
    return zFull - z;
  }

  const api = { prepare, encode, logit, prob, occlusionStep, PAD, UNK };
  if (typeof module !== "undefined" && module.exports) module.exports = api; else root.Lens = api;
})(typeof self !== "undefined" ? self : this);
