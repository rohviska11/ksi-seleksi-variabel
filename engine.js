// Mesin simulasi SA, GA, dan hybrid SA-GA di browser, dengan jejak setiap langkah untuk animasi.
// Rumus mengikuti src/ksi_fs/{sa,ga,hybrid}.py. Classifier fitness: regresi logistik
// (shortcut: RF di browser terlalu lambat untuk ratusan evaluasi fitness; ganti ke RF di Web Worker bila perlu setara).
const Engine = (() => {
  function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
  const shuffle = (a, r) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
  const tick = () => new Promise(res => setTimeout(res, 0));
  const isNum = v => v !== '' && !Number.isNaN(+v);

  function parseCSV(text) {
    const nl = text.indexOf('\n'), first = nl < 0 ? text : text.slice(0, nl);
    const delim = [',', ';', '\t'].sort((a, b) => first.split(b).length - first.split(a).length)[0];
    const rows = []; let row = [], cur = '', q = false;
    for (let i = 0; i < text.length; i++) {
      const c = text[i];
      if (q) { if (c === '"') { if (text[i + 1] === '"') { cur += '"'; i++; } else q = false; } else cur += c; }
      else if (c === '"') q = true;
      else if (c === delim) { row.push(cur); cur = ''; }
      else if (c === '\n' || c === '\r') { if (c === '\r' && text[i + 1] === '\n') i++; row.push(cur); cur = ''; if (row.some(v => v !== '')) rows.push(row); row = []; }
      else cur += c;
    }
    row.push(cur); if (row.some(v => v !== '')) rows.push(row);
    const head = rows.shift().map(h => h.trim());
    return { head, rows: rows.filter(r => r.length === head.length).map(r => r.map(v => v.trim())) };
  }

  // Pra-pemrosesan dari data latih saja: numerik -> imputasi rata-rata + standardisasi,
  // kategorik <= 20 level -> one-hot, lebih dari itu -> frequency encoding. Satu blok kolom per variabel asli.
  function prepare(raw, o) {
    const r = rng(o.seed);
    let rows = raw.rows.filter(x => x[o.target] !== '');
    if (rows.length > o.maxRows) rows = shuffle(rows.slice(), r).slice(0, o.maxRows);
    const y = Int8Array.from(rows, x => x[o.target] === o.pos ? 1 : 0);
    const tr = [], te = [];
    [0, 1].forEach(c => { const idx = shuffle([...y.keys()].filter(i => y[i] === c), r); const nt = Math.round(idx.length * .3); te.push(...idx.slice(0, nt)); tr.push(...idx.slice(nt)); });
    if (!tr.some(i => y[i]) || tr.every(i => y[i])) throw new Error('Target hanya punya satu kelas pada data latih.');
    const blocks = [], cols = [];
    for (const v of o.vars) {
      const vals = rows.map(x => x[v]), trv = tr.map(i => vals[i]).filter(s => s !== '');
      const start = cols.length, forceCat = o.catVars && o.catVars.has(raw.head[v]);
      if (!forceCat && trv.length && trv.filter(isNum).length >= .95 * trv.length) {
        const nums = trv.filter(isNum).map(Number), m = nums.reduce((a, b) => a + b, 0) / nums.length;
        const s = Math.sqrt(nums.reduce((a, b) => a + (b - m) ** 2, 0) / nums.length) || 1;
        cols.push(i => ((isNum(vals[i]) ? +vals[i] : m) - m) / s);
      } else {
        const fr = {}; tr.forEach(i => fr[vals[i]] = (fr[vals[i]] || 0) + 1);
        const lv = Object.keys(fr);
        if (lv.length <= 20) lv.slice(1).forEach(l => cols.push(i => vals[i] === l ? 1 : 0));
        else { const fv = lv.map(l => fr[l] / tr.length), m = fv.reduce((a, b) => a + b, 0) / fv.length, s = Math.sqrt(fv.reduce((a, b) => a + (b - m) ** 2, 0) / fv.length) || 1; cols.push(i => ((fr[vals[i]] || 0) / tr.length - m) / s); }
      }
      if (cols.length > start) blocks.push({ name: raw.head[v], cols: [...Array(cols.length - start).keys()].map(j => start + j) });
    }
    const D = cols.length, X = new Float64Array(rows.length * D);
    for (let i = 0; i < rows.length; i++) for (let j = 0; j < D; j++) X[i * D + j] = cols[j](i);
    const fold = new Int8Array(rows.length).fill(-1);
    [0, 1].forEach(c => shuffle(tr.filter(i => y[i] === c), r).forEach((i, n) => fold[i] = n % o.k));
    return { X, y, D, blocks, tr, te, fold, k: o.k, p: blocks.length, names: blocks.map(b => b.name), n: rows.length };
  }

  function fitLR(E, idx, cols, cw) {
    const { X, y, D } = E, m = cols.length, n = idx.length, w = new Float64Array(m + 1), g = new Float64Array(m + 1);
    let n1 = 0; for (const i of idx) n1 += y[i];
    const bal = cw && n1 > 0 && n1 < n, w1 = bal ? n / (2 * n1) : 1, w0 = bal ? n / (2 * (n - n1)) : 1;
    for (let it = 0; it < 60; it++) {
      g.fill(0);
      for (const i of idx) {
        let z = w[m]; const o = i * D; for (let j = 0; j < m; j++) z += w[j] * X[o + cols[j]];
        const e = (1 / (1 + Math.exp(-z)) - y[i]) * (y[i] ? w1 : w0);
        for (let j = 0; j < m; j++) g[j] += e * X[o + cols[j]]; g[m] += e;
      }
      for (let j = 0; j <= m; j++) w[j] -= .5 * (g[j] / n + (j < m ? 1e-3 * w[j] : 0));
    }
    return w;
  }
  function predict(E, w, idx, cols) {
    const { X, D } = E, m = cols.length;
    return idx.map(i => { let z = w[m]; for (let j = 0; j < m; j++) z += w[j] * X[i * D + cols[j]]; return 1 / (1 + Math.exp(-z)); });
  }
  function scores(yt, pr) {
    let tp = 0, fp = 0, tn = 0, fn = 0;
    yt.forEach((t, i) => { const p = pr[i] >= .5; if (t && p) tp++; else if (t) fn++; else if (p) fp++; else tn++; });
    const prec = tp + fp ? tp / (tp + fp) : 0, rec = tp + fn ? tp / (tp + fn) : 0, spec = tn + fp ? tn / (tn + fp) : 0;
    const o = pr.map((p, i) => [p, yt[i]]).sort((a, b) => a[0] - b[0]); let rs = 0, np = 0;
    for (let i = 0; i < o.length;) { let j = i; while (j < o.length && o[j][0] === o[i][0]) j++; const rk = (i + j + 1) / 2; for (let q = i; q < j; q++) if (o[q][1]) { rs += rk; np++; } i = j; }
    const nn = o.length - np;
    return { acc: (tp + tn) / yt.length, prec, rec, f1: prec + rec ? 2 * prec * rec / (prec + rec) : 0, bal: (rec + spec) / 2, auc: np && nn ? (rs - np * (np + 1) / 2) / (np * nn) : NaN, tp, fp, tn, fn };
  }
  const colsOf = (E, mask) => mask.flatMap((b, i) => b ? E.blocks[i].cols : []);

  // F(S) = alpha * E(S) + (1 - alpha) * |S| / p, E dari inner k-fold, dengan cache
  function makeFitness(E, o) {
    const cache = new Map();
    const fn = mask => {
      const key = mask.join(''); if (cache.has(key)) return cache.get(key);
      const S = mask.reduce((a, b) => a + b, 0); let val = 1;
      if (S) {
        const cols = colsOf(E, mask); let err = 0;
        for (let f = 0; f < E.k; f++) {
          const fit = E.tr.filter(i => E.fold[i] !== f), ev = E.tr.filter(i => E.fold[i] === f);
          const s = scores(ev.map(i => E.y[i]), predict(E, fitLR(E, fit, cols, o.cw), ev, cols));
          err += 1 - (o.err === 'acc' ? s.acc : o.err === 'bal' ? s.bal : s.f1);
        }
        val = o.alpha * err / E.k + (1 - o.alpha) * S / E.p;
      }
      cache.set(key, val); fn.evals++; return val;
    };
    fn.evals = 0; return fn;
  }
  function testEval(E, mask, cw) {
    const cols = colsOf(E, mask); return scores(E.te.map(i => E.y[i]), predict(E, fitLR(E, E.tr, cols, cw), E.te, cols));
  }
  const ensureNonempty = (m, r) => { if (!m.some(Boolean)) m[Math.floor(r() * m.length)] = 1; return m; };
  const randMask = (p, r, q = .5) => ensureNonempty(Array.from({ length: p }, () => r() < q ? 1 : 0), r);

  // ---------------- SA ----------------
  function temperature(s, k, T0, Tmin, rate, K) {
    const t = s === 'geometric' ? T0 * rate ** k : s === 'linear' ? T0 - k * (T0 - Tmin) / K : T0 / Math.log(k + Math.E);
    return Math.max(t, Tmin);
  }
  async function runSA(fit, p, o, r, progress) {
    let cur = o.x0 ? o.x0.slice() : randMask(p, r, o.init ?? .5), fc = fit(cur), best = cur.slice(), fb = fc;
    let T0 = o.t0mode === 'manual' ? o.T0 : 2 * p; const calib = { f0: fc, probes: [] };
    if (o.t0mode === 'calibrated') {
      for (let i = 0; i < o.probes; i++) { const nb = cur.slice(), j = Math.floor(r() * p); nb[j] = 1 - nb[j]; ensureNonempty(nb, r); const f = fit(nb); calib.probes.push({ bit: j, f, d: f - fc }); }
      const pos = calib.probes.filter(x => x.d > 0).map(x => x.d);
      T0 = -(pos.length ? pos.reduce((a, b) => a + b, 0) / pos.length : .01) / Math.log(o.p0);
    }
    const steps = [];
    for (let k = 1; k <= o.iter; k++) {
      const T = temperature(o.sched, k, T0, o.Tmin, o.rate, o.iter);
      const nb = cur.slice(), flips = [];
      for (let q = 0; q < (o.nflip || 1); q++) { const j = Math.floor(r() * p); nb[j] = 1 - nb[j]; flips.push(j); }
      ensureNonempty(nb, r);
      const fn = fit(nb), d = fn - fc;
      const prob = d <= 0 ? 1 : o.acc === 'boltzmann' ? Math.exp(-d / T) : Math.exp(-(k / T) * (d / Math.max(fc, 1e-12)));
      const u = r(), acc = u < prob, before = cur, fBefore = fc;
      if (acc) { cur = nb; fc = fn; }
      const improved = fc < fb; if (improved) { fb = fc; best = cur.slice(); }
      steps.push({ k, T, cur: before, fcur: fBefore, flips, nb, fn, d, prob, u, acc, improved, fb, best: best.slice() });
      if (progress && k % 5 === 0) { progress(k / o.iter); await tick(); }
    }
    return { T0, calib, steps, best, fb, x0f: calib.f0 };
  }

  // ---------------- GA ----------------
  function crossover(a, b, m, r) {
    const n = a.length, c1 = a.slice(), c2 = b.slice(), from = Array(n).fill(0); // from[i]=1: gen c1 berasal dari parent 2
    if (m === 'uniform') { for (let i = 0; i < n; i++) if (r() < .5) { c1[i] = b[i]; c2[i] = a[i]; from[i] = 1; } return { c1, c2, from, cut: null }; }
    let lo = 1 + Math.floor(r() * (n - 1)), hi = n;
    if (m === 'two_point') { const q = 1 + Math.floor(r() * (n - 1)); [lo, hi] = [Math.min(lo, q), Math.max(lo, q)]; }
    for (let i = lo; i < hi; i++) { c1[i] = b[i]; c2[i] = a[i]; from[i] = 1; }
    return { c1, c2, from, cut: m === 'two_point' ? [lo, hi] : [lo] };
  }
  async function runGA(fit, p, o, r, progress) {
    let pop = o.initPop ? o.initPop.map(x => x.slice()) : Array.from({ length: o.pop }, () => randMask(p, r, o.init ?? .5));
    const sorted = P => P.map(m => ({ m, f: fit(m) })).sort((a, b) => a.f - b.f);
    let cur = sorted(pop);
    const gens = [cur], trans = [];
    for (let g = 0; g < o.gen; g++) {
      const fv = cur.map(x => x.f), n = cur.length;
      let probs = null;
      if (o.sel !== 'tournament') {
        const w = o.sel === 'roulette' ? fv.map(x => 1 / (x + 1e-12)) : fv.map((x, i) => n - i);
        const s = w.reduce((a, b) => a + b, 0); probs = w.map(x => x / s);
      }
      const pick = () => {
        if (o.sel === 'tournament') { const cand = shuffle([...Array(n).keys()], r).slice(0, Math.min(o.K, n)); return { cand, win: cand.reduce((a, b) => fv[b] < fv[a] ? b : a) }; }
        const u = r(); let acc = 0; for (let i = 0; i < n; i++) { acc += probs[i]; if (u <= acc) return { u, win: i }; } return { u, win: n - 1 };
      };
      const fAvg = fv.reduce((a, b) => a + b, 0) / n, nw = [], elites = [], meta = [];
      for (let e = 0; e < Math.min(o.elit, n); e++) { nw.push(cur[e].m.slice()); meta.push({ elite: e }); elites.push(e); }
      const pairs = [];
      while (nw.length < o.pop) {
        const s1 = pick(), s2 = pick(), p1 = cur[s1.win].m, p2 = cur[s2.win].m;
        let pc = o.pc, pm = o.pm, better = null;
        if (o.adaptive) { const A = o.adaptive, fr = g / Math.max(o.gen, 1); better = Math.min(fv[s1.win], fv[s2.win]) < fAvg;
          pc = better ? A.pc_max - (A.pc_max - A.pc_min) * fr : A.pc_max; pm = better ? A.pm_min + (A.pm_max - A.pm_min) * fr : A.pm_min; }
        const u = r(), did = u < pc, cx = did ? crossover(p1, p2, o.cx, r) : { c1: p1.slice(), c2: p2.slice(), from: Array(p).fill(0), cut: null };
        const kids = [cx.c1, cx.c2].map((c, ci) => {
          const before = c.slice(), flips = [];
          for (let j = 0; j < p; j++) if (r() < pm) { c[j] = 1 - c[j]; flips.push(j); }
          ensureNonempty(c, r);
          return { before, after: c, flips, from: ci ? cx.from.map(x => 1 - x) : cx.from.slice() };
        });
        const kept = kids.map((k, ci) => { if (nw.length < o.pop) { nw.push(k.after); meta.push({ pair: pairs.length, child: ci }); return true; } return false; });
        pairs.push({ s1, s2, pc, pm, better, u, did, cut: cx.cut, kids, kept });
      }
      const next = nw.map((m, i) => ({ m, f: fit(m), o: meta[i] })).sort((a, b) => a.f - b.f);
      trans.push({ probs, fAvg, elites, pairs });
      gens.push(next); cur = next;
      if (progress) { progress((g + 1) / o.gen); await tick(); }
    }
    return { gens, trans, best: cur[0].m, fb: cur[0].f };
  }

  // ---------------- hybrid ----------------
  function kmeans(pool, c, r) {
    const n = pool.length, d = pool[0].length; let cent = shuffle([...Array(n).keys()], r).slice(0, c).map(i => pool[i].slice());
    const lab = new Int32Array(n);
    for (let it = 0; it < 15; it++) {
      for (let i = 0; i < n; i++) { let bd = Infinity; cent.forEach((ct, q) => { let s = 0; for (let j = 0; j < d; j++) s += (pool[i][j] - ct[j]) ** 2; if (s < bd) { bd = s; lab[i] = q; } }); }
      cent = cent.map((ct, q) => { const mem = [...lab.keys()].filter(i => lab[i] === q); return mem.length ? ct.map((_, j) => mem.reduce((a, i) => a + pool[i][j], 0) / mem.length) : ct; });
    }
    return lab;
  }
  async function runHybrid(fit, p, o, r, progress) {
    const pool = Array.from({ length: o.K0 * o.pop }, () => randMask(p, r)).map(m => ({ m, f: fit(m) }));
    if (progress) { progress(.05, 'pool'); await tick(); }
    const lab = kmeans(pool.map(x => x.m), o.pop, r); pool.forEach((x, i) => x.cl = lab[i]);
    const chosen = [];
    for (let q = 0; q < o.pop; q++) { const mem = [...lab.keys()].filter(i => lab[i] === q); if (mem.length) chosen.push(mem.reduce((a, b) => pool[b].f < pool[a].f ? b : a)); }
    for (const i of [...pool.keys()].sort((a, b) => pool[a].f - pool[b].f)) { if (chosen.length >= o.pop) break; if (!chosen.includes(i)) chosen.push(i); }
    const sa = [];
    for (let i = 0; i < chosen.length; i++) {
      const b = pool[chosen[i]];
      if (i < o.nsa) { const s = await runSA(fit, p, { x0: b.m, iter: o.saIter, sched: 'geometric', t0mode: 'paper', acc: 'saga', rate: o.saRate, Tmin: .001 }, r); sa.push({ before: b, after: { m: s.best, f: s.fb }, accepted: s.steps.filter(x => x.acc).length }); }
      else sa.push({ before: b, after: b, accepted: 0 });
      if (progress) { progress(.05 + .25 * (i + 1) / chosen.length, 'sa'); await tick(); }
    }
    const ga = await runGA(fit, p, { initPop: sa.map(x => x.after.m), pop: o.pop, gen: o.gen, sel: o.sel, cx: o.cx, K: 3, elit: o.elit,
      adaptive: { pc_max: o.pcMax, pc_min: o.pcMin, pm_max: o.pmMax, pm_min: o.pmMin } }, r, progress && (f => progress(.3 + .7 * f, 'ga')));
    return { pool, chosen, sa, ga, best: ga.best, fb: ga.fb };
  }

  return { rng, parseCSV, isNum, prepare, makeFitness, testEval, runSA, runGA, runHybrid, temperature, fitLR, colsOf };
})();
