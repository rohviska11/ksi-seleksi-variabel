// Lab: SA, GA, dan hybrid SA-GA pada CSV milik pengguna, seluruhnya di browser.
// Rumus SA/GA/hybrid mengikuti src/ksi_fs/{sa,ga,hybrid}.py. Classifier diganti regresi logistik
// (shortcut: RF di JS terlalu lambat untuk ratusan evaluasi fitness; pakai Web Worker + RF bila perlu setara).
(() => {
const $ = s => document.querySelector(s);
const RECO = { alpha: .99, k: 3, err: 'acc', cw: true, seed: 42, sched: 'geometric', t0: 'calibrated', acc: 'boltzmann', rate: .93, iter: 50,
  cx: 'two_point', sel: 'tournament', pop: 30, gen: 20, pc: .8, pm: .2, k0: 4, hiter: 20, hgen: 50, hpop: 30 };
const L = { raw: null, enc: null, stop: false, results: [] };
let chartLab = null;

// ---------- utilitas ----------
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }
const shuffle = (a, r) => { for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a; };
const tick = () => new Promise(r => setTimeout(r, 0));
const log = s => { const el = $('#lab-log'); el.textContent += s + '\n'; el.scrollTop = el.scrollHeight; };
const fmt = (x, k = 3) => x == null || Number.isNaN(x) ? '-' : x.toFixed(k).replace('.', ',');
const num = id => +$(id).value;

function parseCSV(text) {
  const first = text.slice(0, text.indexOf('\n') + 1 || undefined);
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
const isNum = v => v !== '' && !Number.isNaN(+v);

// ---------- memuat data ----------
function loadRaw(raw, name) {
  L.raw = raw; L.enc = null;
  const { head, rows } = raw;
  const guess = head.findIndex(h => /churn|target|label|class|^y$/i.test(h));
  $('#lab-target').innerHTML = head.map((h, i) => `<option value="${i}" ${i === (guess >= 0 ? guess : head.length - 1) ? 'selected' : ''}>${h}</option>`).join('');
  onTarget();
  $('#lab-info').innerHTML = `<b>${name}</b>: ${rows.length.toLocaleString('id-ID')} baris, ${head.length} kolom.`;
}
function onTarget() {
  const { head, rows } = L.raw, t = +$('#lab-target').value;
  const cnt = {}; rows.forEach(r => cnt[r[t]] = (cnt[r[t]] || 0) + 1);
  const lv = Object.keys(cnt).filter(v => v !== '').sort((a, b) => cnt[a] - cnt[b]);
  const pos = lv.find(v => /^(1|yes|true|churn|ya)$/i.test(v)) ?? lv[0];
  $('#lab-pos').innerHTML = lv.slice(0, 50).map(v => `<option ${v === pos ? 'selected' : ''}>${v}</option>`).join('');
  $('#lab-vars').innerHTML = head.map((h, i) => {
    if (i === t) return '';
    const u = new Set(rows.map(r => r[i])).size;
    const idLike = /(^|_|\s)id$|^id|customer.?id|phone/i.test(h) || (u === rows.length && !rows.every(r => isNum(r[i])));
    return `<label><input type="checkbox" value="${i}" ${idLike || u <= 1 ? '' : 'checked'}> ${h} <span class="muted">(${u} nilai unik${idLike ? ', mirip ID' : ''})</span></label>`;
  }).join('');
  if (lv.length !== 2) log(`Catatan: target punya ${lv.length} kelas. Kelas positif dibandingkan dengan semua kelas lain.`);
  L.enc = null; enableRun(true);
}
function enableRun(on) { document.querySelectorAll('[data-run]').forEach(b => b.disabled = !on); }

// Pra-pemrosesan: dihitung dari data latih saja, lalu diterapkan ke data uji.
function prepare() {
  const { head, rows: all } = L.raw, t = +$('#lab-target').value, pos = $('#lab-pos').value;
  const vars = [...document.querySelectorAll('#lab-vars input:checked')].map(i => +i.value);
  if (vars.length < 2) throw new Error('Pilih minimal 2 variabel kandidat.');
  const r = rng(num('#lab-seed'));
  let rows = all.filter(x => x[t] !== '');
  const cap = Math.max(200, num('#lab-maxrows'));
  if (rows.length > cap) rows = shuffle(rows.slice(), r).slice(0, cap);
  const y = Int8Array.from(rows, x => x[t] === pos ? 1 : 0);
  // split stratified 70/30
  const tr = [], te = [];
  [0, 1].forEach(c => { const idx = shuffle([...y.keys()].filter(i => y[i] === c), r); const nt = Math.round(idx.length * .3); te.push(...idx.slice(0, nt)); tr.push(...idx.slice(nt)); });
  const blocks = [], cols = []; // cols: fungsi baris -> nilai
  for (const v of vars) {
    const vals = rows.map(x => x[v]), trVals = tr.map(i => vals[i]).filter(s => s !== '');
    const start = cols.length;
    if (trVals.length && trVals.filter(isNum).length >= .95 * trVals.length) {
      const nums = trVals.filter(isNum).map(Number), m = nums.reduce((a, b) => a + b, 0) / nums.length;
      const s = Math.sqrt(nums.reduce((a, b) => a + (b - m) ** 2, 0) / nums.length) || 1;
      cols.push(i => ((isNum(vals[i]) ? +vals[i] : m) - m) / s);
    } else {
      const fr = {}; tr.forEach(i => fr[vals[i]] = (fr[vals[i]] || 0) + 1);
      const lv = Object.keys(fr);
      if (lv.length <= 20) lv.slice(1).forEach(l => cols.push(i => vals[i] === l ? 1 : 0)); // level pertama jadi baseline
      else { const n = tr.length; cols.push(i => (fr[vals[i]] || 0) / n * 10); }
    }
    if (cols.length > start) blocks.push({ name: head[v], cols: [...Array(cols.length - start).keys()].map(j => start + j) });
  }
  const D = cols.length, X = new Float64Array(rows.length * D);
  for (let i = 0; i < rows.length; i++) for (let j = 0; j < D; j++) X[i * D + j] = cols[j](i);
  // inner fold stratified tetap (sama untuk semua metode)
  const k = Math.max(2, num('#lab-k')), fold = new Int8Array(rows.length).fill(-1);
  [0, 1].forEach(c => shuffle(tr.filter(i => y[i] === c), r).forEach((i, n) => fold[i] = n % k));
  L.enc = { X, y, D, blocks, tr, te, fold, k, p: blocks.length };
  const pr = tr.filter(i => y[i]).length / tr.length;
  $('#lab-info').innerHTML += `<br>Dipakai ${rows.length.toLocaleString('id-ID')} baris (latih ${tr.length}, uji ${te.length}), ${blocks.length} variabel menjadi ${D} kolom setelah encoding. Proporsi kelas positif ${fmt(pr * 100, 1)}%.`;
}

// ---------- regresi logistik (gradient descent, L2 kecil) ----------
function fitLR(idx, cols) {
  const { X, y, D } = L.enc, m = cols.length, n = idx.length, w = new Float64Array(m + 1), g = new Float64Array(m + 1);
  let n1 = 0; for (const i of idx) n1 += y[i];
  const bal = $('#lab-cw').checked && n1 > 0 && n1 < n, w1 = bal ? n / (2 * n1) : 1, w0 = bal ? n / (2 * (n - n1)) : 1;
  for (let it = 0; it < 80; it++) {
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
function predict(w, idx, cols) {
  const { X, D } = L.enc, m = cols.length;
  return idx.map(i => { let z = w[m]; for (let j = 0; j < m; j++) z += w[j] * X[i * D + cols[j]]; return 1 / (1 + Math.exp(-z)); });
}
function scores(yt, pr) {
  let tp = 0, fp = 0, tn = 0, fn = 0;
  yt.forEach((t, i) => { const p = pr[i] >= .5; if (t && p) tp++; else if (t) fn++; else if (p) fp++; else tn++; });
  const prec = tp + fp ? tp / (tp + fp) : 0, rec = tp + fn ? tp / (tp + fn) : 0, spec = tn + fp ? tn / (tn + fp) : 0;
  // AUC lewat statistik Mann-Whitney
  const o = pr.map((p, i) => [p, yt[i]]).sort((a, b) => a[0] - b[0]); let rs = 0, np = 0;
  for (let i = 0; i < o.length;) { let j = i; while (j < o.length && o[j][0] === o[i][0]) j++; const rk = (i + j + 1) / 2; for (let q = i; q < j; q++) if (o[q][1]) { rs += rk; np++; } i = j; }
  const nn = o.length - np;
  return { acc: (tp + tn) / yt.length, prec, rec, f1: prec + rec ? 2 * prec * rec / (prec + rec) : 0, bal: (rec + spec) / 2,
    auc: np && nn ? (rs - np * (np + 1) / 2) / (np * nn) : NaN, tp, fp, tn, fn };
}
const colsOf = mask => mask.flatMap((b, i) => b ? L.enc.blocks[i].cols : []);

// ---------- fitness = alpha*E + (1-alpha)*|S|/p, dengan cache ----------
function makeFitness() {
  const cache = new Map(), alpha = num('#lab-alpha'), err = $('#lab-err').value, { tr, fold, k, y, p } = L.enc;
  const fn = mask => {
    const key = mask.join(''); if (cache.has(key)) return cache.get(key);
    const S = mask.reduce((a, b) => a + b, 0); let val = 1;
    if (S) {
      const cols = colsOf(mask); let E = 0;
      for (let f = 0; f < k; f++) {
        const fit = tr.filter(i => fold[i] !== f), ev = tr.filter(i => fold[i] === f);
        const s = scores(ev.map(i => y[i]), predict(fitLR(fit, cols), ev, cols));
        E += 1 - (err === 'acc' ? s.acc : err === 'bal' ? s.bal : s.f1);
      }
      val = alpha * E / k + (1 - alpha) * S / p;
    }
    cache.set(key, val); fn.evals++; return val;
  };
  fn.evals = 0; return fn;
}
const ensureNonempty = (m, r) => { if (!m.some(Boolean)) m[Math.floor(r() * m.length)] = 1; return m; };
const randMask = (p, r) => ensureNonempty(Array.from({ length: p }, () => r() < .5 ? 1 : 0), r);

// ---------- SA (sa.py) ----------
function temperature(s, k, T0, Tmin, rate, K) {
  const t = s === 'geometric' ? T0 * rate ** k : s === 'linear' ? T0 - k * (T0 - Tmin) / K : T0 / Math.log(k + Math.E);
  return Math.max(t, Tmin);
}
async function runSA(fit, r, o, onStep) {
  const p = L.enc.p; let cur = o.x0 ? o.x0.slice() : randMask(p, r), fc = fit(cur), best = cur.slice(), fb = fc;
  let T0 = 2 * p;
  if (o.t0 === 'calibrated') {
    const ds = []; for (let i = 0; i < 10; i++) { const nb = cur.slice(), j = Math.floor(r() * p); nb[j] = 1 - nb[j]; ensureNonempty(nb, r); const d = fit(nb) - fc; if (d > 0) ds.push(d); }
    T0 = -(ds.length ? ds.reduce((a, b) => a + b, 0) / ds.length : .01) / Math.log(.5);
  }
  const hist = [fb];
  for (let k = 1; k <= o.iter && !L.stop; k++) {
    const T = temperature(o.sched, k, T0, .001, o.rate, o.iter);
    const nb = cur.slice(), j = Math.floor(r() * p); nb[j] = 1 - nb[j]; ensureNonempty(nb, r);
    const fnb = fit(nb), d = fnb - fc;
    const pa = d <= 0 ? 1 : o.acc === 'boltzmann' ? Math.exp(-d / T) : Math.exp(-(k / T) * (d / Math.max(fc, 1e-12)));
    if (r() < pa) { cur = nb; fc = fnb; }
    if (fc < fb) { fb = fc; best = cur.slice(); }
    hist.push(fb); if (onStep) { onStep(k, fb, T); await tick(); }
  }
  return { best, fb, T0, hist };
}

// ---------- GA (ga.py) ----------
function crossover(a, b, m, r) {
  const n = a.length, c1 = a.slice(), c2 = b.slice();
  if (m === 'uniform') { for (let i = 0; i < n; i++) if (r() < .5) { c1[i] = b[i]; c2[i] = a[i]; } return [c1, c2]; }
  let lo = 1 + Math.floor(r() * (n - 1)), hi = n;
  if (m === 'two_point') { const q = 1 + Math.floor(r() * (n - 1)); [lo, hi] = [Math.min(lo, q), Math.max(lo, q)]; }
  for (let i = lo; i < hi; i++) { c1[i] = b[i]; c2[i] = a[i]; }
  return [c1, c2];
}
async function runGA(fit, r, o, onGen) {
  const p = L.enc.p;
  let pop = o.init ? o.init.map(x => x.slice()) : Array.from({ length: o.pop }, () => randMask(p, r));
  let fv = pop.map(fit);
  const sortPop = () => { const ix = [...pop.keys()].sort((a, b) => fv[a] - fv[b]); pop = ix.map(i => pop[i]); fv = ix.map(i => fv[i]); };
  sortPop(); const hist = [fv[0]]; if (onGen) { onGen(0, fv[0]); await tick(); }
  for (let g = 0; g < o.gen && !L.stop; g++) {
    let probs = null;
    if (o.sel !== 'tournament') {
      const w = o.sel === 'roulette' ? fv.map(x => 1 / (x + 1e-12)) : fv.map((x, i) => fv.length - i); // fv sudah terurut
      const s = w.reduce((a, b) => a + b, 0); probs = w.map(x => x / s);
    }
    const pick = () => {
      if (o.sel === 'tournament') { const c = shuffle([...pop.keys()], r).slice(0, 3); return c.reduce((a, b) => fv[b] < fv[a] ? b : a); }
      let u = r(); for (let i = 0; i < probs.length; i++) { u -= probs[i]; if (u <= 0) return i; } return probs.length - 1;
    };
    const fAvg = fv.reduce((a, b) => a + b, 0) / fv.length, nw = [pop[0].slice()];
    while (nw.length < o.pop) {
      const i1 = pick(), i2 = pick(); let pc = o.pc, pm = o.pm;
      if (o.adaptive) { const A = o.adaptive, better = Math.min(fv[i1], fv[i2]) < fAvg, fr = g / Math.max(o.gen, 1);
        pc = better ? A.pc_max - (A.pc_max - A.pc_min) * fr : A.pc_max; pm = better ? A.pm_min + (A.pm_max - A.pm_min) * fr : A.pm_min; }
      const kids = r() < pc ? crossover(pop[i1], pop[i2], o.cx, r) : [pop[i1].slice(), pop[i2].slice()];
      for (const c of kids) { for (let j = 0; j < p; j++) if (r() < pm) c[j] = 1 - c[j]; ensureNonempty(c, r); if (nw.length < o.pop) nw.push(c); }
    }
    pop = nw; fv = []; for (const x of pop) { fv.push(fit(x)); await tick(); }
    sortPop(); hist.push(fv[0]); if (onGen) { onGen(g + 1, fv[0]); await tick(); }
  }
  return { best: pop[0], fb: fv[0], hist };
}

// ---------- hybrid (hybrid.py) ----------
function kmeansPick(pool, pf, c, r) {
  const n = pool.length, d = pool[0].length;
  let cent = shuffle([...pool.keys()], r).slice(0, c).map(i => pool[i].slice());
  const lab = new Int32Array(n);
  for (let it = 0; it < 15; it++) {
    for (let i = 0; i < n; i++) { let bd = 1e9; cent.forEach((ct, q) => { let s = 0; for (let j = 0; j < d; j++) s += (pool[i][j] - ct[j]) ** 2; if (s < bd) { bd = s; lab[i] = q; } }); }
    cent = cent.map((ct, q) => { const mem = [...lab.keys()].filter(i => lab[i] === q); return mem.length ? ct.map((_, j) => mem.reduce((a, i) => a + pool[i][j], 0) / mem.length) : ct; });
  }
  const chosen = [];
  for (let q = 0; q < c; q++) { const mem = [...lab.keys()].filter(i => lab[i] === q); if (mem.length) chosen.push(mem.reduce((a, b) => pf[b] < pf[a] ? b : a)); }
  for (const i of [...pf.keys()].sort((a, b) => pf[a] - pf[b])) { if (chosen.length >= c) break; if (!chosen.includes(i)) chosen.push(i); }
  return chosen;
}
async function runHY(fit, r, o, onStep) {
  const p = L.enc.p, pool = Array.from({ length: o.k0 * o.pop }, () => randMask(p, r)), pf = [];
  for (const x of pool) { pf.push(fit(x)); await tick(); }
  const pop = kmeansPick(pool, pf, o.pop, r).map(i => pool[i].slice());
  log(`  pool ${pool.length} kromosom, terbaik ${fmt(Math.min(...pf), 4)}; ${pop.length} individu dipilih lewat KMeans`);
  for (let i = 0; i < pop.length && !L.stop; i++) {
    const s = await runSA(fit, r, { x0: pop[i], iter: o.hiter, sched: 'geometric', t0: 'paper', acc: 'saga', rate: .93 });
    pop[i] = s.best;
    if (onStep) { onStep(`SA ${i + 1}`, Math.min(...pop.map(fit))); await tick(); }
  }
  log(`  sesudah SA: terbaik ${fmt(Math.min(...pop.map(fit)), 4)}`);
  return runGA(fit, r, { init: pop, pop: o.pop, gen: o.hgen, sel: 'roulette', cx: 'uniform', adaptive: { pc_max: .85, pc_min: .70, pm_max: .15, pm_min: .01 } }, onStep && ((g, b) => onStep(`G${g}`, b)));
}

// ---------- menjalankan ----------
function evalTest(mask, name, t0, extra = '') {
  const { tr, te, y } = L.enc, cols = colsOf(mask), w = fitLR(tr, cols), s = scores(te.map(i => y[i]), predict(w, te, cols));
  const vars = L.enc.blocks.filter((_, i) => mask[i]).map(b => b.name);
  L.results = L.results.filter(x => x.name !== name).concat({ name, s, n: vars.length, vars, t: (performance.now() - t0) / 1000, extra });
  const best = Math.max(...L.results.map(x => x.s.f1));
  $('#lab-res').innerHTML = `<table><tr><th>Metode</th><th>F1</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>AUC</th><th>Variabel</th><th>Waktu (s)</th><th class="l">Catatan</th></tr>` +
    L.results.map(x => `<tr class="${x.s.f1 === best ? 'best' : ''}"><td>${x.name}</td><td>${fmt(x.s.f1)}</td><td>${fmt(x.s.acc)}</td><td>${fmt(x.s.prec)}</td><td>${fmt(x.s.rec)}</td><td>${fmt(x.s.auc)}</td><td>${x.n} / ${L.enc.p}</td><td>${fmt(x.t, 1)}</td><td class="l">${x.extra}</td></tr>`).join('') +
    `</table>` + L.results.map(x => `<p style="margin:8px 0 2px"><b>${x.name}</b>:</p><div class="chips">${L.enc.blocks.map(b => `<span class="chip ${x.vars.includes(b.name) ? 'c3' : ''}">${b.name}</span>`).join('')}</div>`).join('');
  log(`${name}: F1 uji ${fmt(s.f1)}, ${vars.length} variabel`);
}
function startChart(label, xlab) {
  if (chartLab) chartLab.destroy();
  chartLab = new Chart($('#ch-lab'), { type: 'line', data: { labels: [], datasets: [{ label, data: [], borderColor: '#0f4c5c', pointRadius: 0 }] },
    options: { maintainAspectRatio: false, animation: false, scales: { x: { title: { display: true, text: xlab } }, y: { title: { display: true, text: 'Best fitness' } } } } });
  return (x, v) => { chartLab.data.labels.push(x); chartLab.data.datasets[0].data.push(v); chartLab.update(); };
}
async function run(kind) {
  L.stop = false;
  if (!L.enc) prepare();
  const r = rng(num('#lab-seed') + kind.length), t0 = performance.now(), p = L.enc.p;
  if (kind === 'ALL') return evalTest(Array(p).fill(1), 'Semua variabel', t0);
  if (kind === 'EMB') {
    const w = fitLR(L.enc.tr, colsOf(Array(p).fill(1)));
    const imp = L.enc.blocks.map(b => b.cols.reduce((a, c) => a + Math.abs(w[c]), 0) / b.cols.length);
    const med = imp.slice().sort((a, b) => a - b)[Math.floor(p / 2)];
    return evalTest(imp.map(v => v >= med ? 1 : 0), 'Embedded |koef|', t0, 'variabel dengan rata-rata |koefisien| di atas median');
  }
  const fit = makeFitness();
  if (kind === 'SA') {
    log(`SA ${$('#lab-sched').value}, T0 ${$('#lab-t0').value}, ${num('#lab-iter')} iterasi`);
    const step = startChart('SA', 'Iterasi');
    const s = await runSA(fit, r, { iter: num('#lab-iter'), sched: $('#lab-sched').value, t0: $('#lab-t0').value, acc: $('#lab-acc').value, rate: num('#lab-rate') }, (k, b) => step(k, b));
    return evalTest(s.best, 'SA', t0, `fitness ${fmt(s.fb, 4)}, T0 ${fmt(s.T0, 4)}, ${fit.evals} evaluasi`);
  }
  if (kind === 'GA') {
    log(`GA ${$('#lab-cx').value} + ${$('#lab-sel').value}, populasi ${num('#lab-pop')}, ${num('#lab-gen')} generasi`);
    const step = startChart('GA', 'Generasi');
    const g = await runGA(fit, r, { pop: num('#lab-pop'), gen: num('#lab-gen'), pc: num('#lab-pc'), pm: num('#lab-pm'), cx: $('#lab-cx').value, sel: $('#lab-sel').value }, (k, b) => step(k, b));
    return evalTest(g.best, 'GA', t0, `fitness ${fmt(g.fb, 4)}, ${fit.evals} evaluasi`);
  }
  if (kind === 'HY') {
    log(`Hybrid SA-GA: pool ${num('#lab-k0')} x ${num('#lab-hpop')}, SA ${num('#lab-hiter')} iterasi, GA ${num('#lab-hgen')} generasi`);
    const step = startChart('Hybrid', 'Tahap');
    const h = await runHY(fit, r, { k0: num('#lab-k0'), pop: num('#lab-hpop'), hiter: num('#lab-hiter'), hgen: num('#lab-hgen') }, (k, b) => step(k, b));
    return evalTest(h.best, 'Hybrid SA-GA', t0, `fitness ${fmt(h.fb, 4)}, ${fit.evals} evaluasi`);
  }
}
document.querySelectorAll('[data-run]').forEach(b => b.onclick = async () => {
  enableRun(false); $('#lab-stop').disabled = false;
  try {
    const list = b.dataset.run === 'ALLM' ? ['ALL', 'EMB', 'SA', 'GA', 'HY'] : [b.dataset.run];
    for (const k of list) { if (L.stop) break; await run(k); }
  } catch (e) { log('Galat: ' + e.message); }
  enableRun(true); $('#lab-stop').disabled = true;
});
$('#lab-stop').onclick = () => { L.stop = true; log('Dihentikan. Solusi terbaik sejauh ini tetap dievaluasi.'); };

// perubahan pengaturan data atau fitness -> encoding dihitung ulang
['#lab-target', '#lab-pos', '#lab-maxrows', '#lab-k', '#lab-seed'].forEach(s => $(s).addEventListener('change', () => { L.enc = null; L.results = []; }));
$('#lab-vars').addEventListener('change', () => { L.enc = null; L.results = []; });
$('#lab-target').addEventListener('change', onTarget);

function fillReco() {
  const set = (id, v) => { const el = $('#lab-' + id); if (el.type === 'checkbox') el.checked = v; else el.value = v; };
  Object.entries(RECO).forEach(([k, v]) => set(k, v));
}
$('#lab-reco').onclick = () => { fillReco(); log('Nilai rekomendasi dipakai: setting eksperimen utama (alpha 0,99, SA T0 terkalibrasi geometric 0,93, GA two-point + tournament).'); };
fillReco();

$('#lab-file').onchange = async e => {
  const file = e.target.files[0]; if (!file) return;
  if (file.size > 30e6) { log('File lebih dari 30 MB. Kurangi ukurannya dulu.'); return; }
  try { const raw = parseCSV(await file.text()); if (raw.head.length < 3 || !raw.rows.length) throw new Error('CSV kosong atau kolomnya kurang dari 3'); loadRaw(raw, file.name); log(`Memuat ${file.name}`); }
  catch (err) { log('Gagal membaca CSV: ' + err.message); }
};
$('#lab-demo').onclick = () => {
  // data sintetis: 4 variabel informatif, 6 pengganggu, 1 kategorik informatif, 1 kolom ID
  const r = rng(7), head = ['id', 'tenure', 'tagihan', 'keluhan', 'paket', 'kontrak', ...Array.from({ length: 6 }, (_, i) => 'acak' + (i + 1)), 'churn'], rows = [];
  for (let i = 0; i < 1500; i++) {
    const g = () => { let s = 0; for (let k = 0; k < 6; k++) s += r(); return s - 3; };
    const ten = g(), tag = g(), kel = Math.floor(r() * 5), pak = ['A', 'B', 'C'][Math.floor(r() * 3)], kon = r() < .5 ? 'bulanan' : 'tahunan';
    const z = -1.2 - 1.1 * ten + .9 * tag + .6 * (kel - 2) + (kon === 'bulanan' ? 1 : -1) + .3 * g();
    rows.push([`C${1000 + i}`, ten.toFixed(3), tag.toFixed(3), kel, pak, kon, ...Array.from({ length: 6 }, () => g().toFixed(3)), r() < 1 / (1 + Math.exp(-z)) ? 'Yes' : 'No'].map(String));
  }
  loadRaw({ head, rows }, 'contoh sintetis (1.500 baris)');
  log('Contoh sintetis: tenure, tagihan, keluhan, dan kontrak menentukan churn; paket dan acak1-6 tidak berpengaruh.');
};
})();
