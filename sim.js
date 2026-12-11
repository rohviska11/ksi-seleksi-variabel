// Simulator interaktif SA, GA, dan hybrid SA-GA: panel hyperparameter, alur langkah demi langkah, animasi kromosom.
(() => {
const $ = (s, el = document) => el.querySelector(s);
const fx = (x, k = 4) => x == null || Number.isNaN(x) ? '-' : Number(x).toLocaleString('id-ID', { minimumFractionDigits: k, maximumFractionDigits: k });
const fv = v => typeof v === 'number' ? (Number.isInteger(v) ? String(v) : String(+v.toFixed(4)).replace('.', ',')) : v;
const lbl = i => 'I' + String(i + 1).padStart(2, '0');
const CH = {};
function chart(id, cfg) { if (CH[id]) CH[id].destroy(); CH[id] = new Chart(document.getElementById(id), cfg); return CH[id]; }

// ================= parameter =================
const CHOICE = {
  sel: [['tournament', 'Tournament'], ['roulette', 'Roulette'], ['rank', 'Rank']],
  cx: [['one_point', 'Satu titik'], ['two_point', 'Dua titik'], ['uniform', 'Uniform']],
  sched: [['geometric', 'Geometric'], ['linear', 'Linear'], ['logarithmic', 'Logarithmic']],
  t0mode: [['calibrated', 'Terkalibrasi'], ['paper', '2p (paper)'], ['manual', 'Manual']],
  acc: [['boltzmann', 'Boltzmann'], ['saga', 'SAGA']],
  err: [['acc', '1 - accuracy'], ['bal', '1 - balanced acc'], ['f1', '1 - F1']],
  cw: [[1, 'Balanced'], [0, 'Tanpa bobot']],
  mf: [['sqrt', 'sqrt'], ['log2', 'log2'], [0.5, '0,5'], ['all', 'Semua']],
  crit: [['gini', 'Gini'], ['entropy', 'Entropy']],
  rfcw: [['balanced', 'Balanced'], ['none', 'None']],
};
const SPEC = {
  rf: [
    { id: 'n_estimators', label: 'n_estimators', min: 10, max: 300, step: 10, help: 'Jumlah pohon keputusan. Nilai yang lebih besar memberi hasil lebih stabil, tetapi waktu komputasi lebih lama.' },
    { id: 'max_depth', label: 'max_depth', min: 0, max: 30, step: 1, help: 'Kedalaman maksimum pohon. Nilai 0 berarti tanpa batas.' },
    { id: 'min_samples_split', label: 'min_samples_split', min: 2, max: 50, step: 1, help: 'Jumlah sampel minimum agar sebuah simpul dapat dipecah.' },
    { id: 'min_samples_leaf', label: 'min_samples_leaf', min: 1, max: 30, step: 1, help: 'Jumlah sampel minimum pada setiap daun.' },
    { id: 'max_features', label: 'max_features', choice: 'mf', help: 'Jumlah variabel yang dipertimbangkan pada setiap pemecahan simpul.' },
    { id: 'criterion', label: 'criterion', choice: 'crit', help: 'Ukuran yang dipakai untuk memilih pemecahan terbaik.' },
    { id: 'class_weight', label: 'class_weight', choice: 'rfcw', help: 'Pilihan balanced memberi bobot lebih besar pada kelas churn.' },
  ],
  data: [
    { id: 'rows', label: 'Jumlah baris dipakai', min: 300, max: 1500, step: 100, help: 'Jumlah baris sampel yang dipakai. Nilai yang lebih besar memberi hasil lebih stabil, tetapi proses lebih lama.' },
    { id: 'alpha', label: 'alpha (bobot error)', min: .5, max: 1, step: .01, help: 'Nilai yang lebih kecil memperbesar penalti jumlah variabel, sehingga variabel yang terpilih lebih sedikit.' },
    { id: 'err', label: 'Ukuran error E(S)', choice: 'err', help: 'Ukuran kesalahan yang diminimumkan oleh fungsi fitness.' },
    { id: 'trees', label: 'Jumlah pohon RF fitness', min: 10, max: 150, step: 10, help: 'Jumlah pohon Random Forest untuk menghitung fitness.' },
    { id: 'k', label: 'Inner fold', min: 2, max: 5, step: 1, help: 'Jumlah fold validasi silang untuk menghitung error.' },
    { id: 'cw', label: 'Class weight', choice: 'cw', help: 'Pilihan balanced memberi bobot lebih besar pada kelas churn.' },
    { id: 'seed', label: 'Seed acak', min: 1, max: 999, step: 1, help: 'Seed yang sama menghasilkan run yang sama.' },
  ],
  ga: [
    { id: 'pop', label: 'Ukuran populasi', min: 4, max: 100, step: 2, help: 'Jumlah kromosom pada setiap generasi.' },
    { id: 'gen', label: 'Jumlah generasi', min: 1, max: 100, step: 1, help: 'Jumlah generasi sebelum pencarian dihentikan.' },
    { id: 'sel', label: 'Seleksi induk', choice: 'sel' },
    { id: 'K', label: 'Ukuran turnamen K', min: 2, max: 10, step: 1, show: s => s.sel === 'tournament', help: 'Nilai yang lebih besar membuat seleksi induk lebih ketat.' },
    { id: 'cx', label: 'Crossover', choice: 'cx' },
    { id: 'pc', label: 'Peluang crossover pc', min: 0, max: 1, step: .05, help: 'Peluang sepasang induk mengalami crossover.' },
    { id: 'pm', label: 'Peluang mutasi pm (per bit)', min: 0, max: .5, step: .01, help: 'Peluang setiap bit pada kromosom anak dibalik.' },
    { id: 'elit', label: 'Elitisme', min: 0, max: 5, step: 1, help: 'Jumlah kromosom terbaik yang disalin utuh ke generasi berikutnya.' },
    { id: 'init', label: 'Peluang bit 1 di populasi awal', min: .1, max: .9, step: .05, help: 'Proporsi variabel yang terpilih pada populasi awal.' },
  ],
  sa: [
    { id: 'iter', label: 'Jumlah iterasi', min: 5, max: 300, step: 5, help: 'Jumlah langkah pencarian yang dijalankan.' },
    { id: 'sched', label: 'Cooling schedule', choice: 'sched' },
    { id: 'rate', label: 'Cooling rate r', min: .5, max: .99, step: .01, show: s => s.sched === 'geometric', help: 'Nilai yang lebih kecil membuat temperatur turun lebih cepat.' },
    { id: 't0mode', label: 'Temperatur awal T0', choice: 't0mode' },
    { id: 'T0', label: 'T0 manual', min: .001, max: 2, step: .001, show: s => s.t0mode === 'manual', help: 'Temperatur awal yang ditentukan sendiri.' },
    { id: 'p0', label: 'Target peluang awal p0', min: .1, max: .9, step: .05, show: s => s.t0mode === 'calibrated', help: 'Peluang menerima solusi yang lebih buruk pada awal pencarian.' },
    { id: 'probes', label: 'Tetangga untuk kalibrasi', min: 3, max: 30, step: 1, show: s => s.t0mode === 'calibrated' },
    { id: 'Tmin', label: 'Temperatur minimum Tmin', min: .0001, max: .05, step: .0001, help: 'Batas bawah temperatur.' },
    { id: 'acc', label: 'Aturan penerimaan', choice: 'acc', help: 'Aturan untuk menerima solusi yang lebih buruk.' },
    { id: 'nflip', label: 'Bit dibalik per langkah', min: 1, max: 5, step: 1, help: 'Jumlah bit yang dibalik untuk membentuk solusi tetangga.' },
    { id: 'init', label: 'Peluang bit 1 di solusi awal', min: .1, max: .9, step: .05 },
  ],
  hy: [
    { id: 'K0', label: 'K0 (pool = K0 × populasi)', min: 1, max: 8, step: 1, help: 'Ukuran pool awal yang dikelompokkan dengan KMeans.' },
    { id: 'pop', label: 'Ukuran populasi', min: 4, max: 60, step: 2 },
    { id: 'nsa', label: 'Individu yang diperbaiki SA', min: 0, max: 60, step: 1, help: 'Nilai 0 berarti tahap SA dilewati.' },
    { id: 'saIter', label: 'Iterasi SA per individu', min: 1, max: 60, step: 1 },
    { id: 'saRate', label: 'Cooling rate SA', min: .5, max: .99, step: .01 },
    { id: 'gen', label: 'Generasi GA', min: 1, max: 100, step: 1 },
    { id: 'sel', label: 'Seleksi induk', choice: 'sel' },
    { id: 'cx', label: 'Crossover', choice: 'cx' },
    { id: 'pcMax', label: 'pc maks', min: 0, max: 1, step: .05 },
    { id: 'pcMin', label: 'pc min', min: 0, max: 1, step: .05 },
    { id: 'pmMin', label: 'pm min (per bit)', min: 0, max: .5, step: .01 },
    { id: 'pmMax', label: 'pm maks (per bit)', min: 0, max: .5, step: .01 },
    { id: 'elit', label: 'Elitisme', min: 0, max: 5, step: 1 },
  ],
};
// Default panel RF = RF berparameter tetap pada analisis sensitivitas eksperimen (config.py RF_FIXED),
// selebihnya nilai bawaan scikit-learn.
const RF_DEFAULT = { n_estimators: 200, max_depth: 0, min_samples_split: 2, min_samples_leaf: 1, max_features: 'sqrt', criterion: 'gini', class_weight: 'balanced' };
const RF_SKLEARN = { n_estimators: 100, max_depth: 0, min_samples_split: 2, min_samples_leaf: 1, max_features: 'sqrt', criterion: 'gini', class_weight: 'none' };
// Parameter RF dari tuning eksperimen (RandomizedSearchCV) tersimpan per run di data/D*.json
function rfFromRun(p) {
  const g = k => p[k] ?? p['rf__' + k];
  return { n_estimators: g('n_estimators'), max_depth: g('max_depth') ?? 0, min_samples_split: g('min_samples_split'), min_samples_leaf: g('min_samples_leaf'),
    max_features: g('max_features'), criterion: g('criterion'), class_weight: g('class_weight') === 'balanced' ? 'balanced' : 'none' };
}
const rfOpt = () => { const r = SIM.rf; return { trees: r.n_estimators, maxDepth: r.max_depth, minSplit: r.min_samples_split, minLeaf: r.min_samples_leaf, maxFeat: r.max_features, crit: r.criterion, cw: r.class_weight === 'balanced' }; };
const rfText = r => `n_estimators=${r.n_estimators}, max_depth=${r.max_depth || 'None'}, min_samples_split=${r.min_samples_split}, min_samples_leaf=${r.min_samples_leaf}, max_features=${fv(r.max_features)}, criterion=${r.criterion}, class_weight=${r.class_weight}`;
function renderRfActive() {
  const r = SIM.rf, el = document.getElementById('rf-active'); if (!el) return;
  el.innerHTML = `<dt>n_estimators</dt><dd>${r.n_estimators}</dd><dt>max_depth</dt><dd>${r.max_depth || 'None'}</dd><dt>min_samples_split</dt><dd>${r.min_samples_split}</dd>
    <dt>min_samples_leaf</dt><dd>${r.min_samples_leaf}</dd><dt>max_features</dt><dd>${fv(r.max_features)}</dd><dt>criterion</dt><dd>${r.criterion}</dd><dt>class_weight</dt><dd>${r.class_weight}</dd>`;
}
function rfPresets() {
  const sel = document.getElementById('rf-preset'); if (!sel) return;
  const opts = [['default', 'Default: RF tetap eksperimen (200 pohon, balanced)'], ['sklearn', 'Bawaan scikit-learn']];
  if (SIM.dsId && DATA[SIM.dsId]) {
    const mc = DATA[SIM.dsId].main_configs;
    [['RF', 'RF tanpa seleksi'], ['RF-SA', 'RF-SA'], ['RF-GA', 'RF-GA'], ['RF-SA-GA', 'RF-SA-GA']].forEach(([fam, t]) => {
      const run = DATA[SIM.dsId].runs.find(x => x.method === mc[fam] && x.fold === 1);
      if (run && run.rf_params) opts.push([`tuned:${fam}`, `Hasil tuning eksperimen ${t}, ${SIM.dsId} fold 1`]);
    });
  }
  sel.innerHTML = '<option value="">Pilih preset…</option>' + opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join('');
  sel.onchange = () => {
    const v = sel.value; if (!v) return;
    if (v === 'default') SIM.rf = { ...RF_DEFAULT };
    else if (v === 'sklearn') SIM.rf = { ...RF_SKLEARN };
    else { const fam = v.split(':')[1], mc = DATA[SIM.dsId].main_configs; SIM.rf = rfFromRun(DATA[SIM.dsId].runs.find(x => x.method === mc[fam] && x.fold === 1).rf_params); }
    sel.value = ''; renderParams('rf'); markDirty('rf');
  };
}
const CODE = { '1P': 'one_point', '2P': 'two_point', 'UNI': 'uniform', 'TOUR': 'tournament', 'ROUL': 'roulette', 'RANK': 'rank' };
function optimal(algo) {
  const mc = SIM.dsId && DATA[SIM.dsId] ? DATA[SIM.dsId].main_configs : { 'RF-GA': 'RF-GA-2P-TOUR', 'RF-SA': 'RF-SA-geometric-calibrated' };
  if (algo === 'rf') return { ...RF_DEFAULT };
  if (algo === 'data') return { rows: 1000, trees: 50, alpha: .99, err: 'acc', k: 3, cw: 1, seed: 42 };
  if (algo === 'ga') { const [, , c, s] = mc['RF-GA'].split('-'); return { pop: 30, gen: 20, sel: CODE[s], K: 3, cx: CODE[c], pc: .8, pm: .2, elit: 1, init: .5 }; }
  if (algo === 'sa') { const [, , sc, t] = mc['RF-SA'].split('-'); return { iter: 50, sched: sc, rate: .93, t0mode: t, T0: .05, p0: .5, probes: 10, Tmin: .001, acc: 'boltzmann', nflip: 1, init: .5 }; }
  return { K0: 4, pop: 30, nsa: 30, saIter: 20, saRate: .93, gen: 50, sel: 'roulette', cx: 'uniform', pcMax: .85, pcMin: .7, pmMin: .01, pmMax: .15, elit: 1 };
}
const optLabel = (algo, id, v) => { const c = SPEC[algo].find(s => s.id === id).choice; return c ? CHOICE[c].find(x => x[0] == v)[1] : fv(v); };

function renderParams(algo) {
  const root = document.getElementById(`${algo}-params`), st = SIM[algo], op = optimal(algo);
  root.innerHTML = SPEC[algo].filter(s => !s.show || s.show(st)).map(s => {
    const changed = st[s.id] != op[s.id];
    const ctl = s.choice
      ? `<div class="seg">${CHOICE[s.choice].map(([v, t]) => `<button data-v="${v}" class="${v == st[s.id] ? 'on' : ''}">${t}</button>`).join('')}</div>`
      : `<div class="rng"><button class="step" data-d="-1" aria-label="kurangi">−</button><input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${st[s.id]}"><button class="step" data-d="1" aria-label="tambah">+</button></div>`;
    return `<div class="prm ${changed ? 'changed' : ''}" data-id="${s.id}">
      <div class="prm-top"><span>${s.label}</span>${s.choice ? '' : `<b class="prm-val">${algo === 'rf' && s.id === 'max_depth' && !st[s.id] ? 'None' : fv(st[s.id])}</b>`}</div>${ctl}
      <div class="prm-foot">${s.help ? `<span>${s.help}</span>` : '<span></span>'}<button class="opt" title="kembalikan ke nilai ${algo === 'rf' ? 'default' : 'optimal'}">${algo === 'rf' ? 'default' : 'optimal'}: ${algo === 'rf' && s.id === 'max_depth' && !op[s.id] ? 'None' : optLabel(algo, s.id, op[s.id])}</button></div></div>`;
  }).join('');
  root.querySelectorAll('.prm').forEach(el => {
    const id = el.dataset.id, s = SPEC[algo].find(x => x.id === id);
    const set = v => { SIM[algo][id] = v;  renderParams(algo); markDirty(algo); };
    el.querySelectorAll('.seg button').forEach(b => b.onclick = () => set(isNaN(+b.dataset.v) ? b.dataset.v : +b.dataset.v));
    const r = el.querySelector('input[type=range]');
    if (r) {
      r.oninput = () => { SIM[algo][id] = +r.value; el.querySelector('.prm-val').textContent = fv(+r.value); el.classList.toggle('changed', +r.value != optimal(algo)[id]); };
      r.onchange = () => set(+r.value);
      el.querySelectorAll('.step').forEach(b => b.onclick = () => set(Math.min(s.max, Math.max(s.min, +(SIM[algo][id] + b.dataset.d * s.step).toFixed(6)))));
    }
    el.querySelector('.opt').onclick = () => set(optimal(algo)[id]);
  });
  if (algo === 'rf') renderRfActive();
  else if (algo !== 'data') updateCost(algo);
}
function markDirty(algo) {
  if (algo === 'data' || algo === 'rf') { ['ga', 'sa', 'hy'].forEach(a => $(`#${a}-run`).classList.add('pulse')); return; }
  $(`#${algo}-run`).classList.add('pulse'); updateCost(algo);
}
function updateCost(algo) {
  const s = SIM[algo];
  const n = algo === 'ga' ? s.pop * (s.gen + 1) : algo === 'sa' ? s.iter + 1 + (s.t0mode === 'calibrated' ? s.probes : 0) : s.K0 * s.pop + Math.min(s.nsa, s.pop) * s.saIter + s.pop * s.gen;
  $(`#${algo}-cost`).textContent = `Paling banyak ${n.toLocaleString('id-ID')} evaluasi fitness (yang sama tidak dihitung ulang).`;
}

// ================= data =================
const SIM = { dsId: 'D1', raw: null, csv: null, enc: null, fitCache: {}, hist: { ga: [], sa: [], hy: [] } };
async function loadDataset(id) {
  SIM.dsId = id.startsWith('D') ? id : null;
  if (SIM.dsId) {
    SIM.raw = await fetch(`data/sample_${id}.json`).then(r => r.json());
    const vt = DATA[id].var_types;
    SIM.dataOpt = { target: SIM.raw.head.length - 1, pos: '1', vars: [...Array(SIM.raw.head.length - 1).keys()], catVars: [...(vt.categorical || []), ...(vt.frequency || [])] };
    $('#csv-box').style.display = 'none';
    $('#data-info').innerHTML = `<b>${DATA[id].name}</b>: sampel ${SIM.raw.rows.length.toLocaleString('id-ID')} dari ${DATA[id].n.toLocaleString('id-ID')} pelanggan, ${DATA[id].p} variabel, churn ${fx(DATA[id].churn_pct, 1)}%.`;
  } else { $('#csv-box').style.display = ''; SIM.raw = SIM.csv; csvTarget(); }
  ['ga', 'sa', 'hy'].forEach(a => renderParams(a));
  pillsData(); rfPresets();
}
function pillsData() {
  $('#data-ds').innerHTML = ['D1', 'D2', 'D3', 'D4'].map(d => `<button data-v="${d}" class="${SIM.dsId === d ? 'on' : ''}">${d}</button>`).join('') +
    `<button data-v="CSV" class="${SIM.dsId ? '' : 'on'}">Unggah CSV</button>`;
}
function csvTarget() {
  if (!SIM.csv) { $('#data-info').innerHTML = 'Pilih file CSV dengan satu kolom target.'; return; }
  const { head, rows } = SIM.csv, t = +$('#csv-target').value;
  const cnt = {}; rows.forEach(r => cnt[r[t]] = (cnt[r[t]] || 0) + 1);
  const lv = Object.keys(cnt).filter(v => v !== '').sort((a, b) => cnt[a] - cnt[b]);
  const pos = lv.find(v => /^(1|yes|true|churn|ya)$/i.test(v)) ?? lv[0];
  $('#csv-pos').innerHTML = lv.slice(0, 50).map(v => `<option ${v === pos ? 'selected' : ''}>${v}</option>`).join('');
  $('#csv-vars').innerHTML = head.map((h, i) => {
    if (i === t) return '';
    const u = new Set(rows.map(r => r[i])).size, idLike = /(^|_|\s)id$|^id|customer.?id|phone/i.test(h) || (u === rows.length && !rows.every(r => Engine.isNum(r[i])));
    return `<label><input type="checkbox" value="${i}" ${idLike || u <= 1 ? '' : 'checked'}> ${h} <span class="muted">(${u} unik${idLike ? ', mirip ID' : ''})</span></label>`;
  }).join('');
  csvOpt();
  $('#data-info').innerHTML = `<b>${SIM.csvName}</b>: ${rows.length.toLocaleString('id-ID')} baris, ${head.length} kolom.`;
}
function csvOpt() {
  SIM.dataOpt = { target: +$('#csv-target').value, pos: $('#csv-pos').value, vars: [...document.querySelectorAll('#csv-vars input:checked')].map(i => +i.value) };
}
// Fitness Random Forest dihitung oleh beberapa Web Worker paralel; logika SA/GA (ringan) tetap di thread utama.
const NW = Math.max(2, Math.min(8, (navigator.hardwareConcurrency || 4) - 1));
const POOL = Array.from({ length: NW }, () => new Worker('worker.js?v=5')), BUSYW = Array(NW).fill(false), QUEUE = [], PENDING = new Map();
let JOB = 0;
POOL.forEach((w, k) => w.onmessage = ({ data: m }) => {
  const j = PENDING.get(m.id); PENDING.delete(m.id); BUSYW[k] = false;
  if (m.err) j.rej(new Error(m.err)); else j.res(m.v); pump();
});
function pump() { for (let k = 0; k < NW && QUEUE.length; k++) if (!BUSYW[k]) { const j = QUEUE.shift(); BUSYW[k] = true; PENDING.set(j.msg.id, j); POOL[k].postMessage(j.msg); } }
const dispatch = msg => new Promise((res, rej) => { QUEUE.push({ msg: { ...msg, id: ++JOB }, res, rej }); pump(); });
const toAll = msg => Promise.all(POOL.map(w => new Promise((res, rej) => { const id = ++JOB; PENDING.set(id, { res, rej }); w.postMessage({ ...msg, id }); })));
function dataKey() { const d = SIM.data, o = SIM.dataOpt; return JSON.stringify([SIM.dsId || SIM.csvName, o.target, o.pos, o.vars, d.rows, d.k, d.seed]); }
async function ensurePrep() {
  if (!SIM.raw) throw new Error('Belum ada data. Unggah CSV atau pilih D1 sampai D4.');
  if (SIM.dataOpt.vars.length < 2) throw new Error('Pilih minimal 2 variabel.');
  const key = dataKey();
  if (SIM.prepKey !== key) {
    const d = SIM.data, [meta] = await toAll({ type: 'prep', key, raw: SIM.raw, prep: { ...SIM.dataOpt, maxRows: d.rows, k: d.k, seed: d.seed } });
    SIM.enc = meta; SIM.prepKey = key; SIM.fitCache = {};
  }
  return SIM.enc;
}
const fitOpt = () => { const d = SIM.data; return { alpha: d.alpha, err: d.err, cw: !!d.cw, trees: d.trees }; };
function getFit() {
  const fo = fitOpt(), k = JSON.stringify(fo);
  if (SIM.fitCache[k]) return SIM.fitCache[k];
  const cache = new Map(), f = mask => { const key = mask.join(''); if (!cache.has(key)) { f.evals++; cache.set(key, dispatch({ type: 'fit', mask, fit: fo })); } return cache.get(key); };
  f.evals = 0; return (SIM.fitCache[k] = f);
}

// ================= tampilan kromosom =================
function bits(m, o = {}) {
  const names = SIM.enc ? SIM.enc.names : [], small = m.length > 30 ? ' sm' : '';
  return `<span class="bits${small}${o.idx ? ' idx' : ''}">${m.map((b, j) => {
    let c = 'bit b' + b;
    if (o.from) c += o.from[j] ? ' o2' : ' o1';
    if (o.flips && o.flips.includes(j)) c += ' flip';
    if (o.diff && o.diff[j] !== b) c += ' flip';
    if (o.cut && o.cut.includes(j)) c += ' cutl';
    const d = o.stagger ? ` style="animation-delay:${j * 25}ms"` : '';
    return `<span class="${c}"${d} data-i="${j + 1}" title="${j + 1}. ${names[j] || ''}: ${b ? 'dipilih' : 'tidak dipilih'}">${b}</span>`;
  }).join('')}</span>`;
}
const chipsOf = m => {
  const on = [], off = []; SIM.enc.names.forEach((n, j) => (m[j] ? on : off).push(`<li><span>${j + 1}</span>${n}</li>`));
  return `<div class="varlists"><div><h4>Dipilih (${on.length})</h4><ul class="vars-ul on">${on.join('')}</ul></div><div><h4>Tidak dipilih (${off.length})</h4><ul class="vars-ul off">${off.join('')}</ul></div></div>`;
};
const LEGEND = `<div class="legend"><span><i class="bit b1"></i>1 = variabel dipilih</span><span><i class="bit b0"></i>0 = tidak dipilih</span><span><i class="bit b1 o2"></i>gen dari induk 2</span><span><i class="bit b0 flip"></i>berubah (mutasi atau langkah SA)</span></div>`;
const binStr = m => `<p class="binstr"><span>Biner</span><code>${m.join('')}</code><span>${m.reduce((a, b) => a + b, 0)} dari ${m.length} variabel</span></p>`;
function kpis(el, res) {
  const s = res.test, n = res.best.reduce((a, b) => a + b, 0);
  el.innerHTML = [['Fitness terbaik', fx(res.fb)], ['Variabel terpilih', `${n} / ${res.best.length}`], ['F1 data uji', fx(s.f1, 3)], ['Accuracy uji', fx(s.acc, 3)],
    ['Precision uji', fx(s.prec, 3)], ['Recall uji', fx(s.rec, 3)], ['AUC uji', fx(s.auc, 3)], ['Evaluasi fitness baru', res.evals.toLocaleString('id-ID')],
    ['Waktu seleksi', fx(res.selTime, 1) + ' s'], ['Waktu RF akhir', fx(s.trainSec, 1) + ' s']]
    .map(([a, b]) => `<div class="kpi"><span>${a}</span><b>${b}</b></div>`).join('') +
    `<p class="kpi-note">Berhenti setelah ${res.stop}. Model akhir: Random Forest dengan ${rfText(res.rf)}. Dilatih pada data latih, diuji sekali pada data uji (TP ${s.tp}, FP ${s.fp}, FN ${s.fn}, TN ${s.tn}).</p>` + vsTable(res);
}

// subset terbaik vs semua variabel, RF dan split yang sama
function vsTable(res) {
  const a = res.test, b = res.base; if (!b) return '';
  const M = [['F1', 'f1'], ['Recall', 'rec'], ['Precision', 'prec'], ['Accuracy', 'acc'], ['AUC', 'auc']];
  const d = k => { const x = a[k] - b[k]; return `<span class="${x > 0.0005 ? 'up' : x < -0.0005 ? 'dn' : ''}">${x > 0 ? '+' : ''}${fx(x, 3)}</span>`; };
  const n = res.best.reduce((s, x) => s + x, 0);
  return `<div class="vs"><table><tr><th>Model akhir</th><th>Variabel</th>${M.map(m => `<th>${m[0]}</th>`).join('')}</tr>
    <tr class="sel"><td>Subset terbaik</td><td>${n}</td>${M.map(m => `<td>${fx(a[m[1]], 3)}</td>`).join('')}</tr>
    <tr><td>Semua variabel</td><td>${res.best.length}</td>${M.map(m => `<td>${fx(b[m[1]], 3)}</td>`).join('')}</tr>
    <tr><td>Selisih</td><td>${n - res.best.length}</td>${M.map(m => `<td>${d(m[1])}</td>`).join('')}</tr></table>
    <p class="vs-cap">Kedua model memakai pengaturan Random Forest dan data uji yang sama, jadi selisihnya murni karena seleksi variabel.</p></div>`;
}

// ================= stepper umum =================
function makeStepper(root, o) {
  // o: {max, stepLabels(g) -> [labels], render(g, stage), slideLabel(g)}
  let g = 1, st = 0, timer = null;
  root.innerHTML = `<div class="flow-ctl">
      <div class="slide"><span>${o.slideName}</span><input type="range" min="1" max="${o.max}" value="1"><b class="sl-val"></b></div>
      <div class="play"><button class="btn play-btn">▶ Putar alur</button>
      <select class="speed" aria-label="kecepatan"><option value="3500">Lambat</option><option value="2200" selected>Sedang</option><option value="1100">Cepat</option></select></div></div>
    <div class="stepper"></div><div class="explain"></div><div class="stage"></div>`;
  const rng = $('input', root), stepper = $('.stepper', root);
  const show = () => {
    rng.value = g; $('.sl-val', root).textContent = o.slideLabel(g);
    stepper.innerHTML = o.stepLabels(g).map((t, i) => `<button class="${i === st ? 'on' : i < st ? 'done' : ''}" data-i="${i}">${t}</button>`).join('<span class="arrow">→</span>');
    const out = o.render(g, st); $('.explain', root).innerHTML = out.explain; $('.stage', root).innerHTML = out.html;
    if (out.after) out.after($('.stage', root));
    if (o.onMove) o.onMove(g, st);
  };
  rng.oninput = () => { g = +rng.value; st = 0; show(); };
  stepper.onclick = e => { const b = e.target.closest('button'); if (b) { st = +b.dataset.i; show(); } };
  const stop = () => { clearInterval(timer); timer = null; $('.play-btn', root).textContent = '▶ Putar alur'; };
  $('.play-btn', root).onclick = () => {
    if (timer) return stop();
    $('.play-btn', root).textContent = '❚❚ Jeda';
    timer = setInterval(() => {
      const n = o.stepLabels(g).length;
      if (st < n - 1) st++; else if (g < o.max) { g++; st = o.loopFrom ?? 1; } else return stop();
      show();
    }, +$('.speed', root).value);
  };
  show();
  return { stop, go: (gg, ss) => { g = gg; st = ss; show(); } };
}

// ================= GA viewer =================
const SEL_NAME = { tournament: 'Seleksi turnamen', roulette: 'Seleksi roulette', rank: 'Seleksi rank' };
const CX_NAME = { one_point: 'Crossover satu titik', two_point: 'Crossover dua titik', uniform: 'Crossover uniform' };
function gaViewer(root, tr, P, onMove) {
  let showAll = false;
  const n = tr.gens[0].length;
  const pairLim = pairs => showAll ? pairs : pairs.slice(0, 4);
  const more = pairs => pairs.length > 4 ? `<button class="btn ghost more">${showAll ? 'Ringkas' : `Tampilkan semua ${pairs.length} pasangan`}</button>` : '';
  const popTable = (pop, origin) => `<div class="poplist">${pop.map((x, i) => `<div class="poprow" style="animation-delay:${i * 30}ms">
      <span class="pid">${lbl(i)}</span>${bits(x.m)}<span class="ns">${x.m.reduce((a, b) => a + b, 0)} var</span>
      <span class="fbar"><i style="width:${Math.max(4, 100 * (1 - (x.f - pop[0].f) / ((pop.at(-1).f - pop[0].f) || 1)))}%"></i></span><b class="fval">${fx(x.f)}</b>
      ${origin ? `<span class="org">${origin(x, i)}</span>` : ''}</div>`).join('')}</div>`;
  const st = makeStepper(root, {
    max: tr.trans.length, slideName: 'Transisi generasi', loopFrom: 1,
    slideLabel: g => `G${g - 1} → G${g}`,
    stepLabels: g => [`G${g - 1}`, SEL_NAME[P.sel], CX_NAME[P.cx], 'Mutasi bit-flip', 'Generasi baru', `G${g}`],
    onMove,
    render: (g, s) => {
      const T = tr.trans[g - 1], old = tr.gens[g - 1], nw = tr.gens[g], p = old[0].m.length;
      const fit = i => old[i].f;
      if (s === 0) return { explain: `Populasi <b>G${g - 1}</b> berisi ${n} kromosom, diurutkan dari fitness terkecil karena fitness diminimumkan. Setiap kotak adalah satu variabel: <b>1</b> berarti variabel dipakai model, <b>0</b> berarti dibuang. Arahkan kursor ke kotak untuk melihat nama variabelnya.${P.elit ? ` ${P.elit} kromosom teratas adalah elit dan langsung disalin ke generasi berikutnya.` : ''}`,
        html: popTable(old, (x, i) => i < P.elit ? '<span class="badge amber">elit</span>' : '') };
      if (s === 1) {
        const rows = pairLim(T.pairs).flatMap((pr, k) => [pr.s1, pr.s2].map((sx, j) => {
          const head = `<div class="sel-h"><b>${P.sel === 'tournament' ? 'Turnamen' : 'Putaran'} ${2 * k + j + 1}</b><span>pasangan ${k + 1}, induk ${j + 1}</span></div>`;
          let mid;
          if (P.sel === 'tournament') mid = `<div class="cands">${sx.cand.map((c, q) => `<span class="cand ${c === sx.win ? 'win' : ''}" style="animation-delay:${q * 120}ms">${lbl(c)} · ${fx(fit(c))}</span>`).join('')}</div>`;
          else mid = `<div class="wheel">${T.probs.map((pp, q) => `<i class="${q === sx.win ? 'win' : ''}" style="width:${pp * 100}%" title="${lbl(q)}: ${fx(pp * 100, 1)}%"></i>`).join('')}<span class="ptr" style="--u:${sx.u * 100}%"></span></div><span class="muted">u = ${fx(sx.u, 3)} → ${lbl(sx.win)} (peluang ${fx(T.probs[sx.win] * 100, 1)}%)</span>`;
          return `<div class="selrow">${head}<div class="sel-m">${mid}</div><div class="sel-r">${bits(old[sx.win].m, { stagger: true })}<span class="muted">induk terpilih ${lbl(sx.win)}</span></div></div>`;
        }));
        const ex = P.sel === 'tournament'
          ? `Untuk setiap induk, <b>K = ${P.K}</b> individu diambil acak sebagai peserta. Peserta dengan <b>fitness terkecil</b> menang dan menjadi induk. Dua turnamen menghasilkan satu pasangan induk.`
          : P.sel === 'roulette' ? `Roda dibagi sesuai peluang yang sebanding dengan <b>1/fitness</b>, jadi kromosom dengan fitness kecil mendapat potongan lebih lebar. Bilangan acak u (penunjuk) menentukan potongan yang terpilih.`
          : `Setiap kromosom diberi bobot menurut peringkat: terbaik ${n}, terburuk 1. Peluang terpilih = bobot / jumlah bobot, lalu bilangan acak u menunjuk potongan roda.`;
        return { explain: ex + (P.elit ? ` Elitisme mengisi ${P.elit} tempat, sisanya ${P.pop - P.elit} diisi anak dari ${T.pairs.length} pasangan.` : ''), html: rows.join('') + more(T.pairs), after: bindMore };
      }
      if (s === 2) {
        const rows = pairLim(T.pairs).map((pr, k) => {
          const pcTxt = pr.better != null ? ` (pc adaptif ${fx(pr.pc, 3)}, induk ${pr.better ? 'lebih baik' : 'tidak lebih baik'} dari rata-rata)` : '';
          const status = pr.did ? `<span class="badge green">u = ${fx(pr.u, 3)} &lt; pc = ${fx(pr.pc, 2)} → disilangkan</span>` : `<span class="badge gray">u = ${fx(pr.u, 3)} ≥ pc = ${fx(pr.pc, 2)} → anak = salinan induk</span>`;
          const cut = pr.cut ? pr.cut : [];
          const cutTxt = !pr.did ? '' : pr.cut ? `titik potong setelah bit ${pr.cut.join(' dan ')}` : `${pr.kids[0].from.filter(Boolean).length} bit ditukar`;
          return `<div class="cxrow"><div class="cx-h"><b>Pasangan ${k + 1}</b>${status}<span class="muted">${cutTxt}${pcTxt}</span></div>
            <div class="cx-grid"><span class="tag o1">Induk 1 · ${lbl(pr.s1.win)}</span>${bits(old[pr.s1.win].m, { from: Array(p).fill(0), cut })}
            <span class="tag o2">Induk 2 · ${lbl(pr.s2.win)}</span>${bits(old[pr.s2.win].m, { from: Array(p).fill(1), cut })}
            <span class="tag">Anak 1</span>${bits(pr.kids[0].before, { from: pr.kids[0].from, stagger: true, cut })}
            <span class="tag">Anak 2</span>${bits(pr.kids[1].before, { from: pr.kids[1].from, stagger: true, cut })}</div></div>`;
        });
        const how = P.cx === 'one_point' ? 'satu titik potong dipilih acak, lalu bagian setelah titik itu ditukar antarinduk' : P.cx === 'two_point' ? 'dua titik potong dipilih acak, lalu bagian di antara keduanya ditukar' : 'setiap bit ditukar dengan peluang 0,5';
        return { explain: `Untuk setiap pasangan diambil bilangan acak u. Jika u &lt; pc, ${how}. Gen biru tua berasal dari induk 1 dan gen biru muda berasal dari induk 2, sehingga terlihat gen mana yang diwarisi anak.`, html: rows.join('') + more(T.pairs), after: bindMore };
      }
      if (s === 3) {
        const rows = pairLim(T.pairs).flatMap((pr, k) => pr.kids.map((kd, ci) => `<div class="mutrow"><div class="cx-h"><b>Pasangan ${k + 1}, anak ${ci + 1}</b>
            <span class="badge ${kd.flips.length ? 'red' : 'gray'}">${kd.flips.length ? `${kd.flips.length} bit berubah: ${kd.flips.map(j => `${j + 1} (${SIM.enc.names[j]})`).join(', ')}` : 'tidak ada bit berubah'}</span>
            ${pr.kept[ci] ? '' : '<span class="badge gray">tidak masuk, populasi sudah penuh</span>'}</div>
            <div class="cx-grid"><span class="tag">Sebelum</span>${bits(kd.before)}<span class="tag">Sesudah</span>${bits(kd.after, { flips: kd.flips })}</div></div>`));
        return { explain: `Setiap bit anak dibalik (0 ↔ 1) dengan peluang <b>pm = ${fx(T.pairs[0].pm, 3)}</b>${T.pairs[0].better != null ? ' (adaptif)' : ''}. Dengan ${p} bit, rata-rata ${fx(T.pairs[0].pm * p, 1)} bit berubah per anak. Bit bergaris tepi oranye adalah bit yang berubah. Jika semua bit menjadi 0, satu bit acak diubah ke 1 agar subset tidak kosong.`, html: rows.join('') + more(T.pairs), after: bindMore };
      }
      if (s === 4) return { explain: `Generasi baru disusun dari ${P.elit} elit dan anak hasil mutasi, lalu fitness setiap kromosom dihitung lewat inner cross-validation dan populasi diurutkan lagi.`,
        html: popTable(nw, x => x.o.elite != null ? `<span class="badge amber">elit dari ${lbl(x.o.elite)}</span>` : `<span class="badge">anak ${x.o.child + 1} pasangan ${x.o.pair + 1}</span>`) };
      const bOld = old[0].f, bNew = nw[0].f, mean = a => a.reduce((s, x) => s + x.f, 0) / a.length, uniq = a => new Set(a.map(x => x.m.join(''))).size;
      return { explain: `Ringkasan G${g}. ${bNew < bOld - 1e-12 ? `Fitness terbaik turun dari ${fx(bOld)} ke <b>${fx(bNew)}</b>.` : `Fitness terbaik tetap ${fx(bNew)}${P.elit ? ' karena elit selalu dipertahankan' : ''}.`} Rata-rata populasi ${fx(mean(old))} → ${fx(mean(nw))}. Kromosom unik: ${uniq(nw)} dari ${nw.length}.`,
        html: `<div class="summary"><div class="kpis">${[['Terbaik', fx(bNew)], ['Rata-rata', fx(mean(nw))], ['Terburuk', fx(nw.at(-1).f)], ['Kromosom unik', uniq(nw)]].map(([a, b]) => `<div class="kpi"><span>${a}</span><b>${b}</b></div>`).join('')}</div>
          <h4>Kromosom terbaik G${g}</h4>${bits(nw[0].m, { stagger: true })}${chipsOf(nw[0].m)}</div>` };
    },
  });
  function bindMore(el) { const b = $('.more', el); if (b) b.onclick = () => { showAll = !showAll; st.go(+$('input', root).value, [...$('.stepper', root).children].filter(x => x.tagName === 'BUTTON').findIndex(x => x.classList.contains('on'))); }; }
  return st;
}

// ================= SA viewer =================
function saViewer(root, tr, P, onMove) {
  const names = SIM.enc.names, p = names.length;
  const st = makeStepper(root, {
    max: tr.steps.length, slideName: 'Iterasi', loopFrom: 0,
    slideLabel: g => `k = ${g}`,
    stepLabels: () => ['Solusi saat ini', 'Buat tetangga', 'Hitung Δ', 'Peluang terima', 'Keputusan'],
    onMove,
    render: (g, s) => {
      const S = tr.steps[g - 1];
      const flipTxt = S.flips.map(j => `bit ${j + 1} <b>${names[j]}</b> ${S.cur[j] ? '1 → 0 (variabel dibuang)' : '0 → 1 (variabel ditambahkan)'}`).join('; ');
      const probTxt = S.d <= 0 ? `Δ ≤ 0, jadi P = 1 (solusi yang lebih baik atau sama selalu diterima).`
        : P.acc === 'boltzmann' ? `P = exp(−Δ / T) = exp(−${fx(S.d, 5)} / ${fx(S.T, 5)}) = <b>${fx(S.prob, 4)}</b>`
        : `P = exp(−(k / T)·(Δ / f)) = exp(−(${S.k} / ${fx(S.T, 5)})·(${fx(S.d, 5)} / ${fx(S.fcur, 5)})) = <b>${fx(S.prob, 4)}</b>`;
      const blocks = [
        `<div class="sablk"><h4>1. Solusi saat ini</h4>${bits(S.cur, { stagger: s === 0 })}<p>f(sekarang) = <b>${fx(S.fcur)}</b>, ${S.cur.reduce((a, b) => a + b, 0)} variabel. Temperatur T<sub>${S.k}</sub> = <b>${fx(S.T, 5)}</b>.</p></div>`,
        `<div class="sablk"><h4>2. Tetangga</h4>${bits(S.nb, { flips: S.flips })}<p>${flipTxt}. f(tetangga) = <b>${fx(S.fn)}</b>.</p></div>`,
        `<div class="sablk"><h4>3. Selisih</h4><p class="big">Δ = ${fx(S.fn)} − ${fx(S.fcur)} = <b class="${S.d <= 0 ? 'txt-green' : 'txt-red'}">${S.d > 0 ? '+' : ''}${fx(S.d, 5)}</b></p><p>${S.d < 0 ? 'Tetangga lebih baik.' : S.d === 0 ? 'Fitness sama.' : 'Tetangga lebih buruk, tetapi masih mungkin diterima.'}</p></div>`,
        `<div class="sablk"><h4>4. Peluang diterima</h4><p>${probTxt}</p><div class="pbar"><i style="width:${S.prob * 100}%"></i><span class="ptr" style="--u:${S.u * 100}%"></span></div><p class="muted">Bilangan acak u = ${fx(S.u, 4)} (penunjuk berwarna amber). Diterima bila u &lt; P.</p></div>`,
        `<div class="sablk"><h4>5. Keputusan</h4><div class="stamp ${S.acc ? 'ok' : 'no'}">${S.acc ? 'DITERIMA' : 'DITOLAK'}</div><p>${S.acc ? 'Tetangga menjadi solusi saat ini.' : 'Solusi saat ini tidak berubah.'} ${S.improved ? `<span class="badge amber">best baru: ${fx(S.fb)}</span>` : `Best tetap ${fx(S.fb)}.`}</p></div>`,
      ];
      const ex = [`Iterasi ${S.k}. SA menyimpan satu solusi dan mencoba memperbaikinya selangkah demi selangkah.`,
        `Tetangga dibuat dengan membalik ${P.nflip} bit acak.`, `Δ positif berarti tetangga lebih buruk karena fitness diminimumkan.`,
        `Peluang menerima solusi yang lebih buruk mengecil ketika Δ besar atau temperatur sudah rendah.`, `Keputusan diambil dengan membandingkan u dengan P.`][s];
      const thermo = `<div class="thermo"><div class="tube"><i style="height:${Math.max(2, 100 * S.T / tr.T0)}%"></i></div><b>T = ${fx(S.T, 4)}</b><span class="muted">T0 = ${fx(tr.T0, 4)}</span></div>`;
      return { explain: ex, html: `<div class="sa-wrap"><div>${blocks.slice(0, s + 1).map((b, i) => i === s ? b.replace('sablk', 'sablk new') : b).join('')}</div>${thermo}</div>` };
    },
  });
  return st;
}

// ================= hybrid viewer =================
function hyViewer(root, tr, P, onMove) {
  let gaSt = null;
  const st = makeStepper(root, {
    max: 1, slideName: 'Tahap', loopFrom: 0, slideLabel: () => '',
    stepLabels: () => ['Pool acak', 'Pilih per klaster', 'Perbaikan SA', 'GA adaptif'],
    onMove: (g, s) => onMove && onMove(s),
    render: (g, s) => {
      if (s === 0) {
        const order = [...tr.pool.keys()].sort((a, b) => tr.pool[a].f - tr.pool[b].f), top = order.slice(0, 15);
        return { explain: `Sebanyak K0 × populasi = <b>${tr.pool.length}</b> kromosom dibangkitkan secara acak, lalu dikelompokkan dengan KMeans menjadi ${P.pop} klaster menurut kemiripan bitnya. Daftar di bawah menampilkan 15 kromosom dengan fitness terkecil.`,
          html: `<div class="poplist">${top.map((i, q) => `<div class="poprow" style="animation-delay:${q * 30}ms"><span class="pid">${q + 1}</span>${bits(tr.pool[i].m)}<b class="fval">${fx(tr.pool[i].f)}</b><span class="org"><span class="badge">klaster ${tr.pool[i].cl + 1}</span></span></div>`).join('')}</div><p class="muted" style="margin-top:8px">${tr.pool.length - top.length} kromosom lainnya tidak ditampilkan.</p>` };
      }
      if (s === 1) return { explain: `Dari setiap klaster diambil satu kromosom dengan fitness terkecil, sehingga populasi awal beragam tetapi tetap berkualitas. Bila ada klaster kosong, sisanya diisi kromosom terbaik yang belum terpilih.`,
        html: `<div class="poplist">${tr.chosen.map((i, q) => `<div class="poprow" style="animation-delay:${q * 30}ms"><span class="pid">${lbl(q)}</span>${bits(tr.pool[i].m)}<b class="fval">${fx(tr.pool[i].f)}</b><span class="org"><span class="badge">klaster ${tr.pool[i].cl + 1}</span></span></div>`).join('')}</div>` };
      if (s === 2) {
        const b0 = Math.min(...tr.sa.map(x => x.before.f)), b1 = Math.min(...tr.sa.map(x => x.after.f)), mx = Math.max(...tr.sa.map(x => x.before.f));
        return { explain: `${Math.min(P.nsa, P.pop)} individu pertama diperbaiki SA masing-masing ${P.saIter} iterasi (geometric r = ${fv(P.saRate)}, T0 = 2p, penerimaan SAGA). Terbaik sebelum SA ${fx(b0)}, sesudah SA <b>${fx(b1)}</b>. Bit bergaris tepi oranye adalah bit yang diubah oleh SA.`,
          html: `<div class="poplist">${tr.sa.map((x, q) => `<div class="poprow sa2" style="animation-delay:${q * 40}ms"><span class="pid">${lbl(q)}</span>${bits(x.after.m, { diff: x.before.m })}
            <span class="dbar"><i class="b" style="width:${100 * x.before.f / mx}%"></i><i class="a" style="width:${100 * x.after.f / mx}%"></i></span><b class="fval">${fx(x.before.f)} → ${fx(x.after.f)}</b></div>`).join('')}</div>` };
      }
      return { explain: `Populasi hasil SA dilanjutkan GA ${P.gen} generasi dengan ${SEL_NAME[P.sel].toLowerCase()}, ${CX_NAME[P.cx].toLowerCase()}, serta pc (${fv(P.pcMax)} → ${fv(P.pcMin)}) dan pm (${fv(P.pmMin)} → ${fv(P.pmMax)}) yang berubah per generasi untuk pasangan yang lebih baik dari rata-rata.`,
        html: `<div class="inner-ga"></div>`, after: el => { gaSt = gaViewer($('.inner-ga', el), tr.ga, { ...P, K: 3 }, g => onMove && onMove(3, g)); } };
    },
  });
  root.querySelector('.flow-ctl .slide').style.display = 'none';
  return st;
}

// ================= menjalankan =================
const VIEW = {};
let BUSY = false;
async function run(algo) {
  if (BUSY) { $(`#${algo}-cost`).textContent = 'Tunggu, simulasi lain sedang berjalan.'; return; }
  const btn = $(`#${algo}-run`), bar = $(`#${algo}-prog`);
  $(`#${algo}-cost`).textContent = 'Menjalankan seleksi variabel, lalu melatih Random Forest akhir…';
  BUSY = true; btn.disabled = true; btn.classList.remove('pulse'); bar.style.display = ''; bar.firstElementChild.style.width = '0%';
  try {
    let P = { ...SIM[algo] };
    if (algo === 'sa') P = { ...P, T0: P.t0mode === 'manual' ? P.T0 : null };
    if (algo === 'hy') P = { ...P, nsa: Math.min(P.nsa, P.pop) };
    const E = await ensurePrep(), fit = getFit(), ev0 = fit.evals, t0 = performance.now(), r = Engine.rng(SIM.data.seed * 31 + algo.length);
    const prog = f => { bar.firstElementChild.style.width = (f * 100).toFixed(0) + '%'; };
    let tr;
    if (algo === 'ga') tr = await Engine.runGA(fit, E.p, P, r, prog);
    if (algo === 'sa') tr = await Engine.runSA(fit, E.p, P, r, prog);
    if (algo === 'hy') tr = await Engine.runHybrid(fit, E.p, { ...P, seed: SIM.data.seed }, r, prog);
    const tSel = (performance.now() - t0) / 1000, rf = { ...SIM.rf };
    const stop = algo === 'ga' ? `${P.gen} generasi (jumlah generasi tetap)` : algo === 'sa' ? `${P.iter} iterasi (jumlah iterasi tetap)` : `${P.saIter} iterasi SA per individu dan ${P.gen} generasi GA`;
    const test = await dispatch({ type: 'test', mask: tr.best, rf: rfOpt() });
    // pembanding: RF yang sama dengan semua variabel, split latih/uji yang sama
    const base = await dispatch({ type: 'test', mask: tr.best.map(() => 1), rf: rfOpt() });
    const res = { best: tr.best, fb: tr.fb, test, base, rf, stop, evals: fit.evals - ev0, selTime: tSel, time: (performance.now() - t0) / 1000 };
    const curve = algo === 'sa' ? [tr.calib.f0, ...tr.steps.map(s => s.fb)] : (algo === 'hy' ? tr.ga : tr).gens.map(g => g[0].f);
    const op = optimal(algo), diff = SPEC[algo].filter(s => P[s.id] != op[s.id] && (!s.show || s.show(P))).map(s => `${s.label.split(' (')[0]} = ${optLabel(algo, s.id, P[s.id])}`);
    const dd = optimal('data'), ddiff = SPEC.data.filter(s => SIM.data[s.id] != dd[s.id]).map(s => `${s.label.split(' (')[0]} = ${optLabel('data', s.id, SIM.data[s.id])}`);
    const rd = optimal('rf'), rdiff = SPEC.rf.filter(s => SIM.rf[s.id] != rd[s.id]).map(s => `${s.label} = ${optLabel('rf', s.id, SIM.rf[s.id])}`);
    SIM.hist[algo].push({ n: SIM.hist[algo].length + 1, ds: SIM.dsId || SIM.csvName, label: [...diff, ...ddiff, ...rdiff].join('; ') || 'nilai default', curve, res });
    show(algo, tr, P, res);
    updateCost(algo);
  } catch (e) { $(`#${algo}-cost`).innerHTML = `<span class="txt-red" role="alert">Simulasi gagal: ${e.message}. Periksa parameter lalu jalankan ulang.</span>`; console.error(e); }
  BUSY = false; btn.disabled = false; bar.style.display = 'none';
}
function show(algo, tr, P, res) {
  $(`#${algo}-empty`).style.display = 'none'; $(`#${algo}-result`).style.display = '';
  kpis($(`#${algo}-kpi`), res);
  $(`#${algo}-best`).innerHTML = LEGEND + bits(res.best, { idx: true }) + binStr(res.best) + chipsOf(res.best);
  if (VIEW[algo]) VIEW[algo].stop();
  const C = id => `ch-${algo}-${id}`;
  if (algo === 'ga' || algo === 'hy') {
    const G = algo === 'hy' ? tr.ga : tr;
    const mk = g => G.gens.map((_, i) => i === g ? 7 : 0);
    const c = chart(C('conv'), { type: 'line', data: { labels: G.gens.map((_, i) => i), datasets: [
      { label: 'Terbaik', data: G.gens.map(x => x[0].f), borderColor: '#3b7cab', backgroundColor: '#b8914f', pointBackgroundColor: '#b8914f', pointRadius: mk(1), pointHoverRadius: 6 },
      { label: 'Rata-rata', data: G.gens.map(x => x.reduce((s, y) => s + y.f, 0) / x.length), borderColor: '#b8914f', pointRadius: 0 },
      { label: 'Terburuk', data: G.gens.map(x => x.at(-1).f), borderColor: '#c3ccd6', pointRadius: 0 }] },
      options: { maintainAspectRatio: false, animation: { duration: 400 }, interaction: { mode: 'index', intersect: false }, scales: { x: { title: { display: true, text: 'Generasi' } }, y: { title: { display: true, text: 'Fitness' } } } } });
    const move = g => { c.data.datasets[0].pointRadius = mk(g); c.update('none'); };
    VIEW[algo] = algo === 'ga' ? gaViewer($('#ga-flow'), tr, P, g => move(g)) : hyViewer($('#hy-flow'), tr, P, (s, g) => g != null && move(g));
  } else {
    const k = tr.steps.map(s => s.k), mk = g => [0, ...k].map(i => i === g ? 7 : 0);
    const c = chart(C('conv'), { type: 'line', data: { labels: [0, ...k], datasets: [
      { label: 'Best', data: [tr.calib.f0, ...tr.steps.map(s => s.fb)], borderColor: '#3b7cab', backgroundColor: '#b8914f', pointBackgroundColor: '#b8914f', pointRadius: mk(1), stepped: true },
      { label: 'Solusi saat ini', data: [tr.calib.f0, ...tr.steps.map(s => s.acc ? s.fn : s.fcur)], borderColor: '#b8914f', pointRadius: 2, borderWidth: 1.5 }] },
      options: { maintainAspectRatio: false, animation: { duration: 400 }, interaction: { mode: 'index', intersect: false }, scales: { x: { title: { display: true, text: 'Iterasi' } }, y: { title: { display: true, text: 'Fitness' } } } } });
    chart(C('temp'), { type: 'line', data: { labels: k, datasets: [
      { label: 'Temperatur', data: tr.steps.map(s => s.T), borderColor: '#8bbfdd', pointRadius: 0, yAxisID: 'y' },
      { label: 'Peluang terima', data: tr.steps.map(s => s.prob), borderColor: '#3b7cab', backgroundColor: '#3b7cab', pointRadius: 2, showLine: false, yAxisID: 'y2' }] },
      options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: 'Iterasi' } }, y: { title: { display: true, text: 'T' } }, y2: { position: 'right', min: 0, max: 1.05, grid: { display: false }, title: { display: true, text: 'P(terima)' } } } } });
    const pos = tr.calib.probes.filter(x => x.d > 0);
    $('#sa-t0').innerHTML = P.t0mode === 'calibrated'
      ? `<b>Kalibrasi T0.</b> Dari solusi awal (f = ${fx(tr.calib.f0)}), ${tr.calib.probes.length} tetangga dicoba. ${pos.length ? `${pos.length} di antaranya lebih buruk dengan rata-rata Δ+ = ${fx(pos.reduce((a, b) => a + b.d, 0) / pos.length, 5)}.` : 'Tidak ada yang lebih buruk, jadi dipakai Δ+ = 0,01 (aturan cadangan yang sama dengan kode eksperimen).'} T0 = −rata-rata(Δ+) / ln(${fv(P.p0)}) = <b>${fx(tr.T0, 5)}</b>.`
      : P.t0mode === 'paper' ? `<b>T0 = 2p</b> = 2 × ${SIM.enc.p} = <b>${tr.T0}</b>. Nilai ini jauh lebih besar dari selisih fitness (sekitar 0,01), sehingga hampir semua langkah memburuk ikut diterima.`
      : `<b>T0 manual</b> = ${fx(tr.T0, 4)}.`;
    VIEW.sa = saViewer($('#sa-flow'), tr, P, g => { c.data.datasets[0].pointRadius = mk(g); c.update('none'); });
  }
  renderHist(algo);
}
function renderHist(algo) {
  const H = SIM.hist[algo], pal = ['#3b7cab', '#b8914f', '#1d3d5e', '#8bbfdd', '#6d7d8e', '#5c93bd', '#8a6d3b', '#b0cde3'];
  const last = H.slice(-8);
  chart(`ch-${algo}-hist`, { type: 'line', data: { labels: [...Array(Math.max(...last.map(h => h.curve.length))).keys()],
    datasets: last.map((h, i) => ({ label: `Run ${h.n}`, data: h.curve, borderColor: pal[i % 8], pointRadius: 0, borderWidth: i === last.length - 1 ? 3 : 1.5 })) },
    options: { maintainAspectRatio: false, animation: { duration: 500 }, scales: { x: { title: { display: true, text: algo === 'sa' ? 'Iterasi' : 'Generasi' } }, y: { title: { display: true, text: 'Best fitness' } } } } });
  $(`#${algo}-histtbl`).innerHTML = `<table><tr><th>Run</th><th>Data</th><th class="l">Perubahan dari nilai optimal</th><th>Fitness</th><th>Variabel</th><th>F1 uji</th><th>Evaluasi</th><th>Waktu (s)</th></tr>${H.slice().reverse().map(h =>
    `<tr><td>${h.n}</td><td>${h.ds}</td><td class="l">${h.label}</td><td>${fx(h.res.fb)}</td><td>${h.res.best.reduce((a, b) => a + b, 0)}</td><td>${fx(h.res.test.f1, 3)}</td><td>${h.res.evals}</td><td>${fx(h.res.time, 1)}</td></tr>`).join('')}</table>`;
}

// ================= init =================
function initSim() {
  SIM.rf = optimal('rf'); renderParams('rf'); rfPresets();
  const rr = document.getElementById('rf-reset'); if (rr) rr.onclick = () => { SIM.rf = optimal('rf'); renderParams('rf'); markDirty('rf'); };
  SIM.data = optimal('data'); SIM.ga = optimal('ga'); SIM.sa = optimal('sa'); SIM.hy = optimal('hy');
  renderParams('data');
  $('#data-ds').onclick = async e => { const b = e.target.closest('button'); if (b) await loadDataset(b.dataset.v); };
  $('#csv-file').onchange = async e => {
    const file = e.target.files[0]; if (!file) return;
    if (file.size > 30e6) { $('#data-info').textContent = 'File lebih dari 30 MB.'; return; }
    try { SIM.csv = Engine.parseCSV(await file.text()); if (SIM.csv.head.length < 3 || !SIM.csv.rows.length) throw new Error('CSV kosong atau kolomnya kurang dari 3');
      SIM.csvName = file.name; SIM.raw = SIM.csv;
      const g = SIM.csv.head.findIndex(h => /churn|target|label|class|^y$/i.test(h));
      $('#csv-target').innerHTML = SIM.csv.head.map((h, i) => `<option value="${i}" ${i === (g >= 0 ? g : SIM.csv.head.length - 1) ? 'selected' : ''}>${h}</option>`).join('');
      csvTarget(); } catch (err) { $('#data-info').textContent = 'Gagal membaca CSV: ' + err.message; }
  };
  $('#csv-target').onchange = csvTarget; $('#csv-pos').onchange = csvOpt; $('#csv-vars').onchange = csvOpt;
  ['ga', 'sa', 'hy'].forEach(a => {
    $(`#${a}-run`).onclick = () => run(a);
    $(`#${a}-reset`).onclick = () => { SIM[a] = optimal(a); renderParams(a); };
    $(`#${a}-clear`).onclick = () => { SIM.hist[a] = []; renderHist(a); };
  });
  document.querySelectorAll('.rtabs').forEach(t => t.onclick = e => {
    const b = e.target.closest('button'); if (!b) return;
    t.querySelectorAll('button').forEach(x => { x.classList.toggle('on', x === b); x.setAttribute('aria-selected', x === b); });
    t.parentElement.querySelectorAll('.rpane').forEach(p => p.classList.toggle('on', p.dataset.p === b.dataset.p));
    Object.values(CH).forEach(c => c.resize());
  });
  loadDataset('D1').then(() => run('ga'));
}
window.READY.then(initSim);
})();
