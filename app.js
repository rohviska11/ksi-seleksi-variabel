// Website hasil eksperimen: membaca data/*.json (hasil tools/export_website_data.py)
const DS = ['D1', 'D2', 'D3', 'D4'];
const FAM = ['RF', 'RF-EFI', 'RF-SA', 'RF-GA', 'RF-SA-GA'];
const FAM_LABEL = { 'RF': 'RF', 'RF-EFI': 'EFI', 'RF-SA': 'SA', 'RF-GA': 'GA', 'RF-SA-GA': 'SA-GA' };
const COLOR = { 'RF': '#9aa9b8', 'RF-EFI': '#8bbfdd', 'RF-SA': '#3b7cab', 'RF-GA': '#1d3d5e', 'RF-SA-GA': '#b8914f' };
const METRICS = ['F1', 'Accuracy', 'Precision', 'Recall', 'ROC_AUC', 'PR_AUC'];
const DATA = {}; let OVERALL = null, EDA = null;
const CH = {};

const $ = s => document.querySelector(s);
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const sd = a => a.length < 2 ? 0 : Math.sqrt(a.reduce((s, x) => s + (x - mean(a)) ** 2, 0) / (a.length - 1));
const f = (x, k = 3) => x == null || Number.isNaN(x) ? '-' : Number(x).toLocaleString('id-ID', { minimumFractionDigits: k, maximumFractionDigits: k });
function chart(id, cfg) { if (CH[id]) CH[id].destroy(); CH[id] = new Chart(document.getElementById(id), cfg); return CH[id]; }
function pills(el, items, cur, onClick) {
  el.innerHTML = items.map(([v, t, dis]) => `<button data-v="${v}" class="${v === cur ? 'on' : ''}" ${dis ? 'disabled title="tidak tersedia"' : ''}>${t}</button>`).join('');
  el.onclick = e => { const b = e.target.closest('button'); if (b && !b.disabled) onClick(b.dataset.v); };
}
function tableHTML(cols, rows, bestIdx = -1) {
  return `<table><tr>${cols.map(c => `<th>${c}</th>`).join('')}</tr>${rows.map((r, i) => `<tr class="${i === bestIdx ? 'best' : ''}">${r.map(c => `<td>${c}</td>`).join('')}</tr>`).join('')}</table>`;
}
const runsOf = (d, m) => DATA[d].runs.filter(r => r.method === m).sort((a, b) => a.fold - b.fold);
const mainOf = (d, fam) => DATA[d].main_configs[fam];
const avg = (runs, k) => mean(runs.map(r => r[k]).filter(v => v != null));

// ---------------- navigasi (hash) ----------------
const CRUMB = { beranda: ['Beranda'], dataset: ['Dataset'], 'sim-ga': ['Simulator', 'Genetic Algorithm'], 'sim-sa': ['Simulator', 'Simulated Annealing'], 'sim-hy': ['Simulator', 'Hybrid SA-GA'],
  ringkasan: ['Hasil Eksperimen', 'Ringkasan'], eksplorasi: ['Hasil Eksperimen', 'Eksplorasi per konfigurasi'], sensitivitas: ['Hasil Eksperimen', 'Sensitivitas parameter'], metode: ['Metodologi & Referensi'] };
function route() {
  const target = document.getElementById(location.hash.slice(1) || 'beranda');
  const sec = target && target.closest('main > section');
  if (!sec) return;
  const id = sec.id;
  document.querySelectorAll('main > section').forEach(s => s.classList.toggle('on', s === sec));
  document.querySelectorAll('.menu a[data-tab]').forEach(a => a.classList.toggle('on', a.dataset.tab === id));
  document.querySelectorAll('.dd').forEach(d => { d.classList.toggle('on', !!d.querySelector(`[data-tab="${id}"]`)); d.classList.remove('open'); });
  for (const b of ['data-bar', 'rf-panel']) document.getElementById(b).style.display = id.startsWith('sim') ? '' : 'none';
  document.getElementById('crumb').innerHTML = ['<a href="#beranda">Beranda</a>', ...CRUMB[id].filter(x => x !== 'Beranda')].join('<span>/</span>');
  document.body.classList.toggle('home', id === 'beranda');
  if (target !== sec) setTimeout(() => target.scrollIntoView({ behavior: 'smooth' }), 50); else window.scrollTo({ top: 0 });
}
window.addEventListener('hashchange', route);
document.querySelectorAll('.dd > button').forEach(b => b.onclick = e => { e.stopPropagation(); const d = b.parentElement, o = d.classList.contains('open'); document.querySelectorAll('.dd').forEach(x => x.classList.remove('open')); d.classList.toggle('open', !o); });
document.addEventListener('click', () => document.querySelectorAll('.dd').forEach(x => x.classList.remove('open')));
route();

// animasi muncul saat di-scroll dan penghitung angka di beranda
const IO = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add('in'); IO.unobserve(e.target); } }), { threshold: .12 });
document.querySelectorAll('.reveal').forEach(el => IO.observe(el));
document.querySelectorAll('[data-count]').forEach(el => { const n = +el.dataset.count; let k = 0; const t = setInterval(() => { el.textContent = ++k; if (k >= n) clearInterval(t); }, 220); });

// latar beranda: deretan kromosom 0/1 yang terus berubah (seleksi + mutasi), digambar di canvas
(() => {
  const cv = document.getElementById('hero-bits'); if (!cv) return;
  const ctx = cv.getContext('2d'), S = 18, G = 4; let cols = 0, rows = 0, grid = [], hl = [];
  const size = () => { cv.width = cv.clientWidth; cv.height = cv.clientHeight; cols = Math.ceil(cv.width / (S + G)); rows = Math.ceil(cv.height / (S + G)); grid = Array.from({ length: rows * cols }, () => ({ b: Math.random() < .5, a: Math.random() })); };
  size(); window.addEventListener('resize', size);
  const draw = () => {
    if (!document.body.classList.contains('home')) return requestAnimationFrame(draw);
    ctx.clearRect(0, 0, cv.width, cv.height);
    for (let k = 0; k < 6; k++) { const c = grid[Math.floor(Math.random() * grid.length)]; c.b = !c.b; c.a = 1; }
    if (Math.random() < .03) hl = [Math.floor(Math.random() * rows), 60];
    grid.forEach((c, i) => {
      const r = Math.floor(i / cols), x = (i % cols) * (S + G), y = r * (S + G);
      c.a = Math.max(.12, c.a * .985);
      const lit = hl[1] > 0 && r === hl[0];
      ctx.fillStyle = c.b ? `rgba(${lit ? '201,162,39' : '255,255,255'},${(lit ? .55 : .16) * c.a + .04})` : `rgba(255,255,255,${.03 + .04 * c.a})`;
      ctx.fillRect(x, y, S, S);
    });
    if (hl[1] > 0) hl[1]--;
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
})();

// beranda: ilustrasi optimum lokal vs global (lanskap fitness buatan, bukan data)
(() => {
  const svg = document.getElementById('opt-viz'); if (!svg) return;
  const g = (x, m, s) => Math.exp(-((x - m) ** 2) / (2 * s * s));
  const F = x => 0.55 - 0.28 * g(x, 0.25, 0.07) - 0.5 * g(x, 0.72, 0.08) + 0.1 * (x - 0.5) ** 2;   // diminimumkan
  const X = x => 20 + x * 420, Y = x => 236 - (F(x) / 0.6) * 196;
  const pts = Array.from({ length: 121 }, (_, i) => i / 120);
  const line = pts.map((x, i) => `${i ? 'L' : 'M'}${X(x).toFixed(1)},${Y(x).toFixed(1)}`).join('');
  svg.innerHTML = `<defs><linearGradient id="ofill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8bbfdd" stop-opacity=".35"/><stop offset="1" stop-color="#8bbfdd" stop-opacity="0"/></linearGradient></defs>
    <path d="${line}L440,262L20,262Z" fill="url(#ofill)"/><path d="${line}" fill="none" stroke="#b0cde3" stroke-width="2.5"/>
    <g font-size="12" fill="#fff" font-family="Plus Jakarta Sans,sans-serif">
      <line x1="${X(.25)}" y1="${Y(.25) + 8}" x2="${X(.25)}" y2="252" stroke="#fff" stroke-opacity=".35" stroke-dasharray="3 3"/><text x="${X(.25)}" y="266" text-anchor="middle" opacity=".85">optimum lokal</text>
      <line x1="${X(.72)}" y1="${Y(.72) + 8}" x2="${X(.72)}" y2="252" stroke="#e9c46a" stroke-opacity=".7" stroke-dasharray="3 3"/><text x="${X(.72)}" y="266" text-anchor="middle" fill="#e9c46a" font-weight="700">optimum global</text>
      <text x="22" y="18" opacity=".7">fitness (makin rendah makin baik)</text>
      <text id="opt-msg" x="${X(.47)}" y="${Y(.47) - 26}" text-anchor="middle" fill="#e9c46a" opacity="0">solusi lebih buruk diterima</text>
    </g><path id="opt-trail" fill="none" stroke="#e9c46a" stroke-width="1.5" stroke-opacity=".5"/>
    <circle id="opt-g" r="8" fill="#c3ccd6" stroke="#1d3d5e" stroke-width="1.5"/><circle id="opt-s" r="8" fill="#e9c46a" stroke="#1d3d5e" stroke-width="1.5"/>`;
  // lintasan: [waktu 0..1, posisi]; SA sempat naik bukit lalu turun ke lembah terdalam
  const SA = [[0, .05], [.08, .16], [.13, .11], [.2, .23], [.26, .29], [.31, .21], [.38, .34], [.45, .43], [.5, .49], [.56, .6], [.62, .8], [.68, .66], [.74, .76], [.8, .7], [.86, .735], [1, .72]];
  const GR = [[0, .05], [.12, .17], [.2, .25], [1, .25]];
  const at = (K, t) => { for (let i = 1; i < K.length; i++) if (t <= K[i][0]) { const [t0, a] = K[i - 1], [t1, b] = K[i], u = (t - t0) / (t1 - t0), e = u * u * (3 - 2 * u); return a + (b - a) * e; } return K[K.length - 1][1]; };
  const put = (id, x) => { const c = document.getElementById(id); c.setAttribute('cx', X(x)); c.setAttribute('cy', Y(x) - 8); };
  const msg = document.getElementById('opt-msg'), trail = document.getElementById('opt-trail'), temp = document.getElementById('opt-temp');
  const D = 9000, HOLD = 2500;
  const frame = t => {
    put('opt-g', at(GR, t)); const xs = at(SA, t); put('opt-s', xs);
    const hist = []; for (let k = 0; k <= 40; k++) { const x = at(SA, t * k / 40); hist.push(`${k ? 'L' : 'M'}${X(x).toFixed(1)},${(Y(x) - 8).toFixed(1)}`); } trail.setAttribute('d', hist.join(''));
    msg.setAttribute('opacity', t > .36 && t < .54 ? 1 : 0);
    temp.style.width = `${Math.max(4, 100 * Math.pow(0.04, t))}%`;
  };
  if (matchMedia('(prefers-reduced-motion: reduce)').matches) return frame(1);
  let t0 = null;
  const loop = now => { if (t0 === null) t0 = now; const e = (now - t0) % (D + HOLD); if (document.body.classList.contains('home')) frame(Math.min(1, e / D)); requestAnimationFrame(loop); };
  requestAnimationFrame(loop);
})();

// ---------------- ringkasan ----------------
let sumMetric = 'F1';
function renderSummary() {
  const disc = Object.fromEntries(OVERALL.fitness_discrimination.map(r => [r.Dataset, r]));
  $('#ds-cards').innerHTML = OVERALL.dataset_characteristics.map(c => `
    <div class="card ds-card"><div><span class="tag">${c.Dataset}</span><b>${c.Nama.replace(/^Dataset \d - /, '')}</b></div>
    <dl><dt>Pelanggan</dt><dd>${c.n.toLocaleString('id-ID')}</dd><dt>Variabel</dt><dd>${c['p (variabel)']} (ruang ${c['ruang pencarian']})</dd>
    <dt>Churn</dt><dd>${f(c['churn (%)'], 2)}%</dd><dt>Fitness vs mayoritas</dt><dd>${f(disc[c.Dataset]['perbaikan relatif terhadap mayoritas (%)'], 1)}% lebih baik</dd></dl></div>`).join('');
  const opts = [['F1', 'F1'], ['Accuracy', 'Accuracy'], ['PR_AUC', 'PR-AUC'], ['ROC_AUC', 'ROC-AUC'], ['n_features', 'Jumlah variabel'], ['sel_time', 'Waktu seleksi (s)']];
  pills($('#sum-metric'), opts, sumMetric, v => { sumMetric = v; renderSummary(); });
  chart('ch-sum', {
    type: 'bar',
    data: { labels: DS, datasets: FAM.map(fam => ({ label: FAM_LABEL[fam], backgroundColor: COLOR[fam], data: DS.map(d => avg(runsOf(d, mainOf(d, fam)), sumMetric)) })) },
    options: { maintainAspectRatio: false, scales: { y: { beginAtZero: sumMetric !== 'F1' && sumMetric !== 'Accuracy' } }, plugins: { tooltip: { callbacks: { label: c => `${c.dataset.label}: ${f(c.raw, sumMetric === 'sel_time' ? 0 : 3)}` } } } }
  });
  const fr = OVERALL.ranking_friedman;
  $('#tbl-friedman').innerHTML = tableHTML(['Metrik', 'Blok', ...FAM.map(m => FAM_LABEL[m]), 'p-value', 'CD'],
    fr.map(r => [r.Metrik, r.Blok, ...FAM.map(m => f(r[m], 2)), f(r['p-value'], 3), f(r['CD Nemenyi'], 2)]));
  $('#tbl-discr').innerHTML = tableHTML(['Dataset', 'Error mayoritas', 'Fitness min', 'Fitness rata-rata', 'Fitness maks', 'Perbaikan (%)'],
    OVERALL.fitness_discrimination.map(r => [r.Dataset, f(r['error mayoritas'], 4), f(r.min, 4), f(r.mean, 4), f(r.max, 4), f(r['perbaikan relatif terhadap mayoritas (%)'], 1)]));
}

// ---------------- eksplorasi ----------------
const EX = { d: 'D1', fam: 'RF-GA', fold: '1' };
const GA_CODE = { one_point: '1P', two_point: '2P', uniform: 'UNI', tournament: 'TOUR', roulette: 'ROUL', rank: 'RANK' };
function exMethod() {
  if (EX.fam === 'RF-SA') return `RF-SA-${$('#ex-sched').value}-${$('#ex-t0').value}`;
  if (EX.fam === 'RF-GA') return `RF-GA-${$('#ex-cx').value}-${$('#ex-sel').value}`;
  return EX.fam;
}
function setControls(method) {
  if (method.startsWith('RF-SA-') && method !== 'RF-SA-GA') { const [, , s, t] = method.split('-'); $('#ex-sched').value = s; $('#ex-t0').value = t; }
  if (method.startsWith('RF-GA-')) { const [, , c, s] = method.split('-'); $('#ex-cx').value = c; $('#ex-sel').value = s; }
}
function renderExplorer() {
  const d = EX.d, D = DATA[d];
  pills($('#ex-ds'), DS.map(x => [x, x]), d, v => { EX.d = v; renderExplorer(); });
  pills($('#ex-fam'), FAM.map(x => [x, FAM_LABEL[x]]), EX.fam, v => { EX.fam = v; if (v === 'RF-SA' || v === 'RF-GA') setControls(mainOf(EX.d, v)); renderExplorer(); });
  $('#ex-sa').style.display = EX.fam === 'RF-SA' ? '' : 'none';
  $('#ex-ga').style.display = EX.fam === 'RF-GA' ? '' : 'none';
  const tunable = EX.fam === 'RF-SA' || EX.fam === 'RF-GA';
  $('#ex-opt').style.display = tunable ? '' : 'none';
  $('#ex-optnote').textContent = tunable ? `Optimal untuk ${d}: ${mainOf(d, EX.fam)}` : '';
  const m = exMethod(), runs = runsOf(d, m);
  if (!runs.length) {
    $('#ex-warn').innerHTML = `<div class="note">Kombinasi <b>${m}</b> tidak dijalankan dalam eksperimen. GA hanya dijalankan dengan lima kombinasi: 1P-TOUR, 2P-TOUR, UNI-TOUR, 1P-ROUL, dan 1P-RANK. Klik "Pakai konfigurasi optimal" atau pilih kombinasi lain.</div>`;
    $('#ex-body').style.display = 'none'; return;
  }
  $('#ex-warn').innerHTML = m === mainOf(d, EX.fam) && tunable ? `<div class="note info">Ini konfigurasi optimal untuk ${d} (fitness inner CV rata-rata paling kecil).</div>` : '';
  $('#ex-body').style.display = '';

  // KPI
  const k = (key, lab, dig = 3) => { const v = runs.map(r => r[key]).filter(x => x != null); return v.length ? `<div class="kpi"><span>${lab}</span><b>${f(mean(v), dig)}</b><span>sd ${f(sd(v), dig)}</span></div>` : ''; };
  $('#ex-kpi').innerHTML = k('F1', 'F1') + k('Accuracy', 'Accuracy') + k('Recall', 'Recall') + k('PR_AUC', 'PR-AUC') + k('ROC_AUC', 'ROC-AUC') + k('n_features', `Variabel (dari ${D.p})`, 1) + k('sel_time', 'Waktu seleksi (s)', 0) + k('best_fitness', 'Best fitness', 4);

  // per fold
  const rf = p => p ? `${p.n_estimators} pohon, depth ${p.max_depth ?? 'None'}, ${p.criterion}, ${p.class_weight ?? 'tanpa bobot'}` : '-';
  $('#ex-folds').innerHTML = tableHTML(['Fold', 'F1', 'Acc', 'Prec', 'Recall', 'ROC-AUC', 'PR-AUC', 'Var', 'Waktu (s)', 'Fitness', 'RF terpilih tuning'],
    runs.map(r => [r.fold, f(r.F1), f(r.Accuracy), f(r.Precision), f(r.Recall), f(r.ROC_AUC), f(r.PR_AUC), r.n_features, f(r.sel_time, 0), f(r.best_fitness, 4), `<span style="white-space:normal">${rf(r.rf_params)}</span>`]));

  // confusion
  const s = key => runs.reduce((a, r) => a + r[key], 0);
  $('#ex-cm').innerHTML = `<div class="cm"><div></div><div><b>Prediksi tidak churn</b></div><div><b>Prediksi churn</b></div>
    <div><b>Aktual tidak churn</b></div><div class="tn">TN ${s('tn')}</div><div class="fp">FP ${s('fp')}</div>
    <div><b>Aktual churn</b></div><div class="fn">FN ${s('fn')}</div><div class="tp">TP ${s('tp')}</div></div>
    <p class="muted">Dari ${s('fn') + s('tp')} pelanggan churn, ${s('tp')} tertangkap (${f(100 * s('tp') / (s('fn') + s('tp')), 1)}%).</p>`;

  // chips
  const cnt = {}; runs.forEach(r => r.features.forEach(v => cnt[v] = (cnt[v] || 0) + 1));
  $('#ex-chips').innerHTML = D.variables.map(v => `<span class="chip ${cnt[v] ? 'c' + cnt[v] : ''}" title="terpilih di ${cnt[v] || 0} dari 3 fold">${v}</span>`).join('');

  // kurva
  const cv = (D.curves[m] || {})[EX.fold];
  if (cv && cv.type === 'sa') {
    $('#ex-curve-title').textContent = `Konvergensi SA, fold ${EX.fold}`;
    chart('ch-curve', { type: 'line', data: { labels: cv.Iteration, datasets: [
      { label: 'Best fitness', data: cv.Best_Fitness, borderColor: COLOR['RF-GA'], pointRadius: 0, yAxisID: 'y' },
      { label: 'Fitness saat ini', data: cv.Current_Fitness, borderColor: COLOR['RF-SA'], pointRadius: 1.5, borderWidth: 1, yAxisID: 'y' },
      { label: 'Temperatur', data: cv.Temperature, borderColor: '#bbb', borderDash: [4, 3], pointRadius: 0, yAxisID: 'y2' }] },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales: { x: { title: { display: true, text: 'Iterasi' } }, y: { title: { display: true, text: 'Fitness' } }, y2: { position: 'right', grid: { display: false }, title: { display: true, text: 'Temperatur' } } } } });
    const r = runs.find(x => x.fold == EX.fold);
    $('#ex-curve-note').textContent = r ? `T0 = ${f(r.t0, 4)}. Proporsi langkah memburuk yang diterima: ${f(r.acc_worse * 100, 0)}%.` : '';
  } else if (cv && cv.type === 'ga') {
    $('#ex-curve-title').textContent = `Konvergensi ${EX.fam === 'RF-SA-GA' ? 'tahap GA hybrid' : 'GA'}, fold ${EX.fold}`;
    chart('ch-curve', { type: 'line', data: { labels: cv.Generation, datasets: [
      { label: 'Terbaik', data: cv.Best_Fitness, borderColor: COLOR['RF-GA'], pointRadius: 0 },
      { label: 'Rata-rata', data: cv.Mean_Fitness, borderColor: COLOR['RF-SA'], pointRadius: 0 },
      { label: 'Terburuk', data: cv.Worst_Fitness, borderColor: '#bbb', pointRadius: 0 }] },
      options: { maintainAspectRatio: false, interaction: { mode: 'index', intersect: false }, scales: { x: { title: { display: true, text: 'Generasi' } }, y: { title: { display: true, text: 'Fitness' } } } } });
    $('#ex-curve-note').textContent = `Kromosom unik di generasi terakhir: ${cv.N_Unique.at(-1)}. Variabel pada solusi terbaik: ${cv.N_Selected_Best.at(-1)}.`;
  } else {
    if (CH['ch-curve']) { CH['ch-curve'].destroy(); delete CH['ch-curve']; }
    $('#ex-curve-title').textContent = 'Konvergensi';
    $('#ex-curve-note').textContent = EX.fam === 'RF' ? 'RF memakai semua variabel, jadi tidak ada proses pencarian.' : 'EFI tidak iteratif: variabel diurutkan sekali menurut importance.';
  }

  // perbandingan
  const cmp = FAM.map(fam => fam === EX.fam ? m : mainOf(d, fam));
  chart('ch-cmp', { type: 'bar', data: { labels: cmp.map(x => x.replace('RF-', '')), datasets: [{ label: 'F1 rata-rata', data: cmp.map(x => avg(runsOf(d, x), 'F1')),
    backgroundColor: FAM.map(fam => fam === EX.fam ? COLOR['RF-SA'] : '#d6e0ee') }] },
    options: { indexAxis: 'y', maintainAspectRatio: false, plugins: { legend: { display: false } } } });

  // grafik tambahan: importance EFI atau tahap SA hybrid
  const xc = $('#ex-extra-card');
  if (EX.fam === 'RF-EFI' && D.importance) {
    xc.style.display = '';
    $('#ex-extra-title').textContent = 'Feature importance (fold 1)';
    const idx = D.importance.Variable.map((v, i) => i).sort((a, b) => D.importance.Importance[b] - D.importance.Importance[a]).slice(0, 25);
    const chosen = new Set(runs[0].features);
    chart('ch-extra', { type: 'bar', data: { labels: idx.map(i => D.importance.Variable[i]), datasets: [{ label: 'Importance', data: idx.map(i => D.importance.Importance[i]),
      backgroundColor: idx.map(i => chosen.has(D.importance.Variable[i]) ? COLOR['RF-EFI'] : '#d6e0ee') }] },
      options: { indexAxis: 'y', maintainAspectRatio: false, plugins: { legend: { display: false } } } });
    $('#ex-extra-note').textContent = 'Batang berwarna adalah variabel yang dipilih EFI di fold 1 (25 variabel teratas ditampilkan).';
  } else if (EX.fam === 'RF-SA-GA' && D.hybrid_stage[EX.fold]) {
    xc.style.display = '';
    const h = D.hybrid_stage[EX.fold], r = runs.find(x => x.fold == EX.fold);
    $('#ex-extra-title').textContent = `Tahap SA pada 30 individu awal hybrid, fold ${EX.fold}`;
    chart('ch-extra', { type: 'bar', data: { labels: h.Individual, datasets: [
      { label: 'Sebelum SA', data: h.Fitness_Before, backgroundColor: '#d6e0ee' }, { label: 'Sesudah SA', data: h.Fitness_After_SA, backgroundColor: COLOR['RF-SA-GA'] }] },
      options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: 'Individu' } }, y: { beginAtZero: false, title: { display: true, text: 'Fitness' } } } } });
    $('#ex-extra-note').textContent = r ? `Terbaik di pool acak ${f(r.best_pool, 4)}, sesudah SA ${f(r.best_before_ga, 4)}, sesudah GA ${f(r.best_fitness, 4)}.` : '';
  } else xc.style.display = 'none';

  // tabel semua konfigurasi
  const rc = $('#ex-rank-card');
  if (tunable) {
    rc.style.display = '';
    const prefix = EX.fam + '-', ms = [...new Set(D.runs.map(r => r.method))].filter(x => x.startsWith(prefix) && x !== 'RF-SA-GA');
    const rows = ms.map(x => { const rr = runsOf(d, x); return { x, fit: avg(rr, 'best_fitness'), F1: avg(rr, 'F1'), n: avg(rr, 'n_features'), t: avg(rr, 'sel_time') }; }).sort((a, b) => a.fit - b.fit);
    $('#ex-rank').innerHTML = tableHTML(['Konfigurasi', 'Fitness inner', 'F1 test', 'Variabel', 'Waktu (s)'],
      rows.map(r => [r.x === m ? `<b>${r.x}</b>` : r.x, f(r.fit, 4), f(r.F1), f(r.n, 1), f(r.t, 0)]), rows.findIndex(r => r.x === mainOf(d, EX.fam)));
  } else rc.style.display = 'none';
}
['#ex-sched', '#ex-t0', '#ex-cx', '#ex-sel'].forEach(s => $(s).onchange = renderExplorer);
$('#ex-fold').onchange = () => { EX.fold = $('#ex-fold').value; renderExplorer(); };
$('#ex-opt').onclick = () => { setControls(mainOf(EX.d, EX.fam)); renderExplorer(); };

// ---------------- sensitivitas ----------------
const SE = { d: 'D1' };
const SENS_PREFIX = { 'SA': 'SA', 'GA': 'GA', 'GA (alpha)': 'GA', 'SA-GA': 'HY' };
function renderSensFactors() {
  const recs = DATA[SE.d].sensitivity, algos = [...new Set(recs.map(r => r.Algo))];
  const a = algos.includes($('#se-algo').value) ? $('#se-algo').value : algos[0];
  $('#se-algo').innerHTML = algos.map(x => `<option ${x === a ? 'selected' : ''}>${x}</option>`).join('');
  const facs = [...new Set(recs.filter(r => r.Algo === a).map(r => r.Factor))], cur = $('#se-fac').value;
  $('#se-fac').innerHTML = facs.map(x => `<option ${x === cur ? 'selected' : ''}>${x}</option>`).join('');
}
function renderSens() {
  pills($('#se-ds'), DS.map(x => [x, x, !DATA[x].sensitivity]), SE.d, v => { SE.d = v; renderSensFactors(); renderSens(); });
  const a = $('#se-algo').value, fac = $('#se-fac').value, met = $('#se-met').value;
  const recs = DATA[SE.d].sensitivity.filter(r => r.Algo === a && r.Factor === fac);
  const lab = recs.map(r => String(r.Value));
  chart('ch-sens', { type: 'bar', data: { labels: lab, datasets: [{ label: $('#se-met').selectedOptions[0].text, data: recs.map(r => r[met]), backgroundColor: COLOR['RF-SA'] }] },
    options: { maintainAspectRatio: false, plugins: { legend: { display: false } }, scales: { x: { title: { display: true, text: fac } }, y: { beginAtZero: false } } } });
  $('#se-tbl').innerHTML = tableHTML([fac, 'Best fitness', 'Variabel', 'Waktu (s)', 'F1', 'Accuracy', 'Recall', 'PR-AUC'],
    recs.map(r => [r.Value, f(r.best_fitness, 4), r.N_Features ?? '-', f(r.Selection_Time_sec, 0), f(r.F1), f(r.Accuracy), f(r.Recall), f(r.PR_AUC)]));
  const pre = SENS_PREFIX[a], SC = DATA[SE.d].sensitivity_curves, pal = ['#3b7cab', '#b8914f', '#8bbfdd', '#1d3d5e'];
  if (!pre) { if (CH['ch-sens-curve']) { CH['ch-sens-curve'].destroy(); delete CH['ch-sens-curve']; } $('#se-curve-note').textContent = 'Parameter RF tidak punya kurva pencarian.'; return; }
  const sets = recs.map((r, i) => { const nm = `SENS-${pre}-${fac}=${r.Value}`; const c = SC[nm] || SC[`SENS-${pre}-base`]; return c && { label: `${r.Value}${SC[nm] ? '' : ' (dasar)'}`, data: c.Best_Fitness, borderColor: pal[i % 4], pointRadius: 0, x: c.Iteration || c.Generation }; }).filter(Boolean);
  const L = Math.max(...sets.map(s => s.x.length));
  chart('ch-sens-curve', { type: 'line', data: { labels: [...Array(L).keys()], datasets: sets }, options: { maintainAspectRatio: false, scales: { x: { title: { display: true, text: pre === 'SA' ? 'Iterasi' : 'Generasi' } } } } });
  $('#se-curve-note').textContent = 'Untuk hybrid, kurva hanya tahap GA. Label "(dasar)" berarti run dengan nilai dasar yang dipakai ulang.';
}
$('#se-algo').onchange = () => { renderSensFactors(); renderSens(); };
$('#se-fac').onchange = renderSens; $('#se-met').onchange = renderSens;

// ---------------- metodologi ----------------
let ME = 'D1';
function renderManual() {
  pills($('#me-ds'), DS.map(x => [x, x]), ME, v => { ME = v; renderManual(); });
  const M = DATA[ME].manual, bits = x => `<code>${String(x).padStart(DATA[ME].p, '0')}</code>`; // CSV membuang nol di depan
  $('#me-sa').innerHTML = tableHTML(['Iterasi', 'T', 'Bit dibalik', 'Fitness saat ini', 'Fitness tetangga', 'Delta', 'P(terima)', 'u', 'Diterima', 'Best'],
    M.sa.map(r => [r.Iteration, f(r.Temperature, 2), r.Flipped_Var ?? '-', f(r.Current_Fitness, 4), f(r.Neighbor_Fitness, 4), f(r.Delta, 4), f(r.Accept_Prob, 3), f(r.Random_U, 3), r.Accepted == null ? '-' : r.Accepted ? 'ya' : 'tidak', f(r.Best_Fitness, 4)]));
  $('#me-ga').innerHTML = tableHTML(['Pasangan', 'Parent 1', 'f1', 'Parent 2', 'f2', 'u vs pc', 'Crossover', 'Anak sebelum mutasi', 'Bit dimutasi', 'Anak sesudah mutasi'],
    M.ga_ops.map(r => [r.Pair, bits(r.Parent1), f(+r.Parent1_Fitness, 4), bits(r.Parent2), f(+r.Parent2_Fitness, 4), `${f(+r.U_Crossover, 3)} / ${r.Pc}`, r.Crossover, bits(r.Child_Before_Mutation), r.Mutated_Bits || '-', bits(r.Child_After_Mutation)]));
}

// ---------------- dataset ----------------
let DSX = 'D1';
function renderDataset() {
  $('#ds-pick').innerHTML = DS.map((d, i) => { const e = EDA[d]; return `<button data-v="${d}" class="${d === DSX ? 'on' : ''}"><em>0${i + 1}</em><b>${DATA[d].name.replace(/^Dataset \d+ - /, '')}</b><span>${e.n.toLocaleString('id-ID')} pelanggan · ${e.p} variabel · churn ${f(e.churn_pct, 1)}%</span></button>`; }).join('');
  $('#ds-pick').onclick = ev => { const b = ev.target.closest('button'); if (b) { DSX = b.dataset.v; renderDataset(); } };
  const e = EDA[DSX], D = DATA[DSX], vt = D.var_types;
  $('#ds-title').textContent = D.name;
  $('#ds-kpi').innerHTML = [['Pelanggan', e.n.toLocaleString('id-ID')], ['Churn', `${e.churn.toLocaleString('id-ID')} (${f(e.churn_pct, 1)}%)`], ['Variabel', `${e.p} (${e.n_num} num · ${e.n_cat} kat)`], ['Sel kosong', e.missing_cells.toLocaleString('id-ID')]]
    .map(([a, b]) => `<div><span>${a}</span><b>${b}</b></div>`).join('');
  const cat = [...(vt.categorical || []), ...(vt.frequency || [])];
  $('#ds-vars').innerHTML = `<b class="muted">Numerik</b><div class="vchips">${vt.numeric.map(v => `<span>${v}</span>`).join('')}</div>` +
    (cat.length ? `<b class="muted">Kategorik</b><div class="vchips cat">${cat.map(v => `<span>${v}</span>`).join('')}</div>` : '');
  const miss = Object.entries(e.missing_vars);
  $('#ds-src').innerHTML = `Sumber: ${D.source}. ${D.note}` + (miss.length ? ` Variabel dengan nilai kosong: ${miss.map(([k, v]) => `${k} (${v.toLocaleString('id-ID')})`).join(', ')}.` : '');
  chart('ch-ds-mi', { type: 'bar', data: { labels: e.mi.var, datasets: [{ label: 'Mutual information', data: e.mi.val, backgroundColor: e.mi.var.map((_, i) => i < 2 ? '#3b7cab' : '#b0cde3'), borderRadius: 4 }] },
    options: { indexAxis: 'y', maintainAspectRatio: false, plugins: { legend: { display: false } } } });
  const avgC = e.churn_pct;
  Object.entries(e.by).forEach(([v, g], k) => {
    $(`#ds-by${k + 1}-t`).textContent = `Proporsi churn menurut ${v}`;
    $(`#ds-by${k + 1}-n`).textContent = `Dikelompokkan per ${g.kind}. Garis putus-putus = rata-rata churn ${f(avgC, 1)}%.`;
    chart(`ch-ds-by${k + 1}`, { type: 'bar', data: { labels: g.labels, datasets: [
      { label: 'Churn (%)', data: g.churn, backgroundColor: g.churn.map(c => c > avgC ? '#b8914f' : '#8bbfdd'), borderRadius: 4 },
      { type: 'line', label: 'Rata-rata', data: g.labels.map(() => avgC), borderColor: '#1d3d5e', borderDash: [5, 4], pointRadius: 0, borderWidth: 1.5 }] },
      options: { maintainAspectRatio: false, plugins: { legend: { display: false }, tooltip: { callbacks: { afterLabel: c => c.datasetIndex ? '' : `n = ${g.n[c.dataIndex].toLocaleString('id-ID')} pelanggan` } } }, scales: { y: { title: { display: true, text: '% churn' } } } } });
  });
}

// ---------------- init ----------------
window.READY = (async () => {
  const get = n => fetch(`data/${n}.json`).then(r => r.json());
  OVERALL = await get('overall');
  for (const d of DS) DATA[d] = await get(d);
  Chart.defaults.font.family = 'Inter,"Segoe UI",system-ui,sans-serif';
  Chart.defaults.color = '#34465a';
  renderSummary();
  setControls(mainOf('D1', 'RF-GA')); setControls(mainOf('D1', 'RF-SA'));
  renderExplorer();
  renderSensFactors(); renderSens();
  renderManual();
  EDA = await get('eda'); renderDataset();
  const sp = document.getElementById('splash'); setTimeout(() => sp.classList.add('hide'), 600); setTimeout(() => sp.remove(), 1500);
})().catch(e => {
  console.error(e); document.getElementById('splash')?.remove(); document.querySelector('main').insertAdjacentHTML('afterbegin', `<div class="note">Gagal memuat data: ${e.message}. Buka lewat server (GitHub Pages atau python -m http.server), bukan langsung dari file.</div>`); });
