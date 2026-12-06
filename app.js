// Website hasil eksperimen: membaca data/*.json (hasil tools/export_website_data.py)
const DS = ['D1', 'D2', 'D3', 'D4'];
const FAM = ['RF', 'RF-EFI', 'RF-SA', 'RF-GA', 'RF-SA-GA'];
const FAM_LABEL = { 'RF': 'RF', 'RF-EFI': 'EFI', 'RF-SA': 'SA', 'RF-GA': 'GA', 'RF-SA-GA': 'SA-GA' };
const COLOR = { 'RF': '#8a949a', 'RF-EFI': '#7d9bb8', 'RF-SA': '#c48a2c', 'RF-GA': '#2f6f6a', 'RF-SA-GA': '#41566e' };
const FAM_NAME = { 'RF': 'RF tanpa seleksi', 'RF-EFI': 'RF-EFI', 'RF-SA': 'RF-SA', 'RF-GA': 'RF-GA', 'RF-SA-GA': 'RF hybrid SA-GA' };
const METRICS = ['F1', 'Accuracy', 'Precision', 'Recall', 'ROC_AUC', 'PR_AUC'];
const DATA = {}; let OVERALL = null;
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
const CRUMB = { beranda: ['Beranda'], latar: ['Penelitian', 'Latar Belakang'], dataset: ['Penelitian', 'Dataset'], metode: ['Penelitian', 'Metodologi'],
  'sim-ga': ['Simulator', 'Genetic Algorithm'], 'sim-sa': ['Simulator', 'Simulated Annealing'], 'sim-hy': ['Simulator', 'Hybrid SA-GA'],
  hasil: ['Hasil', 'Hasil Eksperimen'], perbandingan: ['Hasil', 'Perbandingan Metode'], eksplorasi: ['Hasil', 'Eksplorasi Konfigurasi'],
  sensitivitas: ['Hasil', 'Sensitivitas Parameter'], referensi: ['Pustaka', 'Referensi'] };
const side = document.getElementById('side'), menuBtn = document.getElementById('menu-btn');
const setMenu = open => { side.classList.toggle('open', open); menuBtn.setAttribute('aria-expanded', open); };
menuBtn.onclick = () => setMenu(!side.classList.contains('open'));
document.addEventListener('keydown', e => { if (e.key === 'Escape') setMenu(false); });
function route() {
  const target = document.getElementById(location.hash.slice(1) || 'beranda');
  const sec = target && target.closest('main > section');
  if (!sec) return;
  const id = sec.id;
  document.querySelectorAll('main > section').forEach(s => s.classList.toggle('on', s === sec));
  document.querySelectorAll('.side-nav a').forEach(a => { const on = a.dataset.tab === id; a.classList.toggle('on', on); if (on) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current'); });
  const setup = document.getElementById('sim-setup');
  if (id.startsWith('sim')) { sec.querySelector('.sim-head').after(setup); setup.style.display = ''; } else setup.style.display = 'none';
  document.getElementById('crumb').textContent = CRUMB[id].join(' / ');
  document.title = `${CRUMB[id].at(-1)} · Seleksi Variabel Churn`;
  setMenu(false);
  if (target !== sec) setTimeout(() => target.scrollIntoView(), 50); else window.scrollTo({ top: 0 });
  if (id === 'hasil' || id === 'perbandingan') Object.values(CH).forEach(c => c.resize());
}
window.addEventListener('hashchange', route);
route();

// ---------------- ringkasan ----------------
let sumMetric = 'F1';
function renderSummary() {
  const disc = Object.fromEntries(OVERALL.fitness_discrimination.map(r => [r.Dataset, r]));
  $('#ds-table').innerHTML = tableHTML(['Dataset', 'Nama', 'Pelanggan', 'Variabel (p)', 'Ruang pencarian', 'Churn (%)'],
    OVERALL.dataset_characteristics.map(c => [c.Dataset, c.Nama.replace(/^Dataset \d - /, ''), c.n.toLocaleString('id-ID'), c['p (variabel)'], String(c['ruang pencarian']).replace(/2\^(\d+)/, '2<sup>$1</sup>'), f(c['churn (%)'], 2)]));
  const opts = [['F1', 'F1'], ['Recall', 'Recall'], ['Precision', 'Precision'], ['Accuracy', 'Accuracy'], ['PR_AUC', 'PR-AUC'], ['ROC_AUC', 'ROC-AUC'], ['n_features', 'Jumlah variabel'], ['sel_time', 'Waktu seleksi (s)']];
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

// ---------------- hasil eksperimen per dataset ----------------
let HS = 'D1';
function renderHasil() {
  pills($('#hs-ds'), DS.map(x => [x, x]), HS, v => { HS = v; renderHasil(); });
  const p = DATA[HS].p, rows = FAM.map(fam => {
    const R = runsOf(HS, mainOf(HS, fam)), F1 = R.map(r => r.F1), nf = avg(R, 'n_features');
    return { fam, cfg: mainOf(HS, fam), R, acc: avg(R, 'Accuracy'), prec: avg(R, 'Precision'), rec: avg(R, 'Recall'), f1: mean(F1), f1sd: sd(F1), auc: avg(R, 'ROC_AUC'), nf, red: 100 * (1 - nf / p), t: avg(R, 'sel_time') };
  });
  const best = rows.reduce((b, r, i) => r.f1 > rows[b].f1 ? i : b, 0);
  $('#hs-table').innerHTML = tableHTML(['Metode', 'Konfigurasi', 'Accuracy', 'Precision', 'Recall', 'F1 ± sd', 'ROC-AUC', 'Variabel', 'Reduksi', 'Waktu seleksi'],
    rows.map(r => [FAM_NAME[r.fam], r.cfg.replace(/^RF-?/, '') || '-', f(r.acc), f(r.prec), f(r.rec), `${f(r.f1)} ± ${f(r.f1sd)}`, f(r.auc), `${f(r.nf, 1)} / ${p}`, `${f(r.red, 1)}%`, `${f(r.t, 0)} s`]), best);
  $('#hs-note').textContent = `Baris yang disorot memiliki F1 rata-rata tertinggi pada ${HS}. Reduksi = 1 − (rata-rata variabel terpilih / ${p}). Waktu seleksi tidak termasuk tuning Random Forest; waktu pada D2 dan D3 terpengaruh beban mesin saat eksperimen.`;
  $('#hs-cm').innerHTML = rows.map(r => {
    const t = k => r.R.reduce((a, x) => a + x[k], 0), tn = t('tn'), fp = t('fp'), fn = t('fn'), tp = t('tp'), n0 = tn + fp, n1 = fn + tp;
    const cell = (v, n, ok) => `<td class="${ok ? 'ok' : 'err'}" style="--a:${(v / n).toFixed(3)}"><b>${v.toLocaleString('id-ID')}</b><span>${f(100 * v / n, 1)}%</span></td>`;
    return `<figure class="cm-fig"><figcaption>${FAM_NAME[r.fam]}</figcaption><table class="cm">
      <tr><th></th><th>Prediksi tidak churn</th><th>Prediksi churn</th></tr>
      <tr><th>Aktual tidak churn</th>${cell(tn, n0, 1)}${cell(fp, n0, 0)}</tr>
      <tr><th>Aktual churn</th>${cell(fn, n1, 0)}${cell(tp, n1, 1)}</tr></table></figure>`;
  }).join('');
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
    backgroundColor: FAM.map(fam => fam === EX.fam ? COLOR['RF-SA'] : '#c9d6d9') }] },
    options: { indexAxis: 'y', maintainAspectRatio: false, plugins: { legend: { display: false } } } });

  // grafik tambahan: importance EFI atau tahap SA hybrid
  const xc = $('#ex-extra-card');
  if (EX.fam === 'RF-EFI' && D.importance) {
    xc.style.display = '';
    $('#ex-extra-title').textContent = 'Feature importance (fold 1)';
    const idx = D.importance.Variable.map((v, i) => i).sort((a, b) => D.importance.Importance[b] - D.importance.Importance[a]).slice(0, 25);
    const chosen = new Set(runs[0].features);
    chart('ch-extra', { type: 'bar', data: { labels: idx.map(i => D.importance.Variable[i]), datasets: [{ label: 'Importance', data: idx.map(i => D.importance.Importance[i]),
      backgroundColor: idx.map(i => chosen.has(D.importance.Variable[i]) ? COLOR['RF-EFI'] : '#d5dadb') }] },
      options: { indexAxis: 'y', maintainAspectRatio: false, plugins: { legend: { display: false } } } });
    $('#ex-extra-note').textContent = 'Batang berwarna adalah variabel yang dipilih EFI di fold 1 (25 variabel teratas ditampilkan).';
  } else if (EX.fam === 'RF-SA-GA' && D.hybrid_stage[EX.fold]) {
    xc.style.display = '';
    const h = D.hybrid_stage[EX.fold], r = runs.find(x => x.fold == EX.fold);
    $('#ex-extra-title').textContent = `Tahap SA pada 30 individu awal hybrid, fold ${EX.fold}`;
    chart('ch-extra', { type: 'bar', data: { labels: h.Individual, datasets: [
      { label: 'Sebelum SA', data: h.Fitness_Before, backgroundColor: '#d5dadb' }, { label: 'Sesudah SA', data: h.Fitness_After_SA, backgroundColor: COLOR['RF-SA-GA'] }] },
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
  const pre = SENS_PREFIX[a], SC = DATA[SE.d].sensitivity_curves, pal = ['#5e3a8f', '#d9822b', '#2f9e8f', '#b4436c'];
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

// ---------------- init ----------------
window.READY = (async () => {
  const get = n => fetch(`data/${n}.json`).then(r => r.json());
  OVERALL = await get('overall');
  for (const d of DS) DATA[d] = await get(d);
  Chart.defaults.font.family = '"Public Sans","Segoe UI",system-ui,sans-serif';
  Chart.defaults.color = '#3d4a4f';
  Chart.defaults.borderColor = '#e4e1d8';
  renderSummary(); renderHasil();
  setControls(mainOf('D1', 'RF-GA')); setControls(mainOf('D1', 'RF-SA'));
  renderExplorer();
  renderSensFactors(); renderSens();
  renderManual();
  document.getElementById('splash').remove();
})().catch(e => {
  console.error(e); document.getElementById('splash')?.remove(); document.querySelector('main').insertAdjacentHTML('afterbegin', `<div class="note err" role="alert">Gagal memuat data: ${e.message}. Buka lewat server (GitHub Pages atau python -m http.server), bukan langsung dari file.</div>`); });
