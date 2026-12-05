// Web Worker fitness: menyimpan data yang sudah diproses, lalu menghitung fitness Random Forest per kromosom.
// Beberapa worker berjalan paralel; logika SA/GA ada di thread utama (ringan) dan hanya meminta nilai fitness.
importScripts('engine.js?v=5');
let E = null, key = null, fits = {};
onmessage = ({ data: m }) => {
  try {
    let v;
    if (m.type === 'prep') {
      if (m.key !== key) { if (m.prep.catVars) m.prep.catVars = new Set(m.prep.catVars); E = Engine.prepare(m.raw, m.prep); key = m.key; fits = {}; }
      v = { p: E.p, names: E.names, n: E.n, ntr: E.tr.length };
    } else {
      const fk = JSON.stringify(m.fit), fit = fits[fk] || (fits[fk] = Engine.makeFitness(E, m.fit));
      v = m.type === 'fit' ? fit(m.mask) : Engine.testEval(E, m.mask, m.fit);
    }
    postMessage({ id: m.id, v });
  } catch (e) { postMessage({ id: m.id, err: e.message }); }
};
