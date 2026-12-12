"""Hybrid SA-GA, adaptasi kerangka SAGA (Marjit dkk., 2023) untuk RF dan data churn.

Tahapan:
    1. Pool acak berukuran K0 x c (SAGA Bagian 4.2).
    2. Pilih c individu awal. Versi sederhana dari inisialisasi berbasis clustering:
       pool dikelompokkan dengan KMeans menjadi c klaster, lalu diambil individu terbaik
       dari tiap klaster (rancangan; SAGA membentuk individu baru dari goodness per fitur).
    3. SA memperbaiki n_sa individu secara lokal (SAGA: SA dijalankan pada setiap individu).
    4. Populasi hasil SA menjadi populasi awal GA: roulette-wheel, uniform crossover,
       Pc/Pm adaptif (SAGA Pers. 10-11), elitism.
    5. Kromosom terbaik akhir menjadi subset fitur terpilih.

Modifikasi terhadap SAGA: tanpa filter MICC, fitness memakai bentuk GRAS (tanpa komponen
mutual information), classifier RF, dan iterasi SA per individu dikurangi.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from .fitness import mask_to_str
from .ga import init_population, run_ga
from .sa import run_sa


def select_initial(pool, pool_fit, c, method, seed):
    """Memilih c individu awal dari pool: acak, c terbaik, atau satu terbaik dari setiap klaster KMeans."""
    if method == "random":
        return list(range(c))
    if method == "best":
        return list(np.argsort(pool_fit)[:c])
    # cluster
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        labels = KMeans(n_clusters=c, n_init=3, random_state=seed).fit_predict(pool.astype(float))
    chosen = []
    # Ambil individu dengan fitness terkecil dari setiap klaster
    for lab in np.unique(labels):
        members = np.flatnonzero(labels == lab)
        chosen.append(int(members[np.argmin(pool_fit[members])]))
    # bila klaster kosong/duplikat, lengkapi dengan individu terbaik yang belum terpilih
    for i in np.argsort(pool_fit):
        if len(chosen) >= c:
            break
        if int(i) not in chosen:
            chosen.append(int(i))
    return chosen[:c]


def run_hybrid(fitness, n_vars: int, cfg: dict, seed: int = 42, var_names=None) -> dict:
    """Menjalankan hybrid SA-GA: pool acak, pemilihan individu awal, perbaikan SA, lalu GA."""
    rng = np.random.default_rng(seed)
    c, K0 = cfg["pop_size"], cfg["K0"]

    # Tahap 1: pool acak K0 x c
    pool = init_population(K0 * c, n_vars, rng)
    pool_fit = np.array([fitness(ind) for ind in pool])

    # Tahap 2: c individu awal
    chosen = select_initial(pool, pool_fit, c, cfg["init"], seed)
    population = pool[chosen].copy()
    pop_fit = pool_fit[chosen].copy()

    # Tahap 3: SA pada n_sa individu (urut dari yang terbaik)
    n_sa = min(cfg["n_sa"], c)
    sa_targets = list(np.argsort(pop_fit)[:n_sa])
    stage_rows, sa_logs = [], []
    # Catat kromosom setiap individu sebelum dan sesudah SA
    for i in range(c):
        row = {"Individual": i + 1, "Pool_Index": int(chosen[i]),
               "Chromosome_Before": mask_to_str(population[i]),
               "Fitness_Before": float(pop_fit[i]), "N_Before": int(population[i].sum()),
               "SA_Applied": i in sa_targets}
        if i in sa_targets:
            res = run_sa(fitness, n_vars, schedule=cfg["sa_schedule"], T0=cfg["sa_T0"],
                         cooling_rate=cfg["sa_cooling_rate"], max_iter=cfg["sa_iter"],
                         acceptance=cfg["sa_acceptance"], seed=seed + 1000 + i,
                         x0=population[i].copy(), var_names=var_names)
            population[i] = res["best_mask"]
            pop_fit[i] = res["best_fitness"]
            log = res["log"].copy()
            log.insert(0, "Individual", i + 1)
            sa_logs.append(log)
        row.update({"Chromosome_After_SA": mask_to_str(population[i]),
                    "Fitness_After_SA": float(pop_fit[i]), "N_After_SA": int(population[i].sum())})
        stage_rows.append(row)

    # Tahap 4: GA dari populasi hasil SA
    adaptive = {k: cfg[k] for k in ("pc_max", "pc_min", "pm_max", "pm_min")}
    ga_res = run_ga(fitness, n_vars, pop_size=c, generations=cfg["generations"],
                    elitism=cfg["elitism"], selection=cfg["selection"],
                    crossover_type=cfg["crossover"], seed=seed, init_pop=population,
                    adaptive=adaptive)

    # Susun log pool dan hasil akhir
    pool_df = pd.DataFrame({"Pool_Index": range(len(pool)),
                            "Chromosome": [mask_to_str(p) for p in pool],
                            "Fitness": pool_fit, "N_Selected": pool.sum(axis=1),
                            "Chosen": [i in chosen for i in range(len(pool))]})
    return {
        "best_mask": ga_res["best_mask"], "best_fitness": ga_res["best_fitness"],
        "pool": pool_df, "sa_stage": pd.DataFrame(stage_rows),
        "sa_log": pd.concat(sa_logs, ignore_index=True) if sa_logs else pd.DataFrame(),
        "history": ga_res["history"], "population_log": ga_res["population_log"],
        "operations_log": ga_res["operations_log"],
        "best_before_ga": float(pop_fit.min()), "best_pool": float(pool_fit.min()),
    }
