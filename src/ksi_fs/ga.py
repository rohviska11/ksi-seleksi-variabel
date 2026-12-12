"""Genetic Algorithm untuk seleksi fitur biner (fitness diminimumkan).

Operator:
    selection : tournament, roulette (bobot 1/f atau f_max - f), rank (bobot linear peringkat)
    crossover : one_point, two_point, uniform
    mutation  : bit-flip dengan peluang pm per gen
    elitism   : sejumlah kromosom terbaik disalin ke generasi berikutnya

Opsi `adaptive` meniru SAGA Pers. 10-11 (disesuaikan ke minimisasi):
    f' = fitness terbaik dari dua parent, f_avg = rata-rata fitness populasi, g = generasi
    Pc = Pc_max - (Pc_max - Pc_min) * g / G   jika f' lebih baik dari f_avg, selain itu Pc_max
    Pm = Pm_min + (Pm_max - Pm_min) * g / G   jika f' lebih baik dari f_avg, selain itu Pm_min
    Threshold mutasi di SAGA "hand-coded" dan tidak dilaporkan; di sini dipakai f_avg (rancangan).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .fitness import ensure_nonempty, mask_to_str


def init_population(pop_size: int, n_vars: int, rng) -> np.ndarray:
    """Membangkitkan populasi acak; setiap kromosom dijamin memilih minimal satu variabel."""
    pop = rng.integers(0, 2, size=(pop_size, n_vars)).astype(int)
    return np.array([ensure_nonempty(ind, rng) for ind in pop])


def selection_probabilities(fit: np.ndarray, method: str, roulette_scaling: str = "inverse"):
    """Peluang terpilih setiap individu untuk seleksi roulette atau rank (tournament tidak memakai peluang)."""
    fit = np.asarray(fit, dtype=float)
    if method == "roulette":
        # Fitness diminimumkan, jadi bobot roulette dibuat berbanding terbalik dengan fitness
        w = 1.0 / (fit + 1e-12) if roulette_scaling == "inverse" else (fit.max() - fit + 1e-6)
    elif method == "rank":
        order = np.argsort(fit)                      # terbaik -> terburuk
        w = np.empty(len(fit))
        w[order] = np.arange(len(fit), 0, -1)       # terbaik mendapat bobot n
    else:
        return None
    return w / w.sum()


def select_index(fit, rng, method="tournament", tournament_size=3, probs=None) -> int:
    """Memilih indeks satu induk. Tournament mengambil yang terbaik dari beberapa kandidat acak."""
    if method == "tournament":
        cand = rng.choice(len(fit), size=min(tournament_size, len(fit)), replace=False)
        return int(cand[np.argmin(np.asarray(fit)[cand])])
    return int(rng.choice(len(fit), p=probs))


def crossover(p1, p2, method: str, rng):
    """Menyilangkan dua induk; mengembalikan dua anak dan keterangan titik atau mask crossover."""
    n = len(p1)
    c1, c2 = p1.copy(), p2.copy()
    if n < 2:
        return c1, c2, "-"
    # One-point: bagian setelah satu titik potong acak ditukar
    if method == "one_point":
        pt = int(rng.integers(1, n))
        c1 = np.concatenate([p1[:pt], p2[pt:]])
        c2 = np.concatenate([p2[:pt], p1[pt:]])
        info = f"titik={pt}"
    # Two-point: segmen di antara dua titik potong ditukar
    elif method == "two_point" and n >= 3:
        a, b = sorted(rng.choice(np.arange(1, n), size=2, replace=False))
        c1[a:b], c2[a:b] = p2[a:b], p1[a:b]
        info = f"titik={a},{b}"
    elif method == "two_point":
        return crossover(p1, p2, "one_point", rng)
    # Uniform: setiap gen ditukar dengan peluang 0,5
    elif method == "uniform":
        m = rng.random(n) < 0.5
        c1[m], c2[m] = p2[m], p1[m]
        info = "mask=" + mask_to_str(m.astype(int))
    else:
        raise ValueError(f"Crossover tidak dikenal: {method}")
    return c1.astype(int), c2.astype(int), info


def mutate(ind, pm: float, rng):
    """Mutasi bit-flip: setiap gen dibalik dengan peluang pm. Mengembalikan anak dan posisi bit yang berubah."""
    m = rng.random(len(ind)) < pm
    out = ind.copy()
    out[m] = 1 - out[m]
    return ensure_nonempty(out, rng), np.flatnonzero(m).tolist()


def run_ga(fitness, n_vars: int, pop_size: int = 30, generations: int = 20, pc: float = 0.8,
           pm: float = 0.2, elitism: int = 1, selection: str = "tournament",
           crossover_type: str = "one_point", tournament_size: int = 3,
           roulette_scaling: str = "inverse", seed: int = 42, init_pop=None,
           adaptive: dict | None = None, detail_generations: int = 1) -> dict:
    """Menjalankan GA dan mengembalikan kromosom terbaik, riwayat per generasi, serta log populasi dan operasi."""
    rng = np.random.default_rng(seed)
    pop = init_population(pop_size, n_vars, rng) if init_pop is None else np.asarray(init_pop, dtype=int).copy()
    pop_size = len(pop)
    # Hitung fitness populasi awal
    fit = np.array([fitness(ind) for ind in pop])

    history, pop_log, ops_log = [], [], []

    # Setiap generasi: urutkan populasi, catat riwayat, lalu bentuk generasi berikutnya
    for g in range(generations + 1):
        order = np.argsort(fit, kind="stable")
        pop, fit = pop[order], fit[order]
        history.append({
            "Generation": g, "Best_Fitness": float(fit[0]), "Mean_Fitness": float(fit.mean()),
            "Worst_Fitness": float(fit[-1]), "Std_Fitness": float(fit.std()),
            "N_Selected_Best": int(pop[0].sum()),
            "Mean_N_Selected": float(pop.sum(axis=1).mean()),
            "N_Unique": int(len({mask_to_str(i) for i in pop})),
        })
        for r, (ind, f) in enumerate(zip(pop, fit)):
            pop_log.append({"Generation": g, "Rank": r + 1, "Chromosome": mask_to_str(ind),
                            "Fitness": float(f), "N_Selected": int(ind.sum())})
        # Generasi terakhir hanya dicatat, tidak dibuat keturunan lagi
        if g == generations:
            break

        probs = selection_probabilities(fit, selection, roulette_scaling)
        f_avg = float(fit.mean())
        # Elitism: kromosom terbaik disalin langsung ke generasi berikutnya
        new_pop = [pop[e].copy() for e in range(min(elitism, pop_size))]
        pair = 0
        while len(new_pop) < pop_size:
            pair += 1
            i1 = select_index(fit, rng, selection, tournament_size, probs)
            i2 = select_index(fit, rng, selection, tournament_size, probs)
            p1, p2 = pop[i1], pop[i2]
            # Pada hybrid, Pc dan Pm berubah mengikuti generasi (SAGA Pers. 10-11)
            if adaptive:
                better = min(fit[i1], fit[i2]) < f_avg
                frac = g / max(generations, 1)
                pc_g = adaptive["pc_max"] - (adaptive["pc_max"] - adaptive["pc_min"]) * frac if better else adaptive["pc_max"]
                pm_g = adaptive["pm_min"] + (adaptive["pm_max"] - adaptive["pm_min"]) * frac if better else adaptive["pm_min"]
            else:
                pc_g, pm_g = pc, pm
            # Crossover terjadi jika bilangan acak u lebih kecil dari Pc
            u = float(rng.random())
            if u < pc_g:
                c1, c2, info = crossover(p1, p2, crossover_type, rng)
            else:
                c1, c2, info = p1.copy(), p2.copy(), "tidak terjadi crossover"
            # Mutasi kedua anak
            m1, bits1 = mutate(c1, pm_g, rng)
            m2, bits2 = mutate(c2, pm_g, rng)
            for child_before, child_after, bits in ((c1, m1, bits1), (c2, m2, bits2)):
                if len(new_pop) >= pop_size:
                    break
                new_pop.append(child_after)
                # Rincian operasi hanya dicatat untuk generasi awal agar log tidak terlalu besar
                if g < detail_generations:
                    ops_log.append({
                        "Generation": g, "Pair": pair,
                        "Parent1_Rank": i1 + 1, "Parent1": mask_to_str(p1), "Parent1_Fitness": float(fit[i1]),
                        "Parent2_Rank": i2 + 1, "Parent2": mask_to_str(p2), "Parent2_Fitness": float(fit[i2]),
                        "Pc": pc_g, "U_Crossover": u, "Crossover": info,
                        "Child_Before_Mutation": mask_to_str(child_before),
                        "Pm": pm_g, "Mutated_Bits": ",".join(map(str, bits)) or "-",
                        "Child_After_Mutation": mask_to_str(child_after),
                    })
        # Generasi baru menggantikan populasi lama, lalu fitness-nya dihitung
        pop = np.asarray(new_pop, dtype=int)
        fit = np.array([fitness(ind) for ind in pop])

    best_i = int(np.argmin(fit))
    return {
        "best_mask": pop[best_i].copy(), "best_fitness": float(fit[best_i]),
        "history": pd.DataFrame(history), "population_log": pd.DataFrame(pop_log),
        "operations_log": pd.DataFrame(ops_log),
    }
