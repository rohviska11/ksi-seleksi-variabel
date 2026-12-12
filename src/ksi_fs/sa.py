"""Simulated Annealing untuk seleksi fitur biner.

Alur mengikuti GRAS Algoritma 2: solusi awal acak, neighbor dibentuk dengan membalik
satu bit, solusi lebih buruk diterima dengan peluang exp(-delta/T), best solution dicatat,
lalu temperatur diturunkan.

Cooling schedule (k = 1, 2, ..., max_iter):
    geometric   : T_k = T0 * r^k                     (GRAS/SAGA, r = 0.93)
    linear      : T_k = T0 - k (T0 - Tmin) / max_iter
    logarithmic : T_k = T0 / ln(k + e)
Semua dibatasi bawah oleh Tmin efektif = min(Tmin, 0.01 * T0).

T0:
    "paper"      : T0 = 2 * p (GRAS dan SAGA)
    "calibrated" : T0 = -mean(delta+) / ln(p0), delta+ dari beberapa neighbor solusi awal (rancangan)

Aturan penerimaan:
    boltzmann : P = exp(-delta / T)                             (GRAS Pers. 19)
    saga      : P = exp(-(k / T) * delta / f_current)           (SAGA Pers. 9 untuk minimisasi;
                delta / f_current adalah pemburukan relatif)
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .fitness import ensure_nonempty, mask_to_str


def temperature(schedule: str, k: int, T0: float, Tmin: float, rate: float, max_iter: int) -> float:
    """Suhu pada iterasi ke-k menurut pola pendinginan yang dipilih, dibatasi bawah oleh Tmin."""
    if schedule == "geometric":
        t = T0 * rate ** k
    elif schedule == "linear":
        t = T0 - k * (T0 - Tmin) / max_iter
    elif schedule == "logarithmic":
        t = T0 / math.log(k + math.e)
    else:
        raise ValueError(f"Schedule tidak dikenal: {schedule}")
    return max(float(t), Tmin)


def acceptance_probability(delta: float, T: float, f_current: float, k: int, mode: str) -> float:
    """Peluang menerima solusi tetangga; tetangga yang lebih baik (delta <= 0) selalu diterima."""
    if delta <= 0:
        return 1.0
    if mode == "boltzmann":
        return float(math.exp(-delta / T))
    if mode == "saga":
        return float(math.exp(-(k / T) * (delta / max(f_current, 1e-12))))
    raise ValueError(f"Aturan penerimaan tidak dikenal: {mode}")


def calibrate_T0(fitness, x0, rng, n_probes: int = 10, p0: float = 0.5) -> tuple[float, list]:
    """T0 sehingga pemburukan rata-rata dari beberapa neighbor diterima dengan peluang p0.

    Ini rancangan sendiri (bukan dari paper): T0 = -mean(delta+) / ln(p0).
    """
    f0 = fitness(x0)
    deltas = []
    # Bangkitkan beberapa tetangga dari solusi awal dan catat kenaikan fitness-nya
    for _ in range(n_probes):
        nb = x0.copy()
        j = rng.integers(0, len(nb))
        nb[j] = 1 - nb[j]
        nb = ensure_nonempty(nb, rng)
        d = fitness(nb) - f0
        if d > 0:
            deltas.append(d)
    # Jika tidak ada tetangga yang lebih buruk, kenaikan 0,01 dipakai sebagai nilai cadangan
    mean_d = float(np.mean(deltas)) if deltas else 0.01
    return -mean_d / math.log(p0), deltas


def run_sa(fitness, n_vars: int, schedule: str = "geometric", T0="paper", T0_factor: float = 2.0,
           Tmin: float = 1e-3, cooling_rate: float = 0.93, max_iter: int = 50,
           acceptance: str = "boltzmann", seed: int = 42, x0=None, var_names=None,
           calib_probes: int = 10, calib_p0: float = 0.5) -> dict:
    """Menjalankan SA satu kali dan mengembalikan solusi terbaik beserta log setiap iterasi."""
    rng = np.random.default_rng(seed)
    var_names = var_names or [f"x{i}" for i in range(n_vars)]
    # Solusi awal acak, atau x0 dari luar (misalnya pada tahap SA di hybrid)
    current = ensure_nonempty(rng.integers(0, 2, n_vars) if x0 is None else x0, rng)
    init_mask = current.copy()
    f_cur = fitness(current)
    init_fit = f_cur

    # Suhu awal: 2p (paper), hasil kalibrasi, atau angka yang diberikan langsung
    if T0 == "paper":
        T0_val = T0_factor * n_vars
    elif T0 == "calibrated":
        T0_val, _ = calibrate_T0(fitness, current.copy(), rng, calib_probes, calib_p0)
    else:
        T0_val = float(T0)
    # Batas bawah temperatur tidak boleh lebih dari 1% T0 (penting jika T0 terkalibrasi kecil)
    Tmin = min(Tmin, 0.01 * T0_val)

    # Simpan solusi terbaik dan catat kondisi awal sebagai iterasi 0
    best, f_best = current.copy(), f_cur
    rows = [{
        "Iteration": 0, "Temperature": T0_val, "Flipped_Var": None,
        "Current_Mask": mask_to_str(current), "Neighbor_Mask": None,
        "Current_Fitness": f_cur, "Neighbor_Fitness": None, "Delta": None,
        "Accept_Prob": None, "Random_U": None, "Accepted": None,
        "New_Current_Fitness": f_cur, "Best_Fitness": f_best,
        "N_Selected_Current": int(current.sum()), "N_Selected_Best": int(best.sum()),
    }]

    # Loop utama SA
    for k in range(1, max_iter + 1):
        T = temperature(schedule, k, T0_val, Tmin, cooling_rate, max_iter)
        # Bentuk tetangga dengan membalik satu bit yang dipilih acak
        neighbor = current.copy()
        j = int(rng.integers(0, n_vars))
        neighbor[j] = 1 - neighbor[j]
        neighbor = ensure_nonempty(neighbor, rng)
        f_nb = fitness(neighbor)
        delta = f_nb - f_cur
        # Tetangga lebih baik langsung diterima; yang lebih buruk diterima jika u < peluang penerimaan
        p_acc = acceptance_probability(delta, T, f_cur, k, acceptance)
        u = float(rng.random())
        accepted = bool(delta <= 0 or u < p_acc)
        f_before = f_cur
        cur_before = mask_to_str(current)
        if accepted:
            current, f_cur = neighbor, f_nb
        # Perbarui solusi terbaik jika solusi saat ini lebih baik
        if f_cur < f_best:
            best, f_best = current.copy(), f_cur
        rows.append({
            "Iteration": k, "Temperature": T, "Flipped_Var": var_names[j],
            "Current_Mask": cur_before, "Neighbor_Mask": mask_to_str(neighbor),
            "Current_Fitness": f_before, "Neighbor_Fitness": f_nb, "Delta": delta,
            "Accept_Prob": p_acc, "Random_U": u, "Accepted": accepted,
            "New_Current_Fitness": f_cur, "Best_Fitness": f_best,
            "N_Selected_Current": int(current.sum()), "N_Selected_Best": int(best.sum()),
        })

    # Proporsi langkah memburuk yang diterima menunjukkan apakah suhu terlalu tinggi
    log = pd.DataFrame(rows)
    return {
        "best_mask": best, "best_fitness": float(f_best), "log": log,
        "T0": T0_val, "init_mask": init_mask, "init_fitness": float(init_fit),
        "acceptance_rate_worse": float(log.loc[log["Delta"] > 0, "Accepted"].mean())
        if (log["Delta"] > 0).any() else float("nan"),
    }
