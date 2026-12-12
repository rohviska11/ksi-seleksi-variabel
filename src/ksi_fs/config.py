"""Konfigurasi terpusat eksperimen seleksi fitur RF, SA, GA, dan hybrid SA-GA.

Setiap parameter diberi keterangan sumbernya pada PARAM_SOURCES:
- "GRAS Tabel 6"  : Hendro dkk. (2026), Results in Engineering 30, 109989.
- "GRAS Bagian 3.3/4.2" : teks metodologi GRAS.
- "SAGA Tabel 2"  : Marjit dkk. (2023), Computers in Biology and Medicine 158, 106854.
- "Rancangan"     : keputusan rancangan eksperimen penelitian ini (bukan dari paper).

Cara pakai:
    from ksi_fs.config import get_config
    cfg = get_config("full")                 # eksperimen utama
    cfg = get_config("smoke")                # uji cepat parameter kecil
    cfg = get_config("full", overrides={"SA": {"max_iter": 30}})
"""
from __future__ import annotations

import copy
from pathlib import Path

# ------------------------------------------------------------------
# Lokasi folder (relatif terhadap folder Final Project)
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "Dataset"
RESULTS_DIR = PROJECT_ROOT / "Results"
WEBSITE_DATA_DIR = PROJECT_ROOT / "Website_Data"

RANDOM_SEED = 42

BASE_CONFIG = {
    "seed": RANDOM_SEED,
    # Validasi: outer dan inner stratified 3-fold (GRAS Bagian 4.2)
    "CV": {"n_outer": 3, "n_inner": 3},
    # Jumlah pengulangan algoritma (seed berbeda, split outer tetap sama)
    "N_REPEATS": {1: 1, 2: 1, 3: 1, 4: 1},
    # Fitness(S) = alpha * E(S) + (1 - alpha) * |S| / p
    "FITNESS": {
        "alpha": 0.99,
        "error": "accuracy",          # "accuracy" -> E = 1 - accuracy; "balanced" -> E = 1 - balanced accuracy
        "proxy_rf": {                  # RF proxy berparameter tetap untuk menghitung E(S)
            "n_estimators": 50,       # 100 -> 50 demi waktu komputasi (keputusan 4 Des 2026)
            "max_features": "sqrt",
            "min_samples_leaf": 1,
            "class_weight": "balanced",
            "n_jobs": 2,              # 2 thread per RF x 3 inner fold paralel (lihat cv_n_jobs)
        },
        # Inner fold fitness dijalankan paralel. Benchmark D1: 1,32 s -> 0,59 s per evaluasi,
        # nilai fitness identik. Hanya soal kecepatan, bukan metodologi.
        "cv_n_jobs": 3,
        # Subsampel bertingkat outer-train khusus untuk menghitung fitness (bukan untuk RF final)
        "subsample": {1: None, 2: None, 3: 10000, 4: None},
    },
    "EFI": {
        "n_estimators": 300,
        "criterion": "gini",
        "class_weight": "balanced",
        "threshold": "median",        # "median", "mean", angka (mis. 0.05), atau "top5"
    },
    "SA": {
        "schedules": ["linear", "logarithmic", "geometric"],
        # Setiap schedule dijalankan dengan dua cara menentukan T0: paper (2p) dan terkalibrasi.
        # Dengan T0 = 2p peluang penerimaan hampir selalu ~1 sehingga ketiga schedule identik.
        "T0_modes": ["paper", "calibrated"],
        "T0": "paper",               # "paper" -> T0 = T0_factor * p; "calibrated"; atau angka
        "T0_factor": 2.0,
        "Tmin": 1e-3,
        "cooling_rate": 0.93,
        "max_iter": 50,
        "acceptance": "boltzmann",    # "boltzmann" (GRAS) atau "saga" (SAGA Pers. 9, disesuaikan ke minimisasi)
        "calib_probes": 10,
        "calib_p0": 0.5,
    },
    "GA": {
        "pop_size": 30,
        "generations": 20,
        "pc": 0.8,
        "pm": 0.2,
        "elitism": 1,
        "tournament_size": 3,
        "roulette_scaling": "inverse",   # "inverse" -> bobot 1/f; "linear" -> bobot (f_max - f + eps)
    },
    # Desain satu-faktor-satu-waktu: 5 konfigurasi unik
    "GA_SCENARIOS": [
        {"name": "GA-1P-TOUR", "crossover": "one_point", "selection": "tournament", "group": "baseline"},
        {"name": "GA-2P-TOUR", "crossover": "two_point", "selection": "tournament", "group": "crossover"},
        {"name": "GA-UNI-TOUR", "crossover": "uniform", "selection": "tournament", "group": "crossover"},
        {"name": "GA-1P-ROUL", "crossover": "one_point", "selection": "roulette", "group": "selection"},
        {"name": "GA-1P-RANK", "crossover": "one_point", "selection": "rank", "group": "selection"},
    ],
    "HYBRID": {
        "pop_size": 30,
        "generations": 50,
        "K0": 4,
        "init": "cluster",            # "cluster", "best", atau "random"
        "n_sa": 30,                   # jumlah individu yang diperbaiki SA (maks. pop_size)
        "sa_iter": 20,
        "sa_schedule": "geometric",
        "sa_cooling_rate": 0.93,
        "sa_T0": "paper",
        "sa_acceptance": "saga",
        "selection": "roulette",
        "crossover": "uniform",
        "pc_max": 0.85, "pc_min": 0.70,
        "pm_max": 0.15, "pm_min": 0.01,
        "elitism": 1,
    },
    "RF_TUNING": {
        "n_iter": 15,
        "scoring": "f1",
        "subsample": {1: None, 2: None, 3: None, 4: None},
        "param_distributions": {
            "n_estimators": [100, 200, 300],
            "criterion": ["gini", "entropy"],
            "max_depth": [None, 10, 20],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [1, 2, 4],
            "max_features": ["sqrt", "log2", 0.5],
            "class_weight": [None, "balanced"],
        },
    },
    # RF berparameter tetap untuk analisis sensitivitas (tanpa tuning, agar efek parameter
    # algoritma tidak tercampur efek tuning)
    "RF_FIXED": {"n_estimators": 200, "class_weight": "balanced", "max_features": "sqrt"},
    # Analisis sensitivitas satu-faktor-satu-waktu, hanya pada outer fold 1
    "SENSITIVITY": {
        "folds": [1],
        "SA": {   # basis: schedule geometric, nilai lain mengikuti blok SA
            "T0": ["paper", "calibrated"],
            "cooling_rate": [0.90, 0.93, 0.97],
            "max_iter": [30, 50, 100],
            "acceptance": ["boltzmann", "saga"],
        },
        "GA": {   # basis: GA-1P-TOUR
            "pop_size": [20, 30, 50],
            "generations": [10, 20, 40],
            "pc": [0.6, 0.8, 0.95],
            "pm": [0.01, 0.05, 0.2],
        },
        "HYBRID": {   # n_sa = 0 berarti GA dari populasi klaster tanpa perbaikan SA
            "n_sa": [0, 10, 30],
            "sa_iter": [10, 20],
        },
        "ALPHA": [0.90, 0.95, 0.99],   # diuji pada GA-1P-TOUR
        "RF": {   # pengaruh parameter RF pada model tanpa seleksi
            "n_estimators": [50, 100, 200, 300],
            "max_depth": [3, 5, 10, None],
            "criterion": ["gini", "entropy"],
            "class_weight": [None, "balanced"],
        },
    },
}

# Parameter kecil untuk uji coba singkat
SMOKE_OVERRIDES = {
    "FITNESS": {"proxy_rf": {"n_estimators": 20}, "subsample": {1: 600, 2: 600, 3: 600, 4: 600}},
    "EFI": {"n_estimators": 30},
    "SA": {"max_iter": 5, "calib_probes": 3},
    "GA": {"pop_size": 6, "generations": 3},
    "GA_SCENARIOS": BASE_CONFIG["GA_SCENARIOS"][:2],
    "HYBRID": {"pop_size": 6, "generations": 3, "K0": 2, "n_sa": 2, "sa_iter": 3},
    "RF_TUNING": {"n_iter": 2, "param_distributions": {"n_estimators": [20, 30]}},
    "RF_FIXED": {"n_estimators": 30},
}

# Pada mode smoke, blok SENSITIVITY diganti seluruhnya (bukan digabung)
SMOKE_SENSITIVITY = {"folds": [1], "SA": {"cooling_rate": [0.90, 0.97]}, "GA": {"pc": [0.6, 0.95]},
                     "HYBRID": {"n_sa": [0, 2]}, "ALPHA": [0.90, 0.99], "RF": {"max_depth": [3, None]}}

# Sumber setiap nilai parameter, ditampilkan di notebook
PARAM_SOURCES = {
    "CV.n_outer / CV.n_inner = 3": "GRAS Bagian 4.2",
    "FITNESS.alpha = 0.99": "GRAS Tabel 6",
    "FITNESS.error = 1 - accuracy": "GRAS Bagian 4.2 (classification error)",
    "FITNESS.proxy_rf (50 pohon, balanced)": "Rancangan (paper tidak melaporkan hyperparameter RF; "
                                              "50 pohon dipilih karena ~40% lebih cepat dari 100 pohon, "
                                              "benchmark D1 accuracy 0,9136 vs 0,9172)",
    "FITNESS.subsample D3 = 10000": "Rancangan (keterbatasan komputasi)",
    "EFI.*": "Rancangan",
    "SA.T0 = 2 x p": "GRAS Bagian 3.3; SAGA Bagian 3.3",
    "SA.cooling_rate = 0.93": "GRAS Tabel 6; SAGA Tabel 2",
    "SA.max_iter = 50": "Rancangan (GRAS: 50 iterasi SA di dalam GRAS, bukan SA standalone)",
    "SA.schedules linear & logarithmic": "Rancangan (paper hanya geometric)",
    "SA.Tmin": "Rancangan",
    "SA.T0 calibrated (T0 = -mean(delta+)/ln 0.5)": "Rancangan (pembanding setting paper)",
    "GA.pop_size = 30, generations = 20, pm = 0.2": "GRAS Tabel 6",
    "GA.pc = 0.8, elitism = 1, tournament_size = 3": "Rancangan (tidak dilaporkan GRAS)",
    "GA operator crossover & selection": "Rancangan (tidak dilaporkan GRAS)",
    "HYBRID.pop_size = 30, generations = 50, K0 = 4": "SAGA Tabel 2",
    "HYBRID.sa_cooling_rate = 0.93": "SAGA Tabel 2",
    "HYBRID.selection roulette, crossover uniform": "SAGA Bagian 4.4",
    "HYBRID.pc 0.85 -> 0.70, pm 0.01 -> 0.15 (adaptif)": "SAGA Tabel 2, Pers. 10-11",
    "HYBRID.sa_acceptance = saga": "SAGA Pers. 9 (disesuaikan ke minimisasi)",
    "HYBRID.sa_iter = 20 (SAGA: 100)": "Rancangan (keterbatasan komputasi)",
    "HYBRID.init = cluster (KMeans, versi sederhana)": "Rancangan, terinspirasi SAGA Bagian 4.2",
    "HYBRID tanpa MICC & tanpa komponen MI": "Rancangan (MICC untuk data microarray)",
    "HYBRID.elitism = 1": "Rancangan",
    "RF_TUNING.*": "Rancangan",
}


def _deep_update(base: dict, upd: dict) -> dict:
    """Menggabungkan dictionary bertingkat: nilai di upd menimpa nilai di base."""
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = copy.deepcopy(v)
    return base


def get_config(mode: str = "full", overrides: dict | None = None) -> dict:
    """Mengembalikan salinan konfigurasi. mode = "full" atau "smoke"."""
    cfg = copy.deepcopy(BASE_CONFIG)
    if mode == "smoke":
        _deep_update(cfg, SMOKE_OVERRIDES)
        cfg["SENSITIVITY"] = copy.deepcopy(SMOKE_SENSITIVITY)
    elif mode != "full":
        raise ValueError("mode harus 'full' atau 'smoke'")
    if overrides:
        _deep_update(cfg, overrides)
    cfg["mode"] = mode
    return cfg
