"""Fungsi fitness wrapper yang dipakai bersama oleh SA, GA, dan hybrid SA-GA.

    Fitness(S) = alpha * E(S) + (1 - alpha) * |S| / p        (diminimumkan)

E(S) : classification error RF proxy dari inner stratified K-fold pada outer-train
       (preprocessing di-fit ulang di setiap inner fold).
|S|  : jumlah variabel asli yang dipilih.
p    : jumlah seluruh variabel asli.

Nilai fitness disimpan di cache sehingga kromosom yang sama tidak dihitung dua kali.
Cache dibuat baru untuk setiap run metode agar waktu seleksi antar-metode tetap adil.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from .preprocessing import build_pipeline


def mask_to_str(mask) -> str:
    """Mengubah kromosom 0/1 menjadi teks, misalnya [1, 0, 1] menjadi '101'."""
    return "".join(str(int(b)) for b in mask)


class FitnessEvaluator:
    """Menghitung fitness sebuah kromosom dan menyimpan hasilnya di cache."""
    def __init__(self, X: pd.DataFrame, y: pd.Series, var_types: dict, alpha: float = 0.99,
                 error: str = "accuracy", proxy_rf: dict | None = None, n_inner: int = 3,
                 seed: int = 42, subsample: int | None = None, cv_n_jobs: int = 1):
        self.cv_n_jobs = cv_n_jobs
        # Untuk data besar (D3), fitness dihitung pada subsampel stratified agar lebih cepat
        if subsample and len(X) > subsample:
            X, _, y, _ = train_test_split(X, y, train_size=subsample, stratify=y, random_state=seed)
        self.X = X.reset_index(drop=True)
        self.y = pd.Series(np.asarray(y)).reset_index(drop=True)
        self.var_types = var_types
        self.variables = list(X.columns)
        self.p = len(self.variables)
        self.alpha = alpha
        self.error = error
        self.proxy_rf = dict(proxy_rf or {})
        self.seed = seed
        # Pembagian inner fold dibuat tetap agar semua kromosom dinilai pada fold yang sama
        self.cv = StratifiedKFold(n_splits=n_inner, shuffle=True, random_state=seed)
        self.scoring = {"accuracy": "accuracy", "balanced": "balanced_accuracy"}[error]
        # Cache dan penghitung jumlah evaluasi
        self.cache: dict[str, dict] = {}
        self.n_calls = 0
        self.n_evals = 0
        self.eval_time = 0.0

    # ------------------------------------------------------------------
    def _evaluate(self, mask) -> dict:
        """Menghitung error inner CV dan fitness untuk satu kromosom (tanpa cache)."""
        idx = np.flatnonzero(mask)
        n_sel = len(idx)
        # Kromosom kosong diberi error maksimum
        if n_sel == 0:
            err, fold_scores = 1.0, []
        else:
            selected = [self.variables[i] for i in idx]
            pipe = build_pipeline(selected, self.var_types, self.proxy_rf, seed=self.seed)
            t0 = time.perf_counter()
            # Pipeline (preprocessing + RF proxy) dinilai dengan inner stratified CV
            fold_scores = cross_val_score(pipe, self.X, self.y, cv=self.cv,
                                          scoring=self.scoring, n_jobs=self.cv_n_jobs)
            self.eval_time += time.perf_counter() - t0
            self.n_evals += 1
            err = 1.0 - float(np.mean(fold_scores))
        # Fitness = alpha * E(S) + (1 - alpha) * |S| / p
        term_error = self.alpha * err
        term_size = (1 - self.alpha) * n_sel / self.p
        return {
            "mask": mask_to_str(mask), "n_selected": n_sel, "p": self.p, "alpha": self.alpha,
            "inner_scores": [float(s) for s in fold_scores], "error": err,
            "term_error": term_error, "term_size": term_size,
            "fitness": term_error + term_size,
        }

    def details(self, mask) -> dict:
        """Rincian fitness sebuah kromosom; hasil diambil dari cache jika sudah pernah dihitung."""
        key = mask_to_str(mask)
        if key not in self.cache:
            self.cache[key] = self._evaluate(np.asarray(mask, dtype=int))
        return self.cache[key]

    def __call__(self, mask) -> float:
        """Nilai fitness saja, dipakai oleh SA, GA, dan hybrid."""
        self.n_calls += 1
        return self.details(mask)["fitness"]

    def stats(self) -> dict:
        """Ringkasan jumlah pemanggilan, evaluasi yang benar-benar dihitung, dan waktu evaluasi."""
        return {"n_calls": self.n_calls, "n_evals": self.n_evals,
                "cache_hits": self.n_calls - self.n_evals,
                "eval_time_sec": round(self.eval_time, 3),
                "sec_per_eval": round(self.eval_time / max(self.n_evals, 1), 4),
                "n_rows_fitness": len(self.X)}

    def manual_example(self, mask) -> pd.DataFrame:
        """Tabel langkah perhitungan fitness satu solusi (untuk laporan)."""
        d = self.details(mask)
        sel = [v for v, b in zip(self.variables, mask) if b]
        rows = [
            ("Kromosom", d["mask"]),
            ("Variabel terpilih", ", ".join(sel)),
            ("|S| (jumlah variabel terpilih)", d["n_selected"]),
            ("p (jumlah seluruh variabel)", d["p"]),
            (f"Skor {self.scoring} tiap inner fold", ", ".join(f"{s:.4f}" for s in d["inner_scores"])),
            (f"Rata-rata {self.scoring}", f"{1 - d['error']:.6f}"),
            ("E(S) = 1 - rata-rata skor", f"{d['error']:.6f}"),
            ("alpha", d["alpha"]),
            ("alpha x E(S)", f"{self.alpha} x {d['error']:.6f} = {d['term_error']:.6f}"),
            ("(1 - alpha) x |S|/p", f"{1 - self.alpha:.2f} x {d['n_selected']}/{d['p']} = {d['term_size']:.6f}"),
            ("Fitness", f"{d['term_error']:.6f} + {d['term_size']:.6f} = {d['fitness']:.6f}"),
        ]
        return pd.DataFrame(rows, columns=["Komponen", "Nilai"])


def ensure_nonempty(mask, rng):
    """Jika kromosom tidak memilih variabel apa pun, satu bit acak diubah menjadi 1."""
    mask = np.asarray(mask, dtype=int).copy()
    if mask.sum() == 0:
        mask[rng.integers(0, len(mask))] = 1
    return mask
