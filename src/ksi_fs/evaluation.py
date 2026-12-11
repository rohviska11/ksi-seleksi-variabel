"""Nested cross-validation, tuning RF, evaluasi, dan penyimpanan otomatis.

Skema per dataset:
    outer stratified K-fold (split disimpan di Results/Dataset_k/splits.json, dipakai semua metode)
      -> seleksi variabel hanya pada outer-train (fitness memakai inner CV)
      -> tuning RF (RandomizedSearchCV, inner CV, preprocessing di dalam pipeline)
      -> evaluasi sekali pada outer-test

Setiap kombinasi metode x repeat x fold disimpan ke file JSON begitu selesai. Jika kernel
berhenti, menjalankan ulang sel yang sama akan melewati fold yang sudah tersimpan.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from .config import RESULTS_DIR
from .fitness import FitnessEvaluator, mask_to_str
from .ga import run_ga
from .hybrid import run_hybrid
from .preprocessing import build_pipeline, encoded_to_original
from .sa import run_sa

METRICS = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC", "PR_AUC"]


# ----------------------------------------------------------------------
# Split dan metrik
# ----------------------------------------------------------------------
def make_outer_splits(y, n_outer: int, seed: int, path: Path | None = None):
    """Membuat atau membaca ulang pembagian outer stratified K-fold agar semua metode memakai fold yang sama."""
    if path is not None and Path(path).exists():
        saved = json.loads(Path(path).read_text())
        if saved["n_obs"] == len(y) and saved["n_outer"] == n_outer and saved["seed"] == seed:
            return [(np.array(f["train"]), np.array(f["test"])) for f in saved["folds"]]
    skf = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=seed)
    splits = list(skf.split(np.zeros(len(y)), y))
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            "n_obs": len(y), "n_outer": n_outer, "seed": seed,
            "folds": [{"train": tr.tolist(), "test": te.tolist()} for tr, te in splits]}))
    return splits


def compute_metrics(y_true, y_pred, y_prob) -> dict:
    """Menghitung enam metrik evaluasi dan isi confusion matrix pada data uji."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    return {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, zero_division=0),
        "Recall": recall_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, y_prob),
        "PR_AUC": average_precision_score(y_true, y_prob),
        "TN": int(cm[0, 0]), "FP": int(cm[0, 1]), "FN": int(cm[1, 0]), "TP": int(cm[1, 1]),
    }


# ----------------------------------------------------------------------
# Tuning RF dan EFI
# ----------------------------------------------------------------------
def tune_rf(X_tr, y_tr, selected_vars, var_types, tuning_cfg: dict, n_inner: int, seed: int,
            subsample: int | None = None):
    """RandomizedSearchCV pada pipeline (preprocessing + RF). Kandidat parameter sama untuk
    semua metode karena random_state sama."""
    Xs, ys = X_tr, y_tr
    if subsample and len(X_tr) > subsample:
        Xs, _, ys, _ = train_test_split(X_tr, y_tr, train_size=subsample, stratify=y_tr, random_state=seed)
    pipe = build_pipeline(selected_vars, var_types, {"n_jobs": -1}, seed=seed)
    # Nama parameter diberi awalan rf__ karena RF berada di dalam pipeline
    dist = {f"rf__{k}": v for k, v in tuning_cfg["param_distributions"].items()}
    search = RandomizedSearchCV(pipe, dist, n_iter=tuning_cfg["n_iter"], scoring=tuning_cfg["scoring"],
                                cv=StratifiedKFold(n_inner, shuffle=True, random_state=seed),
                                random_state=seed, n_jobs=1, refit=False)
    search.fit(Xs, ys)
    best = {k.replace("rf__", ""): v for k, v in search.best_params_.items()}
    final = build_pipeline(selected_vars, var_types, {**best, "n_jobs": -1}, seed=seed)
    final.fit(X_tr, y_tr)     # RF final selalu dilatih pada seluruh outer-train
    cv_table = pd.DataFrame(search.cv_results_)[["params", "mean_test_score", "std_test_score", "rank_test_score"]]
    return final, best, float(search.best_score_), cv_table


def efi_importance(X_tr, y_tr, var_types, efi_cfg: dict, seed: int):
    """Feature importance RF (mean decrease impurity) dijumlahkan per variabel asli."""
    variables = list(X_tr.columns)
    pipe = build_pipeline(variables, var_types, {
        "n_estimators": efi_cfg["n_estimators"], "criterion": efi_cfg["criterion"],
        "class_weight": efi_cfg["class_weight"], "n_jobs": -1}, seed=seed)
    pipe.fit(X_tr, y_tr)
    enc_names = pipe.named_steps["prep"].get_feature_names_out()
    imp = pipe.named_steps["rf"].feature_importances_
    enc_df = pd.DataFrame({"Encoded_Feature": enc_names,
                           "Variable": encoded_to_original(enc_names, variables), "Importance": imp})
    var_imp = enc_df.groupby("Variable")["Importance"].sum().reindex(variables).fillna(0.0)
    return var_imp.sort_values(ascending=False), enc_df


def efi_threshold_mask(var_imp: pd.Series, variables, threshold):
    """Membentuk kromosom EFI: variabel dengan importance di atas ambang diberi bit 1."""
    if threshold == "median":
        thr = float(var_imp.median())
    elif threshold == "mean":
        thr = float(var_imp.mean())
    elif isinstance(threshold, str) and threshold.startswith("top"):
        k = int(threshold[3:])
        thr = float(var_imp.sort_values(ascending=False).iloc[k - 1])
    else:
        thr = float(threshold)
    mask = np.array([int(var_imp[v] >= thr) for v in variables])
    if mask.sum() == 0:
        mask[variables.index(var_imp.idxmax())] = 1
    return mask, thr


# ----------------------------------------------------------------------
# Runner per dataset
# ----------------------------------------------------------------------
def _jsonable(o):
    """Mengubah tipe numpy agar dapat disimpan ke JSON."""
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


class ExperimentRunner:
    """Menjalankan metode seleksi pada seluruh outer fold satu dataset dan menyimpan hasilnya."""

    def __init__(self, X, y, meta, cfg, results_root: Path | None = None, tag: str = "main"):
        self.X, self.y, self.meta, self.cfg = X, y, meta, cfg
        self.ds = meta["id"]
        self.variables = list(X.columns)
        root = Path(results_root or RESULTS_DIR) / f"Dataset_{self.ds}"
        self.root = root / tag if tag != "main" else root
        self.runs_dir = self.root / "runs"
        self.logs_dir = self.root / "logs"
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.splits = make_outer_splits(y, cfg["CV"]["n_outer"], cfg["seed"],
                                        Path(results_root or RESULTS_DIR) / f"Dataset_{self.ds}" / "splits.json")

    # -- fitness evaluator baru untuk setiap run (cache tidak dibagi antar-metode)
    def make_fitness(self, X_tr, y_tr, seed, alpha=None, error=None):
        """Membuat evaluator fitness baru untuk satu run (cache tidak dibagi antarmetode)."""
        fc = self.cfg["FITNESS"]
        return FitnessEvaluator(X_tr, y_tr, self.meta["var_types"],
                                alpha=fc["alpha"] if alpha is None else alpha,
                                error=error or fc["error"], proxy_rf=fc["proxy_rf"],
                                n_inner=self.cfg["CV"]["n_inner"], seed=seed,
                                subsample=fc["subsample"].get(self.ds),
                                cv_n_jobs=fc.get("cv_n_jobs", 1))

    def select(self, kind: str, params: dict, X_tr, y_tr, seed: int):
        """Menjalankan satu metode seleksi; mengembalikan mask, info, dan dict log."""
        p = len(self.variables)
        info, logs = {}, {}
        # RF tanpa seleksi: semua bit bernilai 1
        if kind == "none":
            return np.ones(p, dtype=int), info, logs
        # EFI memilih variabel dari importance, tanpa fungsi fitness
        if kind == "efi":
            efi = {**self.cfg["EFI"], **params}
            var_imp, enc_df = efi_importance(X_tr, y_tr, self.meta["var_types"], efi, seed)
            mask, thr = efi_threshold_mask(var_imp, self.variables, efi["threshold"])
            info["threshold_value"] = thr
            logs["importance"] = var_imp.rename("Importance").rename_axis("Variable").reset_index()
            logs["importance_encoded"] = enc_df
            return mask, info, logs
        # Metode wrapper memakai fitness yang dihitung dari data latih fold luar
        fit = self.make_fitness(X_tr, y_tr, seed, params.get("alpha"), params.get("error"))
        if kind == "sa":
            sa = {**self.cfg["SA"], **params}
            res = run_sa(fit, p, schedule=sa["schedule"], T0=sa["T0"], T0_factor=sa["T0_factor"],
                         Tmin=sa["Tmin"], cooling_rate=sa["cooling_rate"], max_iter=sa["max_iter"],
                         acceptance=sa["acceptance"], seed=seed, var_names=self.variables,
                         calib_probes=sa["calib_probes"], calib_p0=sa["calib_p0"])
            info.update(T0=res["T0"], init_fitness=res["init_fitness"],
                        acceptance_rate_worse=res["acceptance_rate_worse"])
            logs["sa_log"] = res["log"]
        elif kind == "ga":
            ga = {**self.cfg["GA"], **params}
            res = run_ga(fit, p, pop_size=ga["pop_size"], generations=ga["generations"], pc=ga["pc"],
                         pm=ga["pm"], elitism=ga["elitism"], selection=ga["selection"],
                         crossover_type=ga["crossover"], tournament_size=ga["tournament_size"],
                         roulette_scaling=ga["roulette_scaling"], seed=seed)
            logs.update(history=res["history"], population_log=res["population_log"],
                        operations_log=res["operations_log"])
        elif kind == "hybrid":
            hy = {**self.cfg["HYBRID"], **params}
            res = run_hybrid(fit, p, hy, seed=seed, var_names=self.variables)
            info.update(best_pool=res["best_pool"], best_before_ga=res["best_before_ga"])
            logs.update(pool=res["pool"], sa_stage=res["sa_stage"], sa_log=res["sa_log"],
                        history=res["history"], population_log=res["population_log"],
                        operations_log=res["operations_log"])
        else:
            raise ValueError(kind)
        info["best_fitness"] = res["best_fitness"]
        info["best_fitness_detail"] = fit.details(res["best_mask"])
        info["fitness_stats"] = fit.stats()
        return res["best_mask"], info, logs

    def run_method(self, method: str, kind: str, params: dict | None = None, folds=None,
                   repeats=None, force: bool = False, tune: bool = True, verbose: bool = True,
                   reuse_from: tuple | None = None) -> pd.DataFrame:
        """reuse_from = (runner_lain, nama_metode): hasil seleksi diambil dari run lain yang
        identik (seed, fold, parameter sama), sehingga hanya tahap evaluasi RF yang dijalankan."""
        self._reuse = reuse_from
        params = dict(params or {})
        n_rep = repeats if repeats is not None else self.cfg["N_REPEATS"].get(self.ds, 1)
        folds = folds or list(range(1, len(self.splits) + 1))
        rows = []
        for rep in range(1, n_rep + 1):
            for f in folds:
                out = self.runs_dir / method / f"rep{rep}_fold{f}.json"
                # Fold yang sudah tersimpan dibaca dari file, tidak dihitung ulang
                if out.exists() and not force:
                    rows.append(json.loads(out.read_text()))
                    if verbose:
                        print(f"[{method}] rep {rep} fold {f}: memakai hasil tersimpan")
                    continue
                rows.append(self._run_one(method, kind, params, rep, f, out, tune, verbose))
        return pd.DataFrame(rows)

    def _run_one(self, method, kind, params, rep, f, out, tune, verbose):
        """Menjalankan seleksi, pelatihan RF, dan evaluasi untuk satu fold, lalu menyimpan hasilnya."""
        tr, te = self.splits[f - 1]
        X_tr, X_te = self.X.iloc[tr], self.X.iloc[te]
        y_tr, y_te = self.y.iloc[tr], self.y.iloc[te]
        # Seed berbeda untuk setiap fold dan pengulangan
        seed = self.cfg["seed"] + 100 * (rep - 1) + f
        t_start = time.perf_counter()
        reuse = getattr(self, "_reuse", None)
        src = reuse[0].runs_dir / reuse[1] / f"rep{rep}_fold{f}.json" if reuse else None
        # Jika ada run identik, hasil seleksinya dipakai ulang
        if src is not None and src.exists():
            prev = json.loads(src.read_text())
            if prev["Seed"] != seed:
                raise ValueError(f"Seed berbeda dengan {src}, hasil seleksi tidak bisa dipakai ulang")
            mask = np.array([int(b) for b in prev["Selected_Mask"]])
            keep = ("best_fitness", "best_fitness_detail", "fitness_stats", "T0", "init_fitness",
                    "acceptance_rate_worse", "best_pool", "best_before_ga", "threshold_value")
            info = {k: prev[k] for k in keep if k in prev}
            info["Selection_Reused_From"] = reuse[1]
            logs = {}
            for p in (reuse[0].logs_dir / reuse[1]).glob(f"rep{rep}_fold{f}_*.csv"):
                name = p.stem.split(f"rep{rep}_fold{f}_", 1)[1]
                if name != "rf_tuning":
                    logs[name] = read_log(p)
            sel_time = float(prev["Selection_Time_sec"])
        else:
            mask, info, logs = self.select(kind, params, X_tr, y_tr, seed)
            sel_time = time.perf_counter() - t_start
        selected = [v for v, b in zip(self.variables, mask) if b]

        row = {"Dataset": self.ds, "Method": method, "Kind": kind, "Repeat": rep, "Fold": f,
               "Seed": seed, "Params": json.dumps(params, default=_jsonable),
               "N_Features": len(selected), "P_Total": len(self.variables),
               "Selected_Mask": mask_to_str(mask), "Selected_Features": selected,
               "Selection_Time_sec": sel_time}
        row.update({k: v for k, v in info.items()})
        # Latih RF akhir pada variabel terpilih: dituning, atau berparameter tetap untuk analisis sensitivitas
        if tune:
            t1 = time.perf_counter()
            if tune == "fixed":
                # RF berparameter tetap (analisis sensitivitas), bisa ditimpa lewat params["rf_params"]
                best = {**self.cfg["RF_FIXED"], **params.get("rf_params", {})}
                model = build_pipeline(selected, self.meta["var_types"], {**best, "n_jobs": -1}, seed=seed)
                model.fit(X_tr, y_tr)
                best_cv = None
            else:
                model, best, best_cv, cv_table = tune_rf(
                    X_tr, y_tr, selected, self.meta["var_types"], self.cfg["RF_TUNING"],
                    self.cfg["CV"]["n_inner"], seed, self.cfg["RF_TUNING"]["subsample"].get(self.ds))
                logs["rf_tuning"] = cv_table
            row["Tuning_Time_sec"] = time.perf_counter() - t1
            # Evaluasi satu kali pada data uji fold luar dengan ambang 0,5
            prob = model.predict_proba(X_te)[:, 1]
            pred = (prob >= 0.5).astype(int)
            row.update(compute_metrics(y_te, pred, prob))
            row.update({"Best_RF_Params": best, "Best_Inner_CV_F1": best_cv, "RF_Mode": str(tune)})
        row["Total_Time_sec"] = time.perf_counter() - t_start

        # simpan log CSV dan hasil JSON
        log_dir = self.logs_dir / method
        log_dir.mkdir(parents=True, exist_ok=True)
        for name, df in logs.items():
            if isinstance(df, pd.DataFrame) and len(df):
                df.to_csv(log_dir / f"rep{rep}_fold{f}_{name}.csv", index=False)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(row, default=_jsonable, indent=1))
        if verbose:
            msg = f"[{method}] rep {rep} fold {f}: {len(selected)}/{len(self.variables)} variabel, " \
                  f"seleksi {sel_time:.1f}s"
            if tune:
                msg += f", F1 test {row['F1']:.4f}, PR-AUC {row['PR_AUC']:.4f}"
            print(msg)
        return row

    def load_log(self, method: str, name: str, rep: int = 1, fold: int = 1) -> pd.DataFrame:
        """Membaca satu file log hasil run."""
        return read_log(self.logs_dir / method / f"rep{rep}_fold{fold}_{name}.csv")

    def collect(self) -> pd.DataFrame:
        """Menggabungkan hasil semua metode dan fold yang sudah tersimpan."""
        rows = [json.loads(p.read_text()) for p in sorted(self.runs_dir.glob("*/*.json"))]
        return pd.DataFrame(rows)


def sensitivity_scenarios(cfg: dict) -> list[dict]:
    """Daftar skenario sensitivitas satu-faktor-satu-waktu dari cfg["SENSITIVITY"].

    Setiap skenario: dict(method, kind, algo, factor, value, params).
    Nilai yang sama dengan konfigurasi basis memakai satu run bersama ("SENS-<algo>-base"),
    sehingga basis hanya dihitung sekali; run_method membaca hasilnya dari file pada panggilan berikutnya.
    """
    sens = cfg["SENSITIVITY"]
    base_ga = next(s for s in cfg["GA_SCENARIOS"] if s["group"] == "baseline")
    ga_base = {"crossover": base_ga["crossover"], "selection": base_ga["selection"]}
    rf_base = {"n_estimators": 100, "max_depth": None, "criterion": "gini", "class_weight": None,
               **cfg["RF_FIXED"]}
    # Run utama yang seleksinya identik dengan basis sensitivitas (seed dan parameter sama),
    # sehingga hasil seleksinya cukup diambil dari run utama.
    main_ga = f"RF-{base_ga['name']}"
    main_sa = "RF-SA-geometric-paper" if cfg["SA"]["T0"] == "paper" else None
    blocks = [
        ("SA", "sa", "SA", {"schedule": "geometric"}, cfg["SA"], sens.get("SA", {}), main_sa),
        ("GA", "ga", "GA", ga_base, cfg["GA"], sens.get("GA", {}), main_ga),
        ("HY", "hybrid", "SA-GA", {}, cfg["HYBRID"], sens.get("HYBRID", {}), "RF-SA-GA"),
        ("GA", "ga", "GA (alpha)", ga_base, cfg["FITNESS"], {"alpha": sens.get("ALPHA", [])}, main_ga),
        ("RF", "none", "RF", {}, rf_base, sens.get("RF", {}), None),
    ]
    out = []
    for tag, kind, algo, fixed, base_cfg, factors, main_method in blocks:
        for factor, values in factors.items():
            for v in values:
                is_base = base_cfg.get(factor) == v
                if kind == "none":
                    params = {"rf_params": {} if is_base else {factor: v}}
                else:
                    params = dict(fixed) if is_base else {**fixed, factor: v}
                out.append({"method": f"SENS-{tag}-base" if is_base else f"SENS-{tag}-{factor}={v}",
                            "kind": kind, "algo": algo, "factor": factor, "value": v,
                            "is_base": is_base, "params": params,
                            "reuse_main": main_method if is_base else None})
    return out


_MASK_HINTS =("Mask", "Chromosome", "Parent1", "Parent2", "Child_")


def read_log(path) -> pd.DataFrame:
    """Membaca log CSV; kolom kromosom dibaca sebagai teks agar bit 0 di depan tidak hilang."""
    header = pd.read_csv(path, nrows=0).columns
    dtype = {c: str for c in header
             if any(h in c for h in _MASK_HINTS) and not c.endswith(("_Fitness", "_Rank"))}
    return pd.read_csv(path, dtype=dtype)


def summarize(results: pd.DataFrame, by=("Method",)) -> pd.DataFrame:
    """Rata-rata dan simpangan baku metrik untuk setiap metode."""
    cols = [c for c in METRICS + ["N_Features", "Selection_Time_sec", "Total_Time_sec", "best_fitness"]
            if c in results.columns]
    agg = results.groupby(list(by))[cols].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    return agg.reset_index()
