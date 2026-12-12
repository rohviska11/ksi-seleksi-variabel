"""Fungsi visualisasi untuk notebook analisis.

Grafik ditampilkan langsung di notebook. Grafik baru disimpan ke file hanya jika argumen
`save` diisi path (dipakai untuk grafik yang masuk laporan/website).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import plot_tree

# Tema grafik dan warna tetap untuk setiap metode
sns.set_theme(style="whitegrid", context="notebook")
PALETTE = {"RF": "#7f7f7f", "RF-EFI": "#8c6d31", "RF-SA": "#1f77b4", "RF-GA": "#2ca02c", "RF-SA-GA": "#d62728"}


def _finish(fig, save):
    """Merapikan tata letak, menyimpan grafik jika diminta, lalu menampilkannya."""
    fig.tight_layout()
    if save:
        Path(save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save, dpi=150, bbox_inches="tight")
    plt.show()


def target_distribution(y, title, save=None):
    """Diagram batang jumlah pelanggan churn dan tidak churn."""
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    bars = ax.bar(["Tidak churn (0)", "Churn (1)"], counts.values, color=["#9ecae1", "#de2d26"])
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom")
    ax.set_ylabel("Jumlah pelanggan")
    ax.set_title(title)
    ax.set_ylim(0, counts.max() * 1.2)
    _finish(fig, save)


def missing_values(df, title, save=None):
    """Diagram batang persentase missing per variabel."""
    miss = df.isna().mean().mul(100)
    miss = miss[miss > 0].sort_values()
    if miss.empty:
        print("Tidak ada missing value (NaN) pada data ini.")
        return
    fig, ax = plt.subplots(figsize=(6, max(2, 0.35 * len(miss))))
    ax.barh(miss.index, miss.values, color="#fd8d3c")
    ax.set_xlabel("Persentase missing (%)")
    ax.set_title(title)
    _finish(fig, save)


def numeric_by_target(X, y, cols, title, save=None):
    """Kurva densitas variabel numerik, dipisah menurut status churn."""
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 3 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        sns.kdeplot(x=X[c], hue=y.map({0: "Tidak churn", 1: "Churn"}), ax=ax, common_norm=False,
                    fill=True, alpha=0.3, warn_singular=False)
        ax.set_title(c, fontsize=10)
        ax.set_xlabel("")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title)
    _finish(fig, save)


def categorical_churn_rate(X, y, cols, title, save=None, max_levels=15):
    """Proporsi churn pada setiap kategori untuk beberapa variabel."""
    n = len(cols)
    ncol = 3
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.5 * ncol, 3.2 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, c in zip(axes, cols):
        rate = y.groupby(X[c].astype(str)).mean().sort_values(ascending=False).head(max_levels)
        ax.bar(rate.index, rate.values, color="#6baed6")
        ax.axhline(y.mean(), color="red", ls="--", lw=1)
        ax.set_title(c, fontsize=10)
        ax.set_ylabel("Proporsi churn")
        ax.tick_params(axis="x", rotation=45, labelsize=8)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title + " (garis merah = proporsi churn keseluruhan)")
    _finish(fig, save)


def correlation_heatmap(X, title, save=None):
    """Heatmap korelasi Pearson antarvariabel numerik."""
    num = X.select_dtypes("number")
    corr = num.corr()
    size = max(6, 0.35 * len(corr))
    fig, ax = plt.subplots(figsize=(size, size * 0.8))
    sns.heatmap(corr, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, square=False,
                cbar_kws={"label": "Korelasi Pearson"})
    ax.set_title(title)
    _finish(fig, save)


def boxplots(X, cols, title, save=None):
    """Boxplot variabel numerik setelah distandarkan dengan median dan IQR."""
    fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cols)), 4))
    z = (X[cols] - X[cols].median()) / (X[cols].quantile(.75) - X[cols].quantile(.25)).replace(0, 1)
    sns.boxplot(data=z, ax=ax, fliersize=1.5)
    ax.set_ylabel("Nilai terstandar robust (x - median) / IQR")
    ax.tick_params(axis="x", rotation=60)
    ax.set_title(title)
    _finish(fig, save)


def importance_bar(var_imp: pd.Series, threshold, title, save=None):
    """Importance setiap variabel; batang merah menandai variabel yang terpilih."""
    s = var_imp.sort_values()
    fig, ax = plt.subplots(figsize=(7, max(3, 0.3 * len(s))))
    colors = ["#d62728" if v >= threshold else "#bdbdbd" for v in s.values]
    ax.barh(s.index, s.values, color=colors)
    ax.axvline(threshold, color="black", ls="--", lw=1, label=f"threshold = {threshold:.4f}")
    ax.set_xlabel("Feature importance (MDI, dijumlahkan per variabel asli)")
    ax.set_title(title)
    ax.legend()
    _finish(fig, save)


def tree_example(pipeline, title, max_depth=3, save=None):
    """Menggambar pohon pertama Random Forest sampai kedalaman tertentu."""
    rf = pipeline.named_steps["rf"]
    names = pipeline.named_steps["prep"].get_feature_names_out()
    names = [n.split("__", 1)[-1] for n in names]
    fig, ax = plt.subplots(figsize=(18, 8))
    plot_tree(rf.estimators_[0], max_depth=max_depth, feature_names=names,
              class_names=["Tidak churn", "Churn"], filled=True, rounded=True, fontsize=8, ax=ax,
              impurity=True, proportion=True)
    ax.set_title(title)
    _finish(fig, save)


def sa_trace(log: pd.DataFrame, title, save=None):
    """Jejak SA: fitness per iterasi, serta suhu dan peluang penerimaan."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    ax = axes[0]
    ax.plot(log["Iteration"], log["New_Current_Fitness"], label="Fitness solusi saat ini", alpha=.7)
    ax.plot(log["Iteration"], log["Best_Fitness"], label="Best fitness", lw=2)
    acc = log[log["Accepted"] == True]  # noqa: E712
    worse = acc[acc["Delta"] > 0]
    ax.scatter(worse["Iteration"], worse["New_Current_Fitness"], color="orange", s=18,
               label="Solusi lebih buruk diterima", zorder=3)
    ax.set_xlabel("Iterasi")
    ax.set_ylabel("Fitness (lebih kecil lebih baik)")
    ax.legend(fontsize=8)
    ax2 = axes[1]
    ax2.plot(log["Iteration"], log["Temperature"], color="firebrick")
    ax2.set_xlabel("Iterasi")
    ax2.set_ylabel("Temperatur T")
    ax2b = ax2.twinx()
    ax2b.plot(log["Iteration"], log["Accept_Prob"], color="gray", ls=":", label="Peluang penerimaan")
    ax2b.set_ylabel("Peluang penerimaan")
    ax2b.set_ylim(-0.05, 1.05)
    ax2b.grid(False)
    ax2.set_title("Temperatur dan peluang penerimaan")
    fig.suptitle(title)
    _finish(fig, save)


def convergence(curves: dict, xlabel, title, save=None, ylabel="Best fitness"):
    """curves: {label: (x, y)}"""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for lab, (x, y) in curves.items():
        ax.plot(x, y, marker="o", ms=3, label=lab)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    _finish(fig, save)


def ga_history(hist: pd.DataFrame, title, save=None):
    """Fitness dan jumlah variabel pada populasi GA di setiap generasi."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    axes[0].plot(hist["Generation"], hist["Best_Fitness"], label="Terbaik", lw=2)
    axes[0].plot(hist["Generation"], hist["Mean_Fitness"], label="Rata-rata populasi")
    axes[0].fill_between(hist["Generation"], hist["Best_Fitness"], hist["Worst_Fitness"], alpha=.15,
                         label="Rentang terbaik-terburuk")
    axes[0].set_xlabel("Generasi")
    axes[0].set_ylabel("Fitness")
    axes[0].legend(fontsize=8)
    axes[1].plot(hist["Generation"], hist["N_Selected_Best"], label="Variabel pada kromosom terbaik")
    axes[1].plot(hist["Generation"], hist["Mean_N_Selected"], label="Rata-rata variabel di populasi")
    axes[1].plot(hist["Generation"], hist["N_Unique"], label="Jumlah kromosom unik", ls="--")
    axes[1].set_xlabel("Generasi")
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    _finish(fig, save)


def metric_comparison(summary: pd.DataFrame, metrics, title, save=None):
    """Rata-rata dan simpangan baku setiap metrik untuk semua metode."""
    fig, axes = plt.subplots(1, len(metrics), figsize=(4 * len(metrics), 4), sharey=False)
    axes = np.atleast_1d(axes)
    order = summary["Method"].tolist()
    for ax, m in zip(axes, metrics):
        ax.barh(order, summary[f"{m}_mean"], xerr=summary.get(f"{m}_std"), color="#4292c6")
        ax.set_title(m)
        lo = max(0, (summary[f"{m}_mean"] - summary[f"{m}_std"].fillna(0)).min() - 0.05)
        ax.set_xlim(lo, min(1.0, summary[f"{m}_mean"].max() + 0.05) if m not in ("N_Features",) else None)
        ax.invert_yaxis()
    for ax in axes[1:]:
        ax.set_yticklabels([])
    fig.suptitle(title)
    _finish(fig, save)


def simple_bar(summary, col, xlabel, title, save=None, log=False):
    """Diagram batang horizontal untuk satu kolom ringkasan."""
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(summary) + 1))
    ax.barh(summary["Method"], summary[f"{col}_mean"], xerr=summary.get(f"{col}_std"), color="#74c476")
    ax.set_xlabel(xlabel)
    if log:
        ax.set_xscale("log")
    ax.invert_yaxis()
    ax.set_title(title)
    _finish(fig, save)


def confusion_grid(results: pd.DataFrame, title, save=None):
    """Confusion matrix gabungan seluruh fold untuk setiap metode."""
    agg = results.groupby("Method")[["TN", "FP", "FN", "TP"]].sum()
    n = len(agg)
    ncol = min(4, n)
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3 * nrow))
    axes = np.atleast_1d(axes).ravel()
    for ax, (m, r) in zip(axes, agg.iterrows()):
        cm = np.array([[r.TN, r.FP], [r.FN, r.TP]])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["Aktual 0", "Aktual 1"])
        ax.set_title(m, fontsize=9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title + " (gabungan seluruh outer fold)")
    _finish(fig, save)


def hybrid_overview(sa_log: pd.DataFrame, stage: pd.DataFrame, hist: pd.DataFrame, pool_best: float,
                    title, save=None):
    """Tiga tahap hybrid: pool acak -> perbaikan SA per individu -> evolusi GA."""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.2), gridspec_kw={"width_ratios": [1, 1.2, 1.4]})
    ax = axes[0]
    ax.scatter(stage["Fitness_Before"], stage["Fitness_After_SA"], c=stage["SA_Applied"].map({True: "#d62728", False: "#bdbdbd"}))
    lo = min(stage["Fitness_Before"].min(), stage["Fitness_After_SA"].min())
    hi = max(stage["Fitness_Before"].max(), stage["Fitness_After_SA"].max())
    ax.plot([lo, hi], [lo, hi], "k--", lw=1)
    ax.set_xlabel("Fitness sebelum SA")
    ax.set_ylabel("Fitness setelah SA")
    ax.set_title("Tahap 1-2: individu awal vs hasil SA", fontsize=10)
    ax = axes[1]
    if len(sa_log):
        for ind, g in sa_log.groupby("Individual"):
            ax.plot(g["Iteration"], g["Best_Fitness"], alpha=.5, lw=1)
    ax.set_xlabel("Iterasi SA")
    ax.set_ylabel("Best fitness per individu")
    ax.set_title("Tahap 2: perbaikan lokal SA", fontsize=10)
    ax = axes[2]
    ax.plot(hist["Generation"], hist["Best_Fitness"], lw=2, label="GA: terbaik")
    ax.plot(hist["Generation"], hist["Mean_Fitness"], label="GA: rata-rata populasi")
    ax.axhline(pool_best, color="gray", ls=":", label="Terbaik di pool acak")
    ax.axhline(stage["Fitness_After_SA"].min(), color="#d62728", ls="--", label="Terbaik setelah SA")
    ax.set_xlabel("Generasi GA")
    ax.set_ylabel("Fitness")
    ax.set_title("Tahap 3: evolusi GA", fontsize=10)
    ax.legend(fontsize=7)
    fig.suptitle(title)
    _finish(fig, save)


def sensitivity_panel(df: pd.DataFrame, algo: str, save=None):
    """df: hasil sensitivitas dengan kolom Algo, Factor, Value, best_fitness, N_Features,
    Selection_Time_sec, F1."""
    part = df[df["Algo"] == algo]
    factors = part["Factor"].unique()
    cols = [c for c in ["best_fitness", "N_Features", "Selection_Time_sec", "F1"] if c in part.columns
            and part[c].notna().any()]
    fig, axes = plt.subplots(len(factors), len(cols), figsize=(3.6 * len(cols), 2.8 * len(factors)), squeeze=False)
    for i, fac in enumerate(factors):
        sub = part[part["Factor"] == fac].groupby("Value", sort=False)[cols].mean()
        for j, c in enumerate(cols):
            axes[i, j].plot(sub.index.astype(str), sub[c], marker="o")
            axes[i, j].set_title(f"{fac}: {c}", fontsize=9)
    fig.suptitle(f"Analisis sensitivitas {algo} (outer fold 1)")
    _finish(fig, save)
