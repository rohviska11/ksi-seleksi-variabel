"""Pembacaan empat dataset dan pembersihan yang bersifat deterministik per baris.

Pembersihan di sini hanya operasi yang tidak "belajar" dari data (membuang identifier,
mengubah tipe, memetakan Yes/No). Operasi yang belajar dari data (imputasi, encoding)
ada di preprocessing.py dan selalu di-fit di dalam fold, sehingga tidak terjadi leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DATA_DIR

# Batas jumlah level: kategorik dengan level lebih banyak memakai frequency encoding
MAX_ONEHOT_LEVELS = 100

# Nama file, target, dan sumber setiap dataset
DATASETS = {
    1: {
        "file": "Dataset 1.csv",
        "name": "Dataset 1 - Churn in Telecoms (21 kolom)",
        "short": "D1",
        "target": "churn",
        "source": "Kaggle becksddf/churn-in-telecoms-dataset (GRAS ref. [56])",
        "note": "3.333 pelanggan; phone number dibuang; area code diperlakukan kategorik.",
    },
    2: {
        "file": "Dataset 2.csv",
        "name": "Dataset 2 - IBM Telco Customer Churn",
        "short": "D2",
        "target": "Churn",
        "source": "Kaggle blastchar/telco-customer-churn (GRAS ref. [57])",
        "note": "customerID dibuang; 11 TotalCharges kosong (tenure = 0) diisi 0.",
    },
    3: {
        "file": "Dataset 3 cell2celltrain.csv",
        "name": "Dataset 3 - Cell2Cell",
        "short": "D3",
        "target": "Churn",
        "source": "Kaggle jpacse/datasets-for-churn-telecom (GRAS ref. [58])",
        "note": "Hanya file train (holdout tidak berlabel). HandsetPrice 'Unknown' -> NA; "
                "CreditRating ordinal 1-7; ServiceArea frequency encoding.",
    },
    4: {
        "file": "Dataset 4.csv",
        "name": "Dataset 4 - Telecom Churn (11 kolom)",
        "short": "D4",
        "target": "Churn",
        "source": "Kaggle barun2104/telecom-churn (GRAS ref. [59])",
        "note": "Pelanggan yang sama dengan Dataset 1 dalam representasi ringkas; "
                "ContractRenewal = (international plan == no), DataPlan = voice mail plan.",
    },
}


def read_raw(dataset_id: int) -> pd.DataFrame:
    """Membaca file CSV mentah tanpa perubahan (untuk EDA)."""
    df = pd.read_csv(DATA_DIR / DATASETS[dataset_id]["file"], low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def _clean_d1(df):
    """D1: nomor telepon (identitas) dibuang dan area code diperlakukan sebagai kategori."""
    df = df.drop(columns=["phone number"])
    df["area code"] = df["area code"].astype(str)      # kode wilayah, bukan besaran
    y = df.pop("churn").astype(int)
    return df, y


def _clean_d2(df):
    """D2: customerID dibuang dan TotalCharges diubah dari teks menjadi angka."""
    df = df.drop(columns=["customerID"])
    tc = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan), errors="coerce")
    # Pelanggan dengan tenure 0 belum pernah ditagih, sehingga total tagihan = 0.
    df["TotalCharges"] = np.where(tc.isna() & (df["tenure"] == 0), 0.0, tc)
    y = (df.pop("Churn").str.strip() == "Yes").astype(int)
    return df, y


def _clean_d3(df):
    """D3: CustomerID dibuang; HandsetPrice, CreditRating, dan kolom Yes/No diubah menjadi angka."""
    df = df.drop(columns=["CustomerID"])
    y = (df.pop("Churn").str.strip() == "Yes").astype(int)
    df["HandsetPrice"] = pd.to_numeric(df["HandsetPrice"].replace("Unknown", np.nan), errors="coerce")
    df["CreditRating"] = df["CreditRating"].astype(str).str[0].astype(int)   # "1-Highest" -> 1
    # Kolom yang hanya berisi Yes/No diubah menjadi 1/0
    yesno = [c for c in df.columns
             if df[c].dtype == object and set(df[c].dropna().unique()) <= {"Yes", "No"}]
    df[yesno] = (df[yesno] == "Yes").astype(int)
    return df, y


def _clean_d4(df):
    """D4: semua kolom sudah numerik, hanya target yang dipisahkan."""
    y = df.pop("Churn").astype(int)
    return df, y


# Fungsi pembersihan untuk setiap dataset
_CLEANERS = {1: _clean_d1, 2: _clean_d2, 3: _clean_d3, 4: _clean_d4}


def infer_var_types(X: pd.DataFrame) -> dict:
    """Mengelompokkan variabel: numeric, categorical (one-hot), frequency (kardinalitas tinggi)."""
    numeric = X.select_dtypes(include=["number", "bool"]).columns.tolist()
    obj = [c for c in X.columns if c not in numeric]
    frequency = [c for c in obj if X[c].nunique(dropna=True) > MAX_ONEHOT_LEVELS]
    categorical = [c for c in obj if c not in frequency]
    return {"numeric": numeric, "categorical": categorical, "frequency": frequency}


def load_dataset(dataset_id: int):
    """Mengembalikan X (DataFrame prediktor), y (Series 0/1), dan meta."""
    X, y = _CLEANERS[dataset_id](read_raw(dataset_id))
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True).rename("target")
    meta = dict(DATASETS[dataset_id])
    meta["id"] = dataset_id
    meta["var_types"] = infer_var_types(X)
    meta["variables"] = X.columns.tolist()
    meta["n_obs"], meta["n_vars"] = X.shape
    return X, y, meta


def profile(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Ringkasan per variabel untuk EDA."""
    return pd.DataFrame({
        "dtype": X.dtypes.astype(str),
        "n_unique": X.nunique(),
        "missing": X.isna().sum(),
        "missing_pct": (X.isna().mean() * 100).round(2),
        "example": X.iloc[0].astype(str).str[:20],
    })
