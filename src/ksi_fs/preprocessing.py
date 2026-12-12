"""Preprocessing di dalam pipeline scikit-learn.

Semua transformer di sini di-fit ulang pada data training setiap fold (outer maupun inner),
sehingga statistik data validasi/test tidak pernah ikut dipakai.

Kromosom SA/GA berisi satu bit per variabel asli. Fungsi build_pipeline menerima daftar
variabel terpilih dan hanya meng-encode variabel tersebut.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Mengganti kategori dengan proporsi kemunculannya di data training.

    Kategori yang tidak muncul di training diberi nilai 0.
    Dipakai untuk variabel berkardinalitas tinggi (ServiceArea, 747 level).
    """

    def fit(self, X, y=None):
        """Menyimpan proporsi setiap kategori dari data latih."""
        X = pd.DataFrame(X)
        self.columns_ = list(X.columns)
        self.maps_ = {c: X[c].value_counts(normalize=True).to_dict() for c in self.columns_}
        return self

    def transform(self, X):
        """Mengganti kategori dengan proporsinya; kategori yang tidak ada di data latih diberi nilai 0."""
        X = pd.DataFrame(X, columns=self.columns_)
        out = np.column_stack([X[c].map(self.maps_[c]).fillna(0.0).astype(float).values
                               for c in self.columns_])
        return out

    def get_feature_names_out(self, input_features=None):
        # Imputer sebelumnya mengeluarkan array tanpa nama kolom, sehingga columns_ berisi 0, 1, ...
        # Nama variabel asli diteruskan dari ColumnTransformer lewat input_features.
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(self.columns_, dtype=object)


def build_preprocessor(selected_vars, var_types) -> ColumnTransformer:
    """Menyusun transformer untuk variabel terpilih: numerik, kategorik (one-hot), dan frekuensi."""
    sel = set(selected_vars)
    num = [c for c in var_types["numeric"] if c in sel]
    cat = [c for c in var_types["categorical"] if c in sel]
    freq = [c for c in var_types["frequency"] if c in sel]
    transformers = []
    if num:
        # add_indicator menambah kolom penanda missing bila ada missing di training
        transformers.append(("num", SimpleImputer(strategy="median", add_indicator=True), num))
    # Kategorik: missing diisi modus, lalu one-hot encoding
    if cat:
        transformers.append(("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), cat))
    # Kardinalitas tinggi: missing diberi label MISSING, lalu frequency encoding
    if freq:
        transformers.append(("freq", Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="MISSING")),
            ("fe", FrequencyEncoder()),
        ]), freq))
    return ColumnTransformer(transformers, remainder="drop")


def build_pipeline(selected_vars, var_types, rf_params: dict | None = None, seed: int = 42) -> Pipeline:
    """Pipeline lengkap: preprocessing untuk variabel terpilih, lalu Random Forest."""
    rf_params = dict(rf_params or {})
    rf_params.setdefault("random_state", seed)
    return Pipeline([
        ("prep", build_preprocessor(selected_vars, var_types)),
        ("rf", RandomForestClassifier(**rf_params)),
    ])


def encoded_to_original(encoded_names, variables) -> list:
    """Memetakan nama kolom hasil encoding kembali ke variabel asli."""
    # Nama terpanjang dicocokkan lebih dulu agar variabel dengan awalan nama yang sama tidak tertukar
    variables = sorted(variables, key=len, reverse=True)
    out = []
    for name in encoded_names:
        rest = name.split("__", 1)[1] if "__" in name else name
        if rest.startswith("missingindicator_"):
            rest = rest[len("missingindicator_"):]
        if rest in variables:
            out.append(rest)
            continue
        match = next((v for v in variables if rest.startswith(v + "_")), None)
        out.append(match if match is not None else rest)
    return out
