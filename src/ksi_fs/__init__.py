"""Paket eksperimen seleksi fitur RF, SA, GA, dan hybrid SA-GA (project final KSI)."""
import os

# Mencegah peringatan joblib/loky saat mendeteksi jumlah core fisik di Windows 11
# (perintah `wmic` yang dipakai loky sudah tidak tersedia).
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))
try:
    from joblib.externals.loky.backend import context as _loky_context
    if _loky_context.physical_cores_cache is None:
        _loky_context.physical_cores_cache = os.cpu_count() or 1
except Exception:  # pragma: no cover
    pass

from .config import get_config, PARAM_SOURCES, PROJECT_ROOT, RESULTS_DIR, WEBSITE_DATA_DIR
from .data import DATASETS, load_dataset, read_raw, profile
from .fitness import FitnessEvaluator, mask_to_str
from .sa import run_sa, temperature, acceptance_probability
from .ga import run_ga
from .hybrid import run_hybrid
from .evaluation import ExperimentRunner, summarize, compute_metrics, efi_importance, tune_rf, read_log, sensitivity_scenarios

__all__ = [
    "get_config", "PARAM_SOURCES", "PROJECT_ROOT", "RESULTS_DIR", "WEBSITE_DATA_DIR",
    "DATASETS", "load_dataset", "read_raw", "profile",
    "FitnessEvaluator", "mask_to_str", "run_sa", "temperature", "acceptance_probability",
    "run_ga", "run_hybrid", "ExperimentRunner", "summarize", "compute_metrics",
    "efi_importance", "tune_rf", "read_log", "sensitivity_scenarios",
]
