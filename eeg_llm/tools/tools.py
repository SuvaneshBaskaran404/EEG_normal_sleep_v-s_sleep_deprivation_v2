"""Model-based lookup tools for the assistant.

Epoch-level and subject-level (session-level) results are separate functions.
Each epoch function reads only epoch metrics; each subject function reads only
subject/session metrics. Nothing from one level is returned by the other.

Every function reads the verified package from data.py and returns a dict with
the same keys: level, model, unit, n_test_units, source, warnings, and results.
"""
from __future__ import annotations

import re
from functools import lru_cache

from tools import data as D

BAND_ORDER = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
TEST_EPOCHS = 2191     # epoch-level test units (processing results)
TEST_SESSIONS = 30     # session-level test units (15 subjects x 2 sessions)

MODEL_ALIASES = {
    "randomforest": "RandomForest", "random forest": "RandomForest", "rf": "RandomForest",
    "xgboost": "XGBoost", "xgb": "XGBoost",
    "svc": "SVC", "svm": "SVC",
    "knn": "KNN",
    "eegnet": "EEGNet (CNN)", "eegnet (cnn)": "EEGNet (CNN)", "cnn": "EEGNet (CNN)",
}

# Band-combination ablation files: which file holds each model at each level.
ABLATION_FILES = {
    "RandomForest": {"epoch": "data/ablation/Band_Combination_Ablation_Results_EpochLevel.csv",
                     "session": "data/ablation/SubjectLevel_BandPower_Ablation.csv"},
    "SVC": {"epoch": "data/ablation/Band_Combination_Ablation_SVM_EpochLevel.csv",
            "session": "data/ablation/SubjectLevel_SVM_BandPower_Ablation.csv"},
    "XGBoost": {"epoch": "data/ablation/XGBoost_Band_Ablation_EpochLevel.csv",
                "session": "data/ablation/XGBoost_Band_Ablation_SubjectLevel.csv"},
}

ABLATION_WARNING = ("Holdout performance on the 15-subject test set. Band combinations were "
                    "ranked on that set, so this is not validated model selection.")
EPOCH_TEST_WARNING = ("Test unit is one 4 s epoch (2,191 pooled epochs from 15 subjects). "
                      "Epochs from the same subject are correlated, so this is not independent evidence.")
SESSION_TEST_WARNING = ("Test unit is one session (30 sessions from 15 subjects). "
                        "One session changes accuracy by 3.3 percentage points.")
PROCESSING_WARNING = ("Hyperparameters were selected by grid search on training subjects. "
                      "Test results are holdout performance only.")


def normalise_model(name: str) -> str:
    key = str(name).strip().lower()
    if key not in MODEL_ALIASES:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(set(MODEL_ALIASES.values()))}")
    return MODEL_ALIASES[key]


def normalise_combination(text: str) -> str:
    """'alpha theta beta' or 'Beta+Theta+Alpha' -> 'Theta+Alpha+Beta' (canonical order)."""
    tokens = [t for t in re.split(r"[+,\s]+", str(text).strip()) if t]
    bands = []
    for t in tokens:
        band = t.capitalize()
        if band not in BAND_ORDER:
            raise ValueError(f"unknown band {t!r}; use {BAND_ORDER}")
        if band not in bands:
            bands.append(band)
    if not bands:
        raise ValueError("empty band combination")
    return "+".join(b for b in BAND_ORDER if b in bands)


@lru_cache(maxsize=1)
def _package() -> D.Package:
    return D.load_package()


def _num(value):
    if value is None:
        return None
    try:
        import pandas as pd
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return round(float(value), 4)


def _ablation(level: str, model: str, combination: str | None) -> dict:
    model = normalise_model(model)
    if model not in ABLATION_FILES:
        raise ValueError(f"{model} has no band-combination ablation; available: {sorted(ABLATION_FILES)}")
    source = ABLATION_FILES[model][level]
    df = _package().ablation[source]

    if level == "epoch":
        metric_cols = [c for c in df.columns[2:] if "Subject" not in c]
        unit, n_units, warning = "epoch", TEST_EPOCHS, EPOCH_TEST_WARNING
    else:
        metric_cols = [c for c in df.columns[2:] if "Subject" in c]
        unit, n_units, warning = "session", TEST_SESSIONS, SESSION_TEST_WARNING

    if combination is None:
        rows = df
    else:
        canon = normalise_combination(combination)
        rows = df[df["Band Combination"] == canon]
        if rows.empty:
            raise ValueError(f"{canon} is not in {source}")

    results = [{"band_combination": r["Band Combination"],
                "num_bands": int(r["Num Bands"]),
                "metrics": {c: _num(r[c]) for c in metric_cols}}
               for _, r in rows.iterrows()]
    return {"level": level, "model": model, "unit": unit, "n_test_units": n_units,
            "source": source, "warnings": [ABLATION_WARNING, warning], "results": results}


def _processing(level: str, model: str) -> dict:
    model = normalise_model(model)
    table = _package().processing
    row = table[(table["level"] == level) & (table["model"] == model)]
    if row.empty:
        raise ValueError(f"no processing result for {model} at {level} level")
    r = row.iloc[0]
    unit = "epoch" if level == "epoch" else "session"
    warning = EPOCH_TEST_WARNING if level == "epoch" else SESSION_TEST_WARNING
    warnings = [PROCESSING_WARNING, warning]
    if model == "EEGNet (CNN)":
        warnings.append("EEGNet was chosen from a search over configurations on training data. "
                        "Its test score is the highest in the table but was not pre-specified.")
    return {
        "level": level, "model": model, "unit": unit,
        "n_test_units": int(r["test_n_units"]),
        "hyperparameters": {"feature_set": r["feature_set"], "selected": r["best_params"]},
        "cv": {"scheme": r["cv_scheme"],
               "accuracy": {"mean": _num(r["cv_acc_mean"]), "sd": _num(r["cv_acc_sd"])},
               "macro_f1": {"mean": _num(r["cv_f1_mean"]), "sd": _num(r["cv_f1_sd"])},
               "auc": {"mean": _num(r["cv_auc_mean"]), "sd": _num(r["cv_auc_sd"])}},
        "test": {"accuracy": _num(r["test_acc"]), "macro_f1": _num(r["test_f1_macro"]),
                 "auc": _num(r["test_auc"])},
        "source": f"data/models/processing_notebook_results.csv ({r['source_notebook']}, {r['source_cell']})",
        "warnings": warnings, "notes": None if str(r["notes"]) == "nan" else r["notes"],
    }


# ---------- public tools: epoch level ----------

def epoch_model_results(model: str) -> dict:
    """Epoch-level results for one model (RandomForest, XGBoost, SVC, KNN, EEGNet).

    Each test prediction is one 4 s epoch (2,191 test epochs). Returns CV and test
    accuracy, macro F1 and AUC, plus the selected hyperparameters. Use for questions
    about epoch-level classification. Do not mix with subject_model_results.
    """
    return _processing("epoch", model)


def epoch_ablation(model: str, combination: str | None = None) -> dict:
    """Epoch-level band-combination ablation for RandomForest, SVC or XGBoost.

    Returns epoch metrics only (CV macro F1, CV AUC, test epoch accuracy, F1, AUC)
    for one band combination, e.g. 'theta alpha beta'. Omit combination to get all
    26 rows in file order. Holdout performance only. KNN and EEGNet have no ablation.
    """
    return _ablation("epoch", model, combination)


# ---------- public tools: subject (session) level ----------

def subject_model_results(model: str) -> dict:
    """Subject-level (session-level) results for one model (RandomForest, XGBoost, SVC, KNN, EEGNet).

    Each test prediction is one subject-session: epoch probabilities are averaged per
    session. The test set has 30 sessions from 15 subjects. Returns CV and test
    results with the selected hyperparameters. Use for questions about subject-level
    classification. Do not mix with epoch_model_results.
    """
    return _processing("session", model)


def subject_ablation(model: str, combination: str | None = None) -> dict:
    """Subject-level (session-level) band-combination ablation for RandomForest, SVC or XGBoost.

    Returns subject metrics only (CV subject F1, test subject accuracy, F1, AUC) for one
    band combination. Omit combination to get all 26 rows in file order. Holdout
    performance only. KNN and EEGNet have no ablation.
    """
    return _ablation("session", model, combination)


TOOLS = {
    "epoch_model_results": epoch_model_results,
    "epoch_ablation": epoch_ablation,
    "subject_model_results": subject_model_results,
    "subject_ablation": subject_ablation,
}
