"""Verified loader for the EEG sleep-deprivation results package.

Every load goes through verify_package(), which checks each file against
manifest.json (size and SHA-256), requires the files the loader uses to be
declared, and rejects undeclared files in the checked folders. Nothing is
loaded from a package that fails verification.

Behavioural data is never returned per person. Use Package.behaviour_summary().
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]

CHECKED_DIRS = ("data", "code", "docs", "outputs")
TTEST_FILE = "data/eeg/EEG_BandPower_Paired_TTest_Corrected.csv"
ARRAY_FILE = "data/eeg/EEG_subject_band_means.npz"
PROCESSING_FILE = "data/models/processing_notebook_results.csv"
BEHAVIOUR_FILE = "data/behaviour/participants.tsv"
LITERATURE_FILE = "data/literature/paper_reported_stats.csv"
ABLATION_FILES = (
    "data/ablation/Band_Combination_Ablation_Results_EpochLevel.csv",
    "data/ablation/Band_Combination_Ablation_SVM_EpochLevel.csv",
    "data/ablation/SubjectLevel_BandPower_Ablation.csv",
    "data/ablation/SubjectLevel_SVM_BandPower_Ablation.csv",
    "data/ablation/XGBoost_Band_Ablation_EpochLevel.csv",
    "data/ablation/XGBoost_Band_Ablation_SubjectLevel.csv",
)
REQUIRED_FILES = (TTEST_FILE, ARRAY_FILE, PROCESSING_FILE, BEHAVIOUR_FILE,
                  LITERATURE_FILE, *ABLATION_FILES)

N_CHANNELS = 61
N_SUBJECTS = 66
EXCLUDED_SUBJECTS = {1, 28, 39, 43, 44}
BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
TTEST_ROWS = N_CHANNELS * len(BANDS)
ABLATION_ROWS = 26
PROCESSING_ROWS = 10
BEHAVIOUR_ROWS = 71
TTEST_COLUMNS = ["Channel", "Frequency Band", "T-Statistic", "P-Value",
                 "P_Bonferroni", "P_FDR_BH"]
BEHAVIOUR_MEASURES = ["PANAS_P", "PANAS_N", "ATQ", "SAI", "SSS", "KSS"]


class IntegrityError(RuntimeError):
    """Raised when the package does not match its manifest or fails a structure check."""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_package(root: Path = ROOT) -> dict:
    """Check every declared file against the manifest; return the manifest."""
    root = Path(root)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        raise IntegrityError("manifest.json not found")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    problems: list[str] = []
    declared: dict[str, dict] = {}
    for entry in manifest.get("files", []):
        rel = entry["path"]
        if rel in declared:
            problems.append(f"duplicate manifest entry: {rel}")
            continue
        declared[rel] = entry
        path = root / rel
        if not path.is_file():
            problems.append(f"missing: {rel}")
        elif path.stat().st_size != entry["bytes"]:
            problems.append(f"size differs: {rel}")
        elif _sha256(path) != entry["sha256"]:
            problems.append(f"hash differs: {rel}")

    for req in REQUIRED_FILES:
        if req not in declared:
            problems.append(f"required file not in manifest: {req}")

    for folder in CHECKED_DIRS:
        base = root / folder
        if not base.exists():
            continue
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                rel = path.relative_to(root).as_posix()
                if rel not in declared:
                    problems.append(f"undeclared file: {rel}")

    if problems:
        raise IntegrityError("package failed verification:\n  " + "\n  ".join(problems))
    return manifest


def _parse_metric(series: pd.Series) -> pd.Series:
    """Convert percent strings ('61.95%') and numbers to fractions (0.6195)."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    out = []
    for value in series:
        text = str(value).strip()
        if text.endswith("%"):
            out.append(float(text[:-1]) / 100.0)
        else:
            out.append(float(text))
    return pd.Series(out, index=series.index, name=series.name)


def _read_ttest(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / TTEST_FILE)
    missing = [c for c in TTEST_COLUMNS if c not in df.columns]
    if missing:
        raise IntegrityError(f"t-test file lacks columns: {missing}")
    if len(df) != TTEST_ROWS:
        raise IntegrityError(f"t-test file has {len(df)} rows, expected {TTEST_ROWS}")
    if df["Channel"].nunique() != N_CHANNELS:
        raise IntegrityError("t-test file does not have 61 channels")
    if set(df["Frequency Band"]) != set(BANDS):
        raise IntegrityError("t-test file bands do not match Delta..Gamma")
    if df[["T-Statistic", "P-Value", "P_FDR_BH", "P_Bonferroni"]].isna().any().any():
        raise IntegrityError("t-test file has missing values")
    if not df["P-Value"].between(0, 1).all():
        raise IntegrityError("t-test file has p-values outside [0, 1]")
    return df


def _read_arrays(root: Path) -> dict:
    data = np.load(root / ARRAY_FILE, allow_pickle=True)
    arrays = {k: data[k] for k in ("ns", "sd", "channels", "bands", "subjects")}
    if arrays["ns"].shape != (N_SUBJECTS, N_CHANNELS, len(BANDS)):
        raise IntegrityError(f"ns has shape {arrays['ns'].shape}")
    if arrays["sd"].shape != arrays["ns"].shape:
        raise IntegrityError("sd and ns shapes differ")
    if np.isnan(arrays["ns"]).any() or np.isnan(arrays["sd"]).any():
        raise IntegrityError("subject arrays contain NaN")
    subjects = [int(s) for s in arrays["subjects"]]
    if len(set(subjects)) != N_SUBJECTS:
        raise IntegrityError("subject IDs are not 66 unique values")
    if EXCLUDED_SUBJECTS & set(subjects):
        raise IntegrityError("excluded subjects are present in the arrays")
    if [str(b) for b in arrays["bands"]] != BANDS:
        raise IntegrityError("band order in the arrays does not match Delta..Gamma")
    return arrays


def _check_ttest_matches_arrays(ttest: pd.DataFrame, arrays: dict) -> None:
    """Recompute ttest_rel(sd, ns) and confirm the CSV agrees (sign and value)."""
    t, p = stats.ttest_rel(arrays["sd"], arrays["ns"], axis=0)
    channels = [str(c) for c in arrays["channels"]]
    bands = [str(b) for b in arrays["bands"]]
    for _, row in ttest.iterrows():
        c = channels.index(row["Channel"])
        b = bands.index(row["Frequency Band"])
        if abs(row["T-Statistic"] - t[c, b]) > 1e-4:
            raise IntegrityError(
                f"t mismatch for {row['Channel']} {row['Frequency Band']}: "
                f"file {row['T-Statistic']} vs recomputed {t[c, b]:.4f} (sign convention?)")
        if abs(row["P-Value"] - p[c, b]) > 1e-9:
            raise IntegrityError(f"p mismatch for {row['Channel']} {row['Frequency Band']}")


def _read_ablation(root: Path, name: str) -> pd.DataFrame:
    df = pd.read_csv(root / name)
    if list(df.columns[:2]) != ["Band Combination", "Num Bands"]:
        raise IntegrityError(f"{name}: unexpected first columns {list(df.columns[:2])}")
    if len(df) != ABLATION_ROWS:
        raise IntegrityError(f"{name}: {len(df)} rows, expected {ABLATION_ROWS}")
    if df["Band Combination"].duplicated().any():
        raise IntegrityError(f"{name}: duplicate band combinations")
    for combo, n in zip(df["Band Combination"], df["Num Bands"]):
        if len(str(combo).split("+")) != int(n):
            raise IntegrityError(f"{name}: '{combo}' does not have {n} bands")
    for col in df.columns[2:]:
        df[col] = _parse_metric(df[col])
    df.attrs["source"] = name
    return df


def _read_processing(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / PROCESSING_FILE)
    if len(df) != PROCESSING_ROWS:
        raise IntegrityError(f"processing results: {len(df)} rows, expected {PROCESSING_ROWS}")
    return df


def _read_behaviour(root: Path) -> pd.DataFrame:
    df = pd.read_csv(root / BEHAVIOUR_FILE, sep="\t", na_values=["n/a"])
    if len(df) != BEHAVIOUR_ROWS or df["participant_id"].nunique() != BEHAVIOUR_ROWS:
        raise IntegrityError("participants file does not have 71 unique participants")
    for m in BEHAVIOUR_MEASURES:
        for s in ("NS", "SD"):
            if f"{m}_{s}" not in df.columns:
                raise IntegrityError(f"participants file lacks column {m}_{s}")
    return df


@dataclass
class Package:
    manifest: dict
    ttest: pd.DataFrame
    arrays: dict
    ablation: dict = field(default_factory=dict)
    processing: pd.DataFrame | None = None
    paper_stats: pd.DataFrame | None = None
    _behaviour: pd.DataFrame | None = None

    def behaviour_summary(self, measure: str) -> dict:
        """Aggregate NS and SD statistics for one scale. Never returns per-person rows."""
        if measure not in BEHAVIOUR_MEASURES:
            raise ValueError(f"unknown measure {measure!r}; choose from {BEHAVIOUR_MEASURES}")
        out = {"measure": measure}
        for s in ("NS", "SD"):
            x = self._behaviour[f"{measure}_{s}"].dropna().astype(float)
            out[s] = {"n": int(len(x)), "mean": round(float(x.mean()), 2),
                      "sd": round(float(x.std(ddof=1)), 2)}
        return out


def load_package(root: Path = ROOT) -> Package:
    """Verify the package, then load and check every table and array."""
    root = Path(root)
    manifest = verify_package(root)
    ttest = _read_ttest(root)
    arrays = _read_arrays(root)
    _check_ttest_matches_arrays(ttest, arrays)
    ablation = {name: _read_ablation(root, name) for name in ABLATION_FILES}
    return Package(
        manifest=manifest,
        ttest=ttest,
        arrays=arrays,
        ablation=ablation,
        processing=_read_processing(root),
        paper_stats=pd.read_csv(root / LITERATURE_FILE),
        _behaviour=_read_behaviour(root),
    )


if __name__ == "__main__":
    pkg = load_package()
    print("package verified")
    print(f"  t-test rows: {len(pkg.ttest)}, FDR passes: {(pkg.ttest['P_FDR_BH'] < 0.05).sum()}")
    print(f"  subject arrays: {pkg.arrays['ns'].shape}, subjects: {len(pkg.arrays['subjects'])}")
    print(f"  ablation files: {len(pkg.ablation)}, processing rows: {len(pkg.processing)}")
    print(f"  behaviour summary (PANAS_N): {pkg.behaviour_summary('PANAS_N')}")
