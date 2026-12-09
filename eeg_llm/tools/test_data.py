"""Tests for tools/data.py.

Run from the eeg_llm folder:
    python -m unittest tools.test_data -v
"""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from tools import data as D

ROOT = D.ROOT


def _copy_package(dest_parent: Path) -> Path:
    """Copy the package (without tools/) into a temp folder so tests can break it."""
    dest = dest_parent / "eeg_llm"
    shutil.copytree(ROOT, dest, ignore=shutil.ignore_patterns("tools", "__pycache__"))
    return dest


class TestRealPackage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pkg = D.load_package(ROOT)

    def test_verifies_and_loads(self):
        self.assertIsInstance(self.pkg, D.Package)

    def test_ttest_shape_and_fdr_count(self):
        self.assertEqual(len(self.pkg.ttest), 305)
        self.assertEqual((self.pkg.ttest["P_FDR_BH"] < 0.05).sum(), 1)
        self.assertEqual((self.pkg.ttest["P-Value"] < 0.05).sum(), 26)

    def test_oz_theta_is_the_fdr_survivor_with_positive_sign(self):
        row = self.pkg.ttest[(self.pkg.ttest.Channel == "Oz") &
                             (self.pkg.ttest["Frequency Band"] == "Theta")].iloc[0]
        self.assertGreater(row["T-Statistic"], 0)  # positive = SD > NS
        self.assertAlmostEqual(row["P_FDR_BH"], 0.0281, places=4)

    def test_arrays_have_66_subjects_and_no_excluded_ids(self):
        subjects = set(int(s) for s in self.pkg.arrays["subjects"])
        self.assertEqual(len(subjects), 66)
        self.assertFalse(subjects & D.EXCLUDED_SUBJECTS)
        self.assertEqual(self.pkg.arrays["ns"].shape, (66, 61, 5))

    def test_ablation_has_six_files_of_26_rows_as_fractions(self):
        self.assertEqual(len(self.pkg.ablation), 6)
        for name, df in self.pkg.ablation.items():
            self.assertEqual(len(df), 26, name)
            metric_cols = df.columns[2:]
            for col in metric_cols:
                self.assertTrue(df[col].between(0, 1).all(), f"{name}:{col} not in [0,1]")

    def test_percent_strings_are_parsed(self):
        df = self.pkg.ablation["data/ablation/Band_Combination_Ablation_Results_EpochLevel.csv"]
        row = df[df["Band Combination"] == "Theta+Alpha+Beta"].iloc[0]
        self.assertAlmostEqual(row["CV F1 (Macro)"], 0.6195, places=4)

    def test_processing_has_ten_rows(self):
        self.assertEqual(len(self.pkg.processing), 10)

    def test_behaviour_summary_is_aggregate_only(self):
        summary = self.pkg.behaviour_summary("PANAS_N")
        self.assertEqual(set(summary), {"measure", "NS", "SD"})
        self.assertEqual(summary["NS"]["n"], 71 - int(self.pkg._behaviour["PANAS_N_NS"].isna().sum()))
        self.assertNotIn("participant_id", str(summary))

    def test_behaviour_rejects_unknown_measure(self):
        with self.assertRaises(ValueError):
            self.pkg.behaviour_summary("Age")


class TestIntegrityFailures(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.copy = _copy_package(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def test_changed_byte_is_detected(self):
        target = self.copy / D.TTEST_FILE
        raw = bytearray(target.read_bytes())
        raw[100] = (raw[100] + 1) % 256  # change one byte, keep size
        target.write_bytes(bytes(raw))
        with self.assertRaisesRegex(D.IntegrityError, "hash differs"):
            D.verify_package(self.copy)

    def test_missing_file_is_detected(self):
        (self.copy / D.ABLATION_FILES[0]).unlink()
        with self.assertRaisesRegex(D.IntegrityError, "missing"):
            D.verify_package(self.copy)

    def test_undeclared_file_is_detected(self):
        (self.copy / "data" / "eeg" / "extra_results.csv").write_text("x,y\n1,2\n")
        with self.assertRaisesRegex(D.IntegrityError, "undeclared file"):
            D.verify_package(self.copy)

    def test_size_change_is_detected(self):
        target = self.copy / D.LITERATURE_FILE
        target.write_text(target.read_text() + "\n")
        with self.assertRaisesRegex(D.IntegrityError, "size differs|hash differs"):
            D.verify_package(self.copy)

    def test_manifest_missing_a_required_file_is_detected(self):
        mpath = self.copy / "manifest.json"
        m = json.loads(mpath.read_text())
        m["files"] = [e for e in m["files"] if e["path"] != D.PROCESSING_FILE]
        mpath.write_text(json.dumps(m))
        with self.assertRaisesRegex(D.IntegrityError, "required file not in manifest"):
            D.verify_package(self.copy)

    def test_missing_manifest_is_detected(self):
        (self.copy / "manifest.json").unlink()
        with self.assertRaisesRegex(D.IntegrityError, "manifest.json not found"):
            D.verify_package(self.copy)


class TestStructureChecks(unittest.TestCase):
    """Structure checks run on a copy whose hashes are then refreshed in the manifest,
    so only the structure check (not the hash check) can fail."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.copy = _copy_package(Path(self._tmp.name))

    def tearDown(self):
        self._tmp.cleanup()

    def _refresh_manifest(self):
        import hashlib, os
        mpath = self.copy / "manifest.json"
        m = json.loads(mpath.read_text())
        for e in m["files"]:
            p = self.copy / e["path"]
            e["bytes"] = os.path.getsize(p)
            e["sha256"] = hashlib.sha256(p.read_bytes()).hexdigest()
        mpath.write_text(json.dumps(m))

    def test_excluded_subject_in_arrays_is_rejected(self):
        arr = np.load(self.copy / D.ARRAY_FILE, allow_pickle=True)
        subjects = arr["subjects"].copy()
        subjects[0] = 28  # 28 is excluded
        np.savez(self.copy / D.ARRAY_FILE, ns=arr["ns"], sd=arr["sd"],
                 channels=arr["channels"], bands=arr["bands"], subjects=subjects)
        self._refresh_manifest()
        with self.assertRaisesRegex(D.IntegrityError, "excluded subjects"):
            D.load_package(self.copy)

    def test_sign_flip_between_csv_and_arrays_is_rejected(self):
        ttest = pd.read_csv(self.copy / D.TTEST_FILE)
        ttest["T-Statistic"] = -ttest["T-Statistic"]  # simulate ttest_rel(ns, sd)
        ttest.to_csv(self.copy / D.TTEST_FILE, index=False)
        self._refresh_manifest()
        with self.assertRaisesRegex(D.IntegrityError, "t mismatch"):
            D.load_package(self.copy)

    def test_wrong_ttest_row_count_is_rejected(self):
        ttest = pd.read_csv(self.copy / D.TTEST_FILE).iloc[:-1]
        ttest.to_csv(self.copy / D.TTEST_FILE, index=False)
        self._refresh_manifest()
        with self.assertRaisesRegex(D.IntegrityError, "rows"):
            D.load_package(self.copy)


if __name__ == "__main__":
    unittest.main()
