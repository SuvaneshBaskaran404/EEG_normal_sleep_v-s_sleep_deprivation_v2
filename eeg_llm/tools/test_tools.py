"""Tests for tools/tools.py. Run from the eeg_llm folder:
    py -3.12 -m unittest tools.test_tools -v
"""
import unittest

from tools import tools as T
from tools import data as D


class TestNormalisation(unittest.TestCase):
    def test_model_aliases(self):
        self.assertEqual(T.normalise_model("rf"), "RandomForest")
        self.assertEqual(T.normalise_model("SVM"), "SVC")
        self.assertEqual(T.normalise_model("cnn"), "EEGNet (CNN)")

    def test_unknown_model_raises(self):
        with self.assertRaises(ValueError):
            T.normalise_model("logistic regression")

    def test_combination_is_canonical(self):
        self.assertEqual(T.normalise_combination("alpha theta beta"), "Theta+Alpha+Beta")
        self.assertEqual(T.normalise_combination("Gamma+Delta"), "Delta+Gamma")

    def test_unknown_band_raises(self):
        with self.assertRaises(ValueError):
            T.normalise_combination("theta+mu")


class TestEpochLevel(unittest.TestCase):
    def test_epoch_model_results_are_epoch_units(self):
        r = T.epoch_model_results("RandomForest")
        self.assertEqual(r["level"], "epoch")
        self.assertEqual(r["unit"], "epoch")
        self.assertEqual(r["n_test_units"], 2191)

    def test_epoch_model_result_values_match_method_sheet(self):
        self.assertAlmostEqual(T.epoch_model_results("RandomForest")["test"]["accuracy"], 0.6006, places=4)
        self.assertAlmostEqual(T.epoch_model_results("SVC")["test"]["auc"], 0.7024, places=4)

    def test_eegnet_epoch_has_search_warning_and_config(self):
        r = T.epoch_model_results("EEGNet")
        self.assertIn("noise", r["hyperparameters"]["selected"])
        self.assertTrue(any("search" in w for w in r["warnings"]))

    def test_epoch_ablation_returns_only_epoch_metrics(self):
        r = T.epoch_ablation("RandomForest")
        self.assertEqual(r["unit"], "epoch")
        for row in r["results"]:
            self.assertTrue(row["metrics"])
            for key in row["metrics"]:
                self.assertNotIn("Subject", key)

    def test_epoch_ablation_value_matches_loader(self):
        r = T.epoch_ablation("rf", "theta alpha beta")
        self.assertEqual(r["results"][0]["band_combination"], "Theta+Alpha+Beta")
        pkg = T._package()
        src = pkg.ablation[T.ABLATION_FILES["RandomForest"]["epoch"]]
        expected = src[src["Band Combination"] == "Theta+Alpha+Beta"]["Test Epoch Acc"].iloc[0]
        self.assertAlmostEqual(r["results"][0]["metrics"]["Test Epoch Acc"], round(expected, 4), places=4)

    def test_knn_and_eegnet_have_no_ablation(self):
        for model in ("KNN", "EEGNet"):
            with self.assertRaises(ValueError):
                T.epoch_ablation(model)


class TestSubjectLevel(unittest.TestCase):
    def test_subject_model_results_are_session_units(self):
        r = T.subject_model_results("XGBoost")
        self.assertEqual(r["level"], "session")
        self.assertEqual(r["unit"], "session")
        self.assertEqual(r["n_test_units"], 30)
        self.assertAlmostEqual(r["test"]["accuracy"], 0.70, places=4)

    def test_subject_ablation_returns_only_subject_metrics(self):
        r = T.subject_ablation("SVC")
        self.assertEqual(r["unit"], "session")
        for row in r["results"]:
            for key in row["metrics"]:
                self.assertIn("Subject", key)

    def test_subject_ablation_value_matches_loader(self):
        r = T.subject_ablation("XGBoost", "theta gamma")
        pkg = T._package()
        src = pkg.ablation[T.ABLATION_FILES["XGBoost"]["session"]]
        expected = src[src["Band Combination"] == "Theta+Gamma"]["Test Subject Acc"].iloc[0]
        self.assertAlmostEqual(r["results"][0]["metrics"]["Test Subject Acc"], round(expected, 4), places=4)

    def test_knn_has_no_subject_ablation(self):
        with self.assertRaises(ValueError):
            T.subject_ablation("KNN")


class TestNoMixing(unittest.TestCase):
    def test_levels_use_separate_test_sizes(self):
        self.assertEqual(T.epoch_model_results("SVC")["n_test_units"], 2191)
        self.assertEqual(T.subject_model_results("SVC")["n_test_units"], 30)

    def test_both_levels_exist_for_every_processing_model(self):
        for model in ("RandomForest", "XGBoost", "SVC", "KNN", "EEGNet"):
            self.assertEqual(T.epoch_model_results(model)["unit"], "epoch")
            self.assertEqual(T.subject_model_results(model)["unit"], "session")

    def test_processing_test_sizes_match_constants(self):
        table = T._package().processing
        self.assertTrue((table[table["level"] == "epoch"]["test_n_units"] == T.TEST_EPOCHS).all())
        self.assertTrue((table[table["level"] == "session"]["test_n_units"] == T.TEST_SESSIONS).all())

    def test_every_result_carries_a_warning(self):
        for r in (T.epoch_model_results("KNN"), T.subject_model_results("KNN"),
                  T.epoch_ablation("SVC"), T.subject_ablation("RandomForest")):
            self.assertTrue(r["warnings"])

    def test_registry_lists_four_tools(self):
        self.assertEqual(set(T.TOOLS), {"epoch_model_results", "epoch_ablation",
                                        "subject_model_results", "subject_ablation"})


if __name__ == "__main__":
    unittest.main()
