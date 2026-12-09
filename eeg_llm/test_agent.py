"""Tests for agent.py. Run from the eeg_llm folder:
    py -3.12 -m unittest test_agent -v
"""
import unittest

import agent as A
from tools import tools as T


class TestSchemas(unittest.TestCase):
    def test_one_schema_per_registered_tool(self):
        self.assertEqual(set(A.SCHEMA_BY_NAME), set(T.TOOLS))

    def test_schemas_have_description_and_parameters(self):
        for s in A.TOOL_SCHEMAS:
            self.assertTrue(s["description"])
            self.assertEqual(s["parameters"]["type"], "object")

    def test_model_enum_is_canonical_names(self):
        enum = A.SCHEMA_BY_NAME["epoch_model_results"]["parameters"]["properties"]["model"]["enum"]
        self.assertIn("EEGNet", enum)
        self.assertNotIn("cnn", enum)

    def test_ablation_schemas_exclude_knn_and_eegnet(self):
        for name in ("epoch_ablation", "subject_ablation"):
            enum = A.SCHEMA_BY_NAME[name]["parameters"]["properties"]["model"]["enum"]
            self.assertEqual(sorted(enum), ["RandomForest", "SVC", "XGBoost"])


class TestExecuteTool(unittest.TestCase):
    def test_unknown_tool_is_an_error_not_a_crash(self):
        out = A.execute_tool("delete_database", {})
        self.assertFalse(out["ok"])
        self.assertIn("unknown tool", out["error"])

    def test_missing_required_argument(self):
        out = A.execute_tool("epoch_model_results", {})
        self.assertFalse(out["ok"])
        self.assertIn("missing required argument 'model'", out["error"])

    def test_wrong_enum_value_is_rejected_before_running(self):
        out = A.execute_tool("epoch_model_results", {"model": "Transformer"})
        self.assertFalse(out["ok"])
        self.assertIn("must be one of", out["error"])

    def test_unknown_argument_is_rejected(self):
        out = A.execute_tool("epoch_model_results", {"model": "SVC", "level": "epoch"})
        self.assertFalse(out["ok"])

    def test_null_optional_argument_is_treated_as_omitted(self):
        out = A.execute_tool("epoch_ablation", {"model": "SVC", "combination": None})
        self.assertTrue(out["ok"])
        self.assertEqual(len(out["result"]["results"]), 26)

    def test_valid_call_returns_tool_result(self):
        out = A.execute_tool("subject_model_results", {"model": "XGBoost"})
        self.assertTrue(out["ok"])
        self.assertEqual(out["result"]["unit"], "session")

    def test_tool_level_error_is_returned_not_raised(self):
        out = A.execute_tool("epoch_ablation", {"model": "KNN"})  # KNN has no ablation
        self.assertFalse(out["ok"])


class TestLoop(unittest.TestCase):
    def test_answer_after_one_tool_call_is_grounded(self):
        model = A.FakeModel([
            A.call("epoch_model_results", {"model": "RandomForest"}),
            A.answer("The RandomForest epoch test accuracy is 0.6006 (2,191 epochs, FDR not applicable)."),
        ])
        result = A.run_agent("How does RandomForest do at epoch level?", model)
        self.assertEqual(result["stopped_reason"], "answered")
        self.assertEqual(len(result["trace"]), 1)
        self.assertTrue(result["trace"][0]["ok"])
        self.assertEqual(result["warnings"], [])

    def test_trace_records_input_and_output(self):
        model = A.FakeModel([A.call("subject_model_results", {"model": "SVC"}, "c7"),
                             A.answer("Session-level SVC test accuracy is 0.6667.")])
        result = A.run_agent("q", model)
        step = result["trace"][0]
        self.assertEqual(step["tool"], "subject_model_results")
        self.assertEqual(step["input"], {"model": "SVC"})
        self.assertEqual(step["output"]["n_test_units"], 30)

    def test_tool_error_goes_back_to_the_model_and_loop_continues(self):
        model = A.FakeModel([
            A.call("epoch_ablation", {"model": "KNN"}),
            A.answer("KNN has no band-combination ablation in the data."),
        ])
        result = A.run_agent("KNN ablation?", model)
        self.assertEqual(result["stopped_reason"], "answered")
        self.assertFalse(result["trace"][0]["ok"])
        self.assertIsNotNone(result["trace"][0]["error"])

    def test_loop_stops_at_max_steps(self):
        model = A.FakeModel([A.call("epoch_model_results", {"model": "SVC"}, f"c{i}")
                             for i in range(3)])
        result = A.run_agent("loop forever?", model, max_steps=3)
        self.assertEqual(result["stopped_reason"], "max_steps")
        self.assertEqual(model.turns_seen, 3)
        self.assertTrue(any("stopped" in w for w in result["warnings"]))

    def test_multiple_calls_in_one_turn_are_all_run(self):
        turn = {"text": None, "tool_calls": [
            {"id": "a", "name": "epoch_model_results", "input": {"model": "SVC"}},
            {"id": "b", "name": "subject_model_results", "input": {"model": "SVC"}},
        ]}
        model = A.FakeModel([turn, A.answer("Epoch SVC 0.6454; session SVC 0.6667.")])
        result = A.run_agent("compare levels", model)
        self.assertEqual([t["tool"] for t in result["trace"]],
                         ["epoch_model_results", "subject_model_results"])

    def test_epoch_and_subject_are_not_mixed_in_one_answer_source(self):
        model = A.FakeModel([A.call("epoch_model_results", {"model": "XGBoost"}),
                             A.answer("Epoch XGBoost test accuracy is 0.5952.")])
        result = A.run_agent("XGBoost epoch?", model)
        self.assertEqual(result["trace"][0]["output"]["unit"], "epoch")


class TestGroundingCheck(unittest.TestCase):
    def _trace_with(self, output):
        return [{"step": 1, "tool": "x", "input": {}, "ok": True, "output": output, "error": None}]

    def test_number_from_tool_result_is_grounded(self):
        w = A.check_answer("Accuracy is 0.6006.", self._trace_with({"test": {"accuracy": 0.6006}}))
        self.assertEqual(w, [])

    def test_percent_form_of_a_fraction_is_grounded(self):
        w = A.check_answer("Accuracy is 60.06%.", self._trace_with({"test": {"accuracy": 0.6006}}))
        self.assertEqual(w, [])

    def test_invented_number_is_flagged(self):
        w = A.check_answer("Accuracy is 0.9123.", self._trace_with({"test": {"accuracy": 0.6006}}))
        self.assertEqual(len(w), 1)
        self.assertIn("0.9123", w[0])

    def test_numbers_stated_without_any_tool_call_are_flagged(self):
        w = A.check_answer("Accuracy is 0.6006.", [])
        self.assertEqual(w, ["the answer states numbers but no tool call succeeded"])

    def test_small_counts_in_words_are_not_flagged(self):
        w = A.check_answer("One subject was excluded.", [])
        self.assertEqual(w, [])


class TestFakeModel(unittest.TestCase):
    def test_script_exhaustion_is_an_error(self):
        model = A.FakeModel([A.answer("done")])
        A.run_agent("q", model)
        with self.assertRaises(RuntimeError):
            A.run_agent("again", model)


if __name__ == "__main__":
    unittest.main()
