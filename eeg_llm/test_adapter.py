"""Tests for adapter.py. The HTTP layer is replaced by a scripted transport,
so these run without Ollama. Run from the eeg_llm folder:
    py -3.12 -m unittest test_adapter -v

A live test runs only when OLLAMA_LIVE=1 is set and the model is pulled.
"""
import os
import unittest

import adapter as AD
import agent as A


class ScriptedPost:
    """Stands in for the HTTP POST. Returns scripted replies and records payloads."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, url, payload, timeout):
        self.calls.append({"url": url, "payload": payload, "timeout": timeout})
        return self.replies.pop(0)


def ollama_reply(content=None, tool_calls=None):
    msg = {"role": "assistant", "content": content or ""}
    if tool_calls is not None:
        msg["tool_calls"] = tool_calls
    return {"message": msg, "done": True}


class TestRequestFormat(unittest.TestCase):
    def test_request_goes_to_chat_endpoint_without_streaming(self):
        post = ScriptedPost([ollama_reply("ok")])
        AD.OllamaModel(post=post).respond("SYS", [{"role": "user", "content": "hi"}], [])
        self.assertEqual(post.calls[0]["url"], "http://localhost:11434/api/chat")
        self.assertFalse(post.calls[0]["payload"]["stream"])

    def test_system_prompt_is_first_message(self):
        post = ScriptedPost([ollama_reply("ok")])
        AD.OllamaModel(post=post).respond("SYS", [{"role": "user", "content": "hi"}], [])
        msgs = post.calls[0]["payload"]["messages"]
        self.assertEqual(msgs[0], {"role": "system", "content": "SYS"})
        self.assertEqual(msgs[1], {"role": "user", "content": "hi"})

    def test_tools_are_sent_as_function_schemas(self):
        post = ScriptedPost([ollama_reply("ok")])
        AD.OllamaModel(post=post).respond("S", [], A.TOOL_SCHEMAS)
        tools = post.calls[0]["payload"]["tools"]
        self.assertEqual(len(tools), 4)
        self.assertEqual(tools[0]["type"], "function")
        self.assertEqual(tools[0]["function"]["name"], "epoch_model_results")
        self.assertIn("parameters", tools[0]["function"])

    def test_temperature_zero_is_default(self):
        post = ScriptedPost([ollama_reply("ok")])
        AD.OllamaModel(post=post).respond("S", [], [])
        self.assertEqual(post.calls[0]["payload"]["options"]["temperature"], 0)


class TestReplyParsing(unittest.TestCase):
    def test_plain_text_reply(self):
        turn = AD.OllamaModel(post=ScriptedPost([ollama_reply("hello")])).respond("S", [], [])
        self.assertEqual(turn, {"text": "hello", "tool_calls": []})

    def test_tool_call_with_object_arguments(self):
        reply = ollama_reply(tool_calls=[{"function": {"name": "epoch_model_results",
                                                       "arguments": {"model": "SVC"}}}])
        turn = AD.OllamaModel(post=ScriptedPost([reply])).respond("S", [], [])
        self.assertEqual(turn["tool_calls"], [{"id": "call_1_0", "name": "epoch_model_results",
                                               "input": {"model": "SVC"}}])

    def test_tool_call_with_string_arguments_is_decoded(self):
        reply = ollama_reply(tool_calls=[{"function": {"name": "subject_ablation",
                                                       "arguments": '{"model": "XGBoost"}'}}])
        turn = AD.OllamaModel(post=ScriptedPost([reply])).respond("S", [], [])
        self.assertEqual(turn["tool_calls"][0]["input"], {"model": "XGBoost"})

    def test_invalid_string_arguments_raise(self):
        reply = ollama_reply(tool_calls=[{"function": {"name": "x", "arguments": "{not json"}}])
        with self.assertRaises(AD.AdapterError):
            AD.OllamaModel(post=ScriptedPost([reply])).respond("S", [], [])

    def test_ollama_error_field_raises(self):
        with self.assertRaises(AD.AdapterError):
            AD.OllamaModel(post=ScriptedPost([{"error": "model not found"}])).respond("S", [], [])

    def test_call_ids_are_unique_across_turns(self):
        reply = ollama_reply(tool_calls=[{"function": {"name": "a", "arguments": {}}}])
        post = ScriptedPost([reply, reply])
        model = AD.OllamaModel(post=post)
        first = model.respond("S", [], [])["tool_calls"][0]["id"]
        second = model.respond("S", [], [])["tool_calls"][0]["id"]
        self.assertNotEqual(first, second)


class TestMessageTranslation(unittest.TestCase):
    def test_tool_result_gets_the_tool_name(self):
        history = [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "c1", "name": "epoch_model_results", "input": {"model": "SVC"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "{}"},
        ]
        msgs = AD._to_ollama_messages("S", history)
        self.assertEqual(msgs[2]["tool_calls"][0]["function"],
                         {"name": "epoch_model_results", "arguments": {"model": "SVC"}})
        self.assertEqual(msgs[3], {"role": "tool", "content": "{}", "tool_name": "epoch_model_results"})

    def test_unknown_role_raises(self):
        with self.assertRaises(AD.AdapterError):
            AD._to_ollama_messages("S", [{"role": "system", "content": "x"}])


class TestLoopWithAdapter(unittest.TestCase):
    def test_full_loop_through_adapter_and_scripted_transport(self):
        post = ScriptedPost([
            ollama_reply(tool_calls=[{"function": {"name": "epoch_model_results",
                                                   "arguments": {"model": "RandomForest"}}}]),
            ollama_reply("RandomForest epoch test accuracy is 0.6006."),
        ])
        result = A.run_agent("RandomForest epoch accuracy?", AD.OllamaModel(post=post))
        self.assertEqual(result["stopped_reason"], "answered")
        self.assertTrue(result["trace"][0]["ok"])
        self.assertEqual(result["warnings"], [])
        # the second request must carry the tool result, labelled with the tool name
        second = post.calls[1]["payload"]["messages"]
        self.assertEqual(second[-1]["role"], "tool")
        self.assertEqual(second[-1]["tool_name"], "epoch_model_results")

    def test_unreachable_server_is_reported_clearly(self):
        def refuse(url, payload, timeout):
            raise AD.AdapterError("could not reach Ollama at http://localhost:11434/api/chat: refused")
        with self.assertRaisesRegex(AD.AdapterError, "could not reach Ollama"):
            A.run_agent("q", AD.OllamaModel(post=refuse))


class TestReadiness(unittest.TestCase):
    def test_ready_when_model_is_pulled(self):
        get = lambda url, timeout: {"models": [{"name": "qwen2.5:14b"}]}
        ok, msg = AD.ollama_ready("qwen2.5:14b", get=get)
        self.assertTrue(ok)

    def test_not_ready_when_model_missing(self):
        get = lambda url, timeout: {"models": []}
        ok, msg = AD.ollama_ready("qwen2.5:14b", get=get)
        self.assertFalse(ok)
        self.assertIn("ollama pull qwen2.5:14b", msg)

    def test_not_ready_when_server_down(self):
        def down(url, timeout):
            raise AD.AdapterError("could not reach Ollama")
        ok, msg = AD.ollama_ready("qwen2.5:14b", get=down)
        self.assertFalse(ok)


@unittest.skipUnless(os.environ.get("OLLAMA_LIVE") == "1", "set OLLAMA_LIVE=1 to call the real model")
class TestLive(unittest.TestCase):
    def test_real_model_calls_the_epoch_tool(self):
        model = AD.OllamaModel()
        ok, msg = AD.ollama_ready(model.model, model.host)
        self.assertTrue(ok, msg)
        result = A.run_agent("What is the test accuracy of the RandomForest model at epoch level?", model)
        print("\nLIVE ANSWER:", result["answer"])
        print("LIVE TRACE:", [(t["tool"], t["input"], t["ok"]) for t in result["trace"]])
        print("LIVE WARNINGS:", result["warnings"])
        self.assertIn("epoch_model_results", [t["tool"] for t in result["trace"]])


if __name__ == "__main__":
    unittest.main()
