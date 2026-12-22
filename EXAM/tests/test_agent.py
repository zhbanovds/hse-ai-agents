"""Offline tests of the Function Calling protocol and limits."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import pandas as pd

from agent import run_agent


def response(content=None, calls=None, reasoning=None):
    message = SimpleNamespace(content=content, tool_calls=calls, reasoning_content=reasoning)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


def call(name, arguments, identifier="call_1"):
    return SimpleNamespace(id=identifier, function=SimpleNamespace(name=name, arguments=arguments))


class AgentTests(unittest.TestCase):
    def setUp(self):
        self.client = Mock()
        self.data = pd.DataFrame({"revenue": [2, 3]})

    def test_protocol_and_errors(self):
        self.client.chat.completions.create.side_effect = [
            response(calls=[call("get_dataset_info", "{}")], reasoning="check columns"),
            response(calls=[call("unknown", "{}", "call_2"), call("filter_data", "{", "call_3")]),
            response(content="Готово"),
        ]
        result = run_agent("Проверь данные", self.data, client=self.client)
        self.assertEqual(result["answer"], "Готово")
        self.assertEqual([t["status"] for t in result["trace"]], ["ok", "error", "error"])
        self.assertEqual(result["history"][2]["reasoning_content"], "check columns")
        self.assertEqual([m["tool_call_id"] for m in result["history"] if m["role"] == "tool"],
                         ["call_1", "call_2", "call_3"])

    def test_model_limit(self):
        self.client.chat.completions.create.return_value = response(calls=[call("get_dataset_info", "{}")])
        result = run_agent("Проверь", self.data, client=self.client)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(result["model_calls"], 6)

    def test_tool_limit(self):
        self.client.chat.completions.create.return_value = response(calls=[
            call("get_dataset_info", "{}", str(i)) for i in range(13)
        ])
        result = run_agent("Проверь", self.data, client=self.client)
        self.assertEqual(result["status"], "limit")
        self.assertEqual(len(result["trace"]), 12)
        self.assertEqual(len([m for m in result["history"] if m["role"] == "tool"]), 13)


if __name__ == "__main__":
    unittest.main()
