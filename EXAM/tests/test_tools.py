"""Offline tests for read-only data tools."""

import unittest
from pathlib import Path

import pandas as pd

from tools import execute_tool


class ToolTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "category": ["A", "B", "A"], "quantity": [2, 0, 3],
            "revenue": [20, 0, 45],
        })
        self.original = self.data.copy(deep=True)

    def tearDown(self):
        pd.testing.assert_frame_equal(self.data, self.original)

    def call(self, name, **arguments):
        return execute_tool(self.data, name, arguments)

    def test_aggregation(self):
        result = self.call("aggregate_data", group_by=["category"], column="revenue", operation="sum")
        self.assertEqual(result["result"]["rows"], [{"category": "A", "value": 65}, {"category": "B", "value": 0}])

    def test_filter(self):
        result = self.call("filter_data", conditions=[{"column": "quantity", "operator": "gt", "value": 0}], limit=1)
        self.assertEqual(result["result"]["matched_rows"], 2)
        self.assertEqual(len(result["result"]["rows"]), 1)
        self.assertEqual(result["result"]["returned_rows"], 1)
        self.assertTrue(result["result"]["truncated"])

    def test_zero_sales_full_aggregation(self):
        data = pd.read_csv(Path(__file__).resolve().parents[1] / "data" / "sales.csv")
        original = data.copy(deep=True)
        conditions = [{"column": "quantity", "operator": "eq", "value": 0}]
        preview = execute_tool(data, "filter_data", {"conditions": conditions, "limit": 2})["result"]
        self.assertEqual(preview["matched_rows"], 18)
        self.assertEqual(preview["returned_rows"], 2)
        self.assertTrue(preview["truncated"])
        arguments = {"group_by": ["category"], "column": "quantity", "operation": "count",
                     "conditions": conditions}
        full = execute_tool(data, "aggregate_data", arguments)["result"]
        self.assertEqual({row["category"]: row["value"] for row in full["rows"]},
                         {"инвентарь": 9, "одежда": 6, "тренажёры": 2, "обувь": 1})
        self.assertEqual(full["matched_rows"], 18)
        self.assertEqual(full["returned_groups"], 4)
        self.assertFalse(full["truncated"])
        partial = execute_tool(data, "aggregate_data", {**arguments, "limit": 2})["result"]
        self.assertEqual(partial["total_groups"], 4)
        self.assertEqual(partial["returned_groups"], 2)
        self.assertTrue(partial["truncated"])
        pd.testing.assert_frame_equal(data, original)

    def test_full_preview_metadata(self):
        result = self.call("filter_data", conditions=[{"column": "quantity", "operator": "ge", "value": 0}])["result"]
        self.assertEqual(result["matched_rows"], result["returned_rows"])
        self.assertFalse(result["truncated"])

    def test_missing_column(self):
        self.assertEqual(self.call("get_summary_statistics", columns=["profit"])["status"], "error")

    def test_invalid_arguments(self):
        cases = [
            ("aggregate_data", {"group_by": ["category"], "column": "revenue", "operation": "delete"}),
            ("filter_data", {"conditions": [{"column": "quantity", "operator": "eq", "value": "zero"}]}),
            ("get_unique_values", {"column": "category", "limit": -1}),
            ("get_summary_statistics", {"columns": ["category"]}),
            ("get_dataset_info", {"unknown": True}),
            ("delete_file", {}),
        ]
        for name, args in cases:
            with self.subTest(name=name, args=args):
                self.assertEqual(self.call(name, **args)["status"], "error")

    def test_info(self):
        result = self.call("get_dataset_info")["result"]
        self.assertEqual(result["rows"], 3)
        self.assertEqual(result["missing"]["category"], 0)

    def test_summary(self):
        self.assertEqual(self.call("get_summary_statistics", columns=["revenue"])["result"]["statistics"][0]["sum"], 65)

    def test_unique(self):
        result = self.call("get_unique_values", column="category", limit=1)["result"]
        self.assertEqual(result["values"], ["A"])
        self.assertEqual(result["returned_values"], 1)
        self.assertEqual(result["total_unique"], 2)
        self.assertTrue(result["truncated"])


if __name__ == "__main__":
    unittest.main()
