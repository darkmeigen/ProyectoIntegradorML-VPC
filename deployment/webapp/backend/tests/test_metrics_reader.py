import unittest
from pathlib import Path
import json
import pandas as pd
import numpy as np
import os

from utils.metrics_reader import read_metrics_artifact

class TestMetricsReader(unittest.TestCase):
    def setUp(self):
        self.test_dir = Path("test_metrics_data")
        self.test_dir.mkdir(exist_ok=True)
        
        # Valid JSON
        self.json_path = self.test_dir / "valid.json"
        with open(self.json_path, "w") as f:
            json.dump({"accuracy": 0.95, "loss": 0.05}, f)
            
        # Valid CSV
        self.csv_path = self.test_dir / "valid.csv"
        pd.DataFrame([{"seed": 42, "f1": 0.8}, {"seed": 52, "f1": 0.9}]).to_csv(self.csv_path, index=False)
        
        # TXT
        self.txt_path = self.test_dir / "valid.txt"
        with open(self.txt_path, "w") as f:
            f.write("Some text report")
            
        # CSV with NaN
        self.csv_nan_path = self.test_dir / "nan.csv"
        pd.DataFrame([{"seed": 42, "val": np.nan}, {"seed": 52, "val": np.inf}]).to_csv(self.csv_nan_path, index=False)
        
        # Empty File
        self.empty_path = self.test_dir / "empty.json"
        with open(self.empty_path, "w") as f:
            pass
            
        # Unsupported
        self.unsupported_path = self.test_dir / "data.xyz"
        with open(self.unsupported_path, "w") as f:
            f.write("xyz")

    def tearDown(self):
        for f in self.test_dir.glob("*"):
            f.unlink()
        self.test_dir.rmdir()

    def test_json_valid(self):
        res = read_metrics_artifact(self.json_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["format"], "json")
        self.assertEqual(res["records"]["accuracy"], 0.95)

    def test_csv_valid(self):
        res = read_metrics_artifact(self.csv_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["format"], "csv")
        self.assertEqual(len(res["records"]), 2)
        self.assertEqual(res["records"][0]["seed"], 42)

    def test_txt_valid(self):
        res = read_metrics_artifact(self.txt_path)
        self.assertTrue(res["success"])
        self.assertEqual(res["format"], "txt")
        self.assertEqual(res["records"]["content"], "Some text report")

    def test_csv_nan(self):
        res = read_metrics_artifact(self.csv_nan_path)
        self.assertTrue(res["success"])
        self.assertIsNone(res["records"][0]["val"])
        self.assertIsNone(res["records"][1]["val"])

    def test_empty_json(self):
        res = read_metrics_artifact(self.empty_path)
        self.assertFalse(res["success"])
        self.assertIn("JSON Decode Error", res["error"])

    def test_nonexistent(self):
        res = read_metrics_artifact("does_not_exist.json")
        self.assertFalse(res["success"])
        self.assertEqual(res["error"], "File does not exist")

    def test_unsupported(self):
        res = read_metrics_artifact(self.unsupported_path)
        self.assertFalse(res["success"])
        self.assertIn("Unsupported extension", res["error"])

if __name__ == "__main__":
    unittest.main()
