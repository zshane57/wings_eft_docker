#!/usr/bin/env python3
"""Dependency-free fixture tests for parse_guide_batch.py."""

import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

APP = Path(__file__).resolve().parent
PARSER = APP / "parse_guide_batch.py"


class GuideBatchParserTest(unittest.TestCase):
    def make_inputs(self, root):
        feature_path = root / "features.csv"
        with feature_path.open("w", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["sample_name", "species", "family", "dm-LD1"])
            writer.writerow(["alpha", "C.vicina", "Calliphoridae", 1.0])
            writer.writerow(["beta", "C.vicina", "Calliphoridae", 2.0])

        guide_path = root / "guide.tsv"
        with guide_path.open("w", newline="") as fh:
            writer = csv.writer(fh, delimiter="\t")
            writer.writerow(["sample_name", "dm-LD1", "weight"])
            writer.writerow(["training", 0.0, 1])
            writer.writerow(["alpha", 1.0, 0])
            writer.writerow(["beta", 2.0, 0])

        probability_path = root / "prob.txt"
        probability_path.write_text(
            'id P("C.vicina") P("B.karnyi") P("Ch.albiceps") predicted observed\n'
            "1 0.10 0.70 0.20 B.karnyi C.vicina\n"
            "2 0.60 0.30 0.10 C.vicina C.vicina\n")
        return probability_path, guide_path, feature_path

    def run_parser(self, root):
        probability, guide, features = self.make_inputs(root)
        output = root / "predictions.json"
        completed = subprocess.run(
            [sys.executable, str(PARSER), str(probability), str(guide),
             str(features), str(output)],
            capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(output.read_text())

    def test_ordered_predictions_and_probabilities(self):
        with tempfile.TemporaryDirectory() as tmp:
            predictions = self.run_parser(Path(tmp))
        self.assertEqual([row["sample_name"] for row in predictions], ["alpha", "beta"])
        self.assertEqual([row["predicted"] for row in predictions],
                         ["B.karnyi", "C.vicina"])
        self.assertEqual(predictions[0]["probability"], 0.7)
        self.assertEqual(predictions[0]["top3"][0], ["B.karnyi", 0.7])
        self.assertEqual(predictions[1]["top3"][0], ["C.vicina", 0.6])

    def test_rejects_feature_guide_order_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            probability, guide, features = self.make_inputs(root)
            with guide.open("a", newline="") as fh:
                fh.write("extra\t3.0\t0\n")
            completed = subprocess.run(
                [sys.executable, str(PARSER), str(probability), str(guide),
                 str(features), str(root / "out.json")],
                capture_output=True, text=True)
            self.assertNotEqual(completed.returncode, 0)
            self.assertIn("do not match", completed.stderr)


if __name__ == "__main__":
    unittest.main()
