#!/usr/bin/env python3
"""Convert the final N GUIDE probability rows into ordered batch JSON.

The feature CSV defines both N and the expected sample order. The full GUIDE
input is checked as a second guard against accidentally reading the wrong rows.
Only the Python standard library is required.
"""

import csv
import json
import math
import os
import re
import sys


def parse_args():
    if len(sys.argv) != 5:
        raise SystemExit(
            "Usage: parse_guide_batch.py <identification_prob.txt> "
            "<full_guide_data.tsv> <features.csv> <predictions.json>")
    return sys.argv[1:]


def main():
    probability_path, guide_data_path, feature_path, output_path = parse_args()
    with open(feature_path, newline="") as fh:
        feature_rows = list(csv.DictReader(fh))
    if not feature_rows:
        raise ValueError("The batch feature CSV contains no samples.")
    sample_names = [row["sample_name"] for row in feature_rows]
    n_samples = len(sample_names)

    with open(guide_data_path, newline="") as fh:
        guide_rows = list(csv.DictReader(fh, delimiter="\t"))
    if len(guide_rows) < n_samples:
        raise ValueError("The GUIDE input has fewer rows than the feature CSV.")
    guide_names = [row["sample_name"] for row in guide_rows[-n_samples:]]
    if guide_names != sample_names:
        raise ValueError("The final GUIDE rows do not match the feature sample order.")

    with open(probability_path) as fh:
        lines = [line for line in fh.read().splitlines() if line.strip()]
    if len(lines) < n_samples + 1:
        raise ValueError("GUIDE did not emit enough probability records.")
    header = lines[0].split()
    records = [line.split() for line in lines[-n_samples:]]

    predictions = []
    for sample_name, fields in zip(sample_names, records):
        if len(fields) != len(header):
            raise ValueError(f"Malformed GUIDE probability row for {sample_name}.")
        probabilities = {}
        for index, name in enumerate(header):
            match = re.search(r'P\("?([^")]+?)"?\)', name)
            if match:
                value = float(fields[index])
                if not math.isfinite(value):
                    raise ValueError(f"Non-finite probability for {sample_name}.")
                probabilities[match.group(1)] = value
        if not probabilities:
            raise ValueError("No class-probability columns found in GUIDE output.")
        top3 = sorted(probabilities.items(), key=lambda item: -item[1])[:3]
        predictions.append({
            "sample_name": sample_name,
            # Match the existing unknown-sample workflow: report the largest
            # class probability as the best prediction.
            "predicted": top3[0][0],
            "probability": top3[0][1],
            "top3": [[name, probability] for name, probability in top3],
            "guide_predicted": fields[-2].strip('"'),
        })

    parent = os.path.dirname(os.path.abspath(output_path))
    os.makedirs(parent, exist_ok=True)
    temporary = output_path + ".tmp"
    try:
        with open(temporary, "w") as fh:
            json.dump(predictions, fh, indent=2, allow_nan=False)
            fh.write("\n")
        os.replace(temporary, output_path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)

    print("=== Batch predictions (top-3 class probabilities) ===")
    for prediction in predictions:
        top = "; ".join(f"{name}={probability:.4f}"
                        for name, probability in prediction["top3"])
        print(f"  {prediction['sample_name']}: {prediction['predicted']} ({top})")
    print(f"Parsed {len(predictions)} batch predictions in manifest order.")


if __name__ == "__main__":
    main()
