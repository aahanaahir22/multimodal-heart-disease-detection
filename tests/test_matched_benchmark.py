import unittest

import pandas as pd

from src.matched_benchmark import benchmark


class MatchedBenchmarkTests(unittest.TestCase):
    def setUp(self):
        labels = [0, 1, 2] * 12
        self.cohort = pd.DataFrame({
            "sample_id": [f"sample-{i}" for i in range(len(labels))],
            "patient_id": [f"patient-{i}" for i in range(len(labels))],
            "split": "test",
            "true_class": labels,
        })
        self.predictions = self.cohort.drop(columns="patient_id").copy()
        for i, name in enumerate(("Reduced", "Mildly Reduced", "Normal")):
            self.predictions[f"score_{name}"] = [0.8 if y == i else 0.1 for y in labels]

    def test_reorders_and_uses_paired_bootstrap(self):
        result = benchmark("echo", self.cohort, self.predictions,
                           self.predictions.iloc[::-1], iterations=100)
        self.assertEqual(result["paired_delta"], 0)
        self.assertEqual(result["bootstrap_95"]["interval"], [0, 0])
        self.assertEqual(result["n_patients"], 36)

    def test_rejects_missing_sample(self):
        with self.assertRaisesRegex(ValueError, "cohort mismatch"):
            benchmark("echo", self.cohort, self.predictions, self.predictions.iloc[:-1])

    def test_rejects_duplicate_sample(self):
        changed = pd.concat([self.predictions, self.predictions.iloc[:1]])
        with self.assertRaisesRegex(ValueError, "duplicate sample IDs"):
            benchmark("echo", self.cohort, self.predictions, changed)

    def test_rejects_mismatched_label(self):
        changed = self.predictions.copy()
        changed.loc[0, "true_class"] = 1
        with self.assertRaisesRegex(ValueError, "labels disagree"):
            benchmark("echo", self.cohort, self.predictions, changed)

    def test_rejects_patient_leakage(self):
        cohort = self.cohort.copy()
        cohort.loc[0, "split"] = "val"
        cohort.loc[1, "patient_id"] = cohort.loc[0, "patient_id"]
        with self.assertRaisesRegex(ValueError, "Patient overlap"):
            benchmark("echo", cohort, self.predictions, self.predictions)

    def test_withholds_interval_for_small_cohort(self):
        result = benchmark("echo", self.cohort.iloc[:15], self.predictions.iloc[:15],
                           self.predictions.iloc[:15], iterations=100)
        self.assertIsNone(result["bootstrap_95"]["interval"])


if __name__ == "__main__":
    unittest.main()
