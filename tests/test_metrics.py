import unittest
from evaluate import metrics


class MetricTests(unittest.TestCase):
    def test_known_confusion_matrix(self):
        result = metrics(tp=8, tn=9, fp=1, fn=2)
        self.assertAlmostEqual(result["accuracy"], 0.85)
        self.assertAlmostEqual(result["precision_artificial"], 8 / 9)
        self.assertAlmostEqual(result["recall_artificial"], 0.8)
        self.assertAlmostEqual(result["f1_artificial"], 16 / 19)
        self.assertAlmostEqual(result["specificity"], 0.9)

    def test_undefined_metrics(self):
        result = metrics(tp=0, tn=0, fp=0, fn=0)
        self.assertTrue(all(v is None for v in result.values()))
