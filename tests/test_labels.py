import unittest

from labels import classify_label, interpret_label


class LabelTests(unittest.TestCase):
    def test_default_model_labels(self):
        self.assertEqual(classify_label("artificial"), "artificial")
        self.assertEqual(classify_label("human"), "human")

    def test_normalization(self):
        self.assertEqual(classify_label(" AI-generated "), "artificial")
        self.assertEqual(classify_label("camera_captured"), "human")

    def test_ambiguous_labels_are_not_interpreted(self):
        for label in ("painting", "not AI", "AI or human", "LABEL_0", "uncertain", ""):
            with self.subTest(label=label):
                self.assertIsNone(classify_label(label))
                self.assertIn("(unmapped)", interpret_label(label))


if __name__ == "__main__":
    unittest.main()
