import unittest

from model_pipeline import predict_complaint


class ComplaintPipelineTests(unittest.TestCase):
    def test_rejects_empty_input(self):
        with self.assertRaises(ValueError):
            predict_complaint("  ")

    def test_uses_training_preprocessing(self):
        result = predict_complaint("There is incorrect information on my credit report.")
        self.assertEqual(result, "credit_reporting")


if __name__ == "__main__":
    unittest.main()
