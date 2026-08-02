"""
Unit tests for the model modules.
"""
import os
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


class TestModelPaths(unittest.TestCase):
    """Verify that model paths resolve correctly."""

    def test_lr_model_filename_defined(self):
        self.assertTrue(len(config.LR_MODEL_FILENAME) > 0)

    def test_rf_model_filename_defined(self):
        self.assertTrue(len(config.RF_MODEL_FILENAME) > 0)

    def test_models_dir_exists(self):
        self.assertTrue(os.path.exists(config.MODELS_DIR))

    def test_visualizations_dir_exists(self):
        self.assertTrue(os.path.exists(config.VISUALIZATIONS_DIR))


class TestModelMetrics(unittest.TestCase):
    """Test that metric computation functions are importable."""

    def test_import_accuracy_score(self):
        from sklearn.metrics import accuracy_score
        self.assertTrue(callable(accuracy_score))

    def test_import_f1_score(self):
        from sklearn.metrics import f1_score
        self.assertTrue(callable(f1_score))

    def test_import_classification_report(self):
        from sklearn.metrics import classification_report
        self.assertTrue(callable(classification_report))


if __name__ == "__main__":
    unittest.main()
