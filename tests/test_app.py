"""
Unit tests for the Streamlit app module.
"""
import os
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config


class TestAppConfig(unittest.TestCase):
    """Verify that the app configuration is consistent."""

    def test_project_root_exists(self):
        self.assertTrue(os.path.exists(config.PROJECT_ROOT))

    def test_raw_data_filenames(self):
        from app import RAW_FILENAMES
        self.assertIn("Cognifyz Dataset.csv", RAW_FILENAMES)
        self.assertIn("Dataset.csv", RAW_FILENAMES)

    def test_numeric_features_defined(self):
        from app import NUMERIC_FEATURES
        self.assertIn("Longitude", NUMERIC_FEATURES)
        self.assertIn("Votes", NUMERIC_FEATURES)

    def test_categorical_features_defined(self):
        from app import CATEGORICAL_FEATURES
        self.assertIn("City", CATEGORICAL_FEATURES)
        self.assertIn("Currency", CATEGORICAL_FEATURES)

    def test_sanitize_function(self):
        from app import sanitize
        self.assertEqual(sanitize("City_New Delhi"), "City_New_Delhi")
        self.assertEqual(sanitize("Currency_US Dollar"), "Currency_US_Dollar")


if __name__ == "__main__":
    unittest.main()
