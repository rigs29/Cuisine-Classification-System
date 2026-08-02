"""
Unit tests for the preprocessing module.
"""
import os
import sys
import unittest
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd
from src import config


class TestPreprocessingPaths(unittest.TestCase):
    """Verify that preprocessing paths resolve correctly."""

    def test_raw_dir_exists(self):
        self.assertTrue(os.path.exists(config.RAW_DIR))

    def test_processed_dir_exists(self):
        self.assertTrue(os.path.exists(config.PROCESSED_DIR))

    def test_preprocessed_filename_defined(self):
        self.assertTrue(len(config.PREPROCESSED_FILENAME) > 0)


class TestPreprocessingLogic(unittest.TestCase):
    """Test the primary-cuisine extraction logic."""

    def test_primary_cuisine_extraction(self):
        """'North Indian, Chinese' -> 'North Indian'"""
        series = pd.Series(["North Indian, Chinese", "Italian, Pizza", "Japanese"])
        primary = series.str.split(",").str[0].str.strip()
        self.assertEqual(primary.iloc[0], "North Indian")
        self.assertEqual(primary.iloc[1], "Italian")
        self.assertEqual(primary.iloc[2], "Japanese")


if __name__ == "__main__":
    unittest.main()
