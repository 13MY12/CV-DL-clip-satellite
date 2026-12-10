"""Run with:  python -m pytest tests   (or simply: python tests/test_evaluate.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import category_from_filename, category_from_number
from src.evaluate import selftest


def test_metrics_on_known_cases():
    assert selftest(verbose=False)


def test_categories():
    assert category_from_filename("rsicd_images/airport_12.jpg") == "airport"
    assert category_from_filename("rsicd_images/00012.jpg") == "unknown"
    rule = {"first_id": 0, "block_size": 100, "classes": ["agricultural", "airplane"]}
    assert category_from_number("UCM_0.jpg", rule) == "agricultural"
    assert category_from_number("UCM_199.jpg", rule) == "airplane"
    assert category_from_number("UCM_250.jpg", rule) == "unknown"


if __name__ == "__main__":
    test_metrics_on_known_cases()
    test_categories()
    print("all tests passed")
