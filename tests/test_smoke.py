"""Smoke test — verifies that the hand_track package imports correctly.

This is a temporary placeholder for Day 1 so that CI (pytest) has
something to run. Real tests (angle computation, distance computation,
normalization correctness) are added in subsequent development days
(see tests/test_features.py, tests/test_normalization.py).
"""

import hand_track


def test_package_imports() -> None:
    """The hand_track package must import without errors."""
    assert hand_track is not None
