from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_cylinder_residual import _nearest_depth_mode


def test_unimodal_matches_median():
    rng = np.random.default_rng(0)
    vals = 420.0 + rng.normal(0, 2.0, size=5000)
    d0 = _nearest_depth_mode(vals)
    assert abs(d0 - float(np.median(vals))) < 1.0


def test_minority_object_majority_background_picks_object():

    rng = np.random.default_rng(1)
    object_px = 420.0 + rng.normal(0, 2.0, size=4200)     # 42% of pixels, near
    background_px = 700.0 + rng.normal(0, 5.0, size=5800)  # 58% of pixels, far
    vals = np.concatenate([object_px, background_px])

    old_d0 = float(np.median(vals))
    new_d0 = _nearest_depth_mode(vals)

    assert abs(old_d0 - 700.0) < 20.0, "sanity: plain median should land near background"
    assert abs(new_d0 - 420.0) < 5.0, "fix should recover the near (object) peak"


def test_within_object_bimodal_picks_near_peak_not_valley():
    rng = np.random.default_rng(2)
    near = 363.0 + rng.normal(0, 2.0, size=3000)
    far = 429.0 + rng.normal(0, 2.0, size=2500)
    vals = np.concatenate([near, far])

    d0 = _nearest_depth_mode(vals)
    # d0 must land near one of the two real peaks, never in the sparse gap.
    assert min(abs(d0 - 363.0), abs(d0 - 429.0)) < 5.0
    assert d0 < 400.0, "must prefer the NEAREST significant peak"


def test_degenerate_all_equal_returns_that_value():
    vals = np.full(500, 450.0)
    assert _nearest_depth_mode(vals) == 450.0


def test_no_peak_clears_threshold_falls_back_to_median():
    rng = np.random.default_rng(3)
    vals = rng.uniform(300.0, 900.0, size=600)  # spread thin, no dominant bin
    d0 = _nearest_depth_mode(vals, min_frac=0.5)  # unreachable threshold
    assert d0 == float(np.median(vals))
