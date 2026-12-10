"""Unit tests for ReliabilityPrior's `mode` ablation switch (paper's config B/C)."""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.reliability import ReliabilityPrior


def _random_inputs(seed=0):
    g = torch.Generator().manual_seed(seed)
    valid = (torch.rand(2, 1, 16, 16, generator=g) > 0.3).float()
    ir = torch.rand(2, 1, 16, 16, generator=g)
    return valid, ir


def test_default_mode_is_full():
    assert ReliabilityPrior().mode == "full"


def test_mode_full_matches_pre_ablation_formula():
    """Regression: mode='full' must reproduce the exact pre-ablation formula."""
    valid, ir = _random_inputs()
    prior = ReliabilityPrior(mode="full")
    R = prior(valid, ir)

    def _smoothstep(edge0, edge1, x):
        t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)

    high = 1.0 - _smoothstep(prior.sat_high - prior.sat_margin, prior.sat_high, ir)
    low = _smoothstep(prior.low_thresh, prior.low_thresh + prior.low_margin, ir)
    R_ref = valid * high * low
    assert torch.allclose(R, R_ref)


def test_mode_ones_ignores_valid_and_ir():
    valid, ir = _random_inputs()
    R = ReliabilityPrior(mode="ones")(valid, ir)
    assert torch.equal(R, torch.ones_like(valid))
    # even with an all-invalid mask, "ones" must still return all-ones
    R2 = ReliabilityPrior(mode="ones")(torch.zeros_like(valid), ir)
    assert torch.equal(R2, torch.ones_like(valid))


def test_mode_valid_returns_mask_verbatim():
    valid, ir = _random_inputs()
    R = ReliabilityPrior(mode="valid")(valid, ir)
    assert torch.equal(R, valid)


def test_invalid_mode_rejected_at_construction():
    with pytest.raises(ValueError, match="mode must be one of"):
        ReliabilityPrior(mode="bogus")


def test_all_modes_stay_in_unit_interval_and_zero_on_invalid_for_full():
    valid, ir = _random_inputs()
    for mode in ("full", "valid", "ones"):
        R = ReliabilityPrior(mode=mode)(valid, ir)
        assert R.min() >= 0.0 and R.max() <= 1.0
    # "full" and "valid" both must be 0 wherever the sensor itself is invalid
    for mode in ("full", "valid"):
        R = ReliabilityPrior(mode=mode)(valid, ir)
        assert torch.all(R[valid == 0.0] == 0.0)
