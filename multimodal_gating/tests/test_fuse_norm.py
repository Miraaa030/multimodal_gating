"""Unit tests for models/fuse_norm.py (the fusion-normalisation fix)."""
from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.fuse_norm import (
    FuseNormAccumulator,
    compute_amaps,
    fuse,
    validate_fuse_norm,
)


def test_compute_amaps_shapes_and_r_weighting():
    B, C, h, w = 2, 8, 4, 4
    f_rgb = torch.randn(B, C, h, w)
    f_depth = torch.randn(B, C, h, w)
    f_rgb_hat = f_rgb + 1.0          # constant error -> mean over channels = 1.0
    f_depth_hat = f_depth + 2.0      # constant error -> mean over channels = 4.0 (squared)
    R = torch.zeros(B, 1, h, w)
    R[:, :, 0, 0] = 1.0              # only one pixel reliable

    amap_rgb, amap_d = compute_amaps(f_rgb, f_depth, f_rgb_hat, f_depth_hat, R)
    assert amap_rgb.shape == (B, 1, h, w)
    assert amap_d.shape == (B, 1, h, w)
    assert torch.allclose(amap_rgb, torch.full((B, 1, h, w), 1.0))
    # amap_d must be zero everywhere R=0, and R*4.0 where R=1
    assert torch.all(amap_d[:, :, 1:, :] == 0)
    assert torch.allclose(amap_d[:, :, 0, 0], torch.full((B,), 4.0))


def test_accumulator_matches_closed_form_mean_std():
    torch.manual_seed(0)
    rgb = torch.randn(1000)
    d = torch.randn(1000) * 3.0 + 5.0

    acc = FuseNormAccumulator()
    # feed in chunks to exercise streaming accumulation
    for i in range(0, 1000, 137):
        acc.update(rgb[i:i + 137].view(1, 1, -1, 1), d[i:i + 137].view(1, 1, -1, 1))
    stats = acc.finalize()

    assert stats["rgb_mean"] == pytest.approx(rgb.mean().item(), abs=1e-5)
    assert stats["rgb_std"] == pytest.approx(rgb.std(unbiased=False).item(), abs=1e-4)
    assert stats["d_mean"] == pytest.approx(d.mean().item(), abs=1e-4)
    assert stats["d_std"] == pytest.approx(d.std(unbiased=False).item(), abs=1e-3)


def test_accumulator_zero_variance_floors_to_eps():
    acc = FuseNormAccumulator()
    const = torch.full((1, 1, 10, 10), 3.0)
    acc.update(const, const)
    stats = acc.finalize(eps=1e-6)
    assert stats["rgb_std"] == 1e-6
    assert stats["d_std"] == 1e-6


def test_validate_fuse_norm_rejects_missing():
    with pytest.raises(RuntimeError, match="no 'fuse_norm' entry"):
        validate_fuse_norm(None)


def test_validate_fuse_norm_rejects_missing_keys():
    with pytest.raises(RuntimeError, match="missing keys"):
        validate_fuse_norm({"rgb_mean": 0.0, "rgb_std": 1.0})


def test_validate_fuse_norm_rejects_nonpositive_std():
    bad = {"rgb_mean": 0.0, "rgb_std": 0.0, "d_mean": 0.0, "d_std": 1.0}
    with pytest.raises(RuntimeError, match="non-positive std"):
        validate_fuse_norm(bad)


def test_validate_fuse_norm_accepts_well_formed():
    good = {"rgb_mean": 0.1, "rgb_std": 0.5, "d_mean": -0.2, "d_std": 0.3}
    out = validate_fuse_norm(good)
    assert out == good


def test_fuse_is_zscore_then_weighted_sum():
    fuse_norm = {"rgb_mean": 1.0, "rgb_std": 2.0, "d_mean": -1.0, "d_std": 4.0}
    amap_rgb = torch.tensor([3.0, 5.0])   # z = (x-1)/2 -> [1.0, 2.0]
    amap_d = torch.tensor([3.0, 7.0])     # z = (x+1)/4 -> [1.0, 2.0]

    out = fuse(amap_rgb, amap_d, fuse_norm, lam=0.5)
    expected = torch.tensor([1.0 + 0.5 * 1.0, 2.0 + 0.5 * 2.0])
    assert torch.allclose(out, expected)


def test_fuse_scale_invariant_to_raw_magnitude():
    fuse_norm_small = {"rgb_mean": 0.0, "rgb_std": 1.0, "d_mean": 0.0, "d_std": 0.1}
    fuse_norm_large = {"rgb_mean": 0.0, "rgb_std": 1.0, "d_mean": 0.0, "d_std": 10.0}
    amap_rgb = torch.tensor([0.0])
    amap_d_small_repr = torch.tensor([0.2])   # z = 2.0
    amap_d_large_repr = torch.tensor([20.0])  # z = 2.0 (same underlying anomaly signal)

    out_small = fuse(amap_rgb, amap_d_small_repr, fuse_norm_small, lam=1.0)
    out_large = fuse(amap_rgb, amap_d_large_repr, fuse_norm_large, lam=1.0)
    assert torch.allclose(out_small, out_large)
