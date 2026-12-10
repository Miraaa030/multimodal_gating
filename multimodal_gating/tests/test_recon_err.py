"""Unit tests for models/recon_err.py (--recon_loss ablation)."""
from __future__ import annotations

import os
import sys

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.recon_err import recon_err


def test_mse_matches_manual_formula():
    torch.manual_seed(0)
    f_hat = torch.randn(2, 6, 4, 4)
    f = torch.randn(2, 6, 4, 4)
    out = recon_err(f_hat, f, "mse")
    ref = (f_hat - f).pow(2).mean(dim=1, keepdim=True)
    assert out.shape == (2, 1, 4, 4)
    assert torch.allclose(out, ref)


def test_mse_mean_matches_f_mse_loss():
    torch.manual_seed(1)
    f_hat = torch.randn(3, 8, 5, 5)
    f = torch.randn(3, 8, 5, 5)
    new_val = recon_err(f_hat, f, "mse").mean()
    ref_val = F.mse_loss(f_hat, f)
    assert torch.allclose(new_val, ref_val, atol=1e-6)


def test_cosine_zero_for_identical_inputs():
    f = torch.randn(2, 6, 4, 4)
    out = recon_err(f, f, "cosine")
    assert torch.allclose(out, torch.zeros_like(out), atol=1e-5)


def test_cosine_two_for_opposite_vectors():
    f = torch.randn(2, 6, 4, 4)
    out = recon_err(f, -f, "cosine")
    assert torch.allclose(out, torch.full_like(out, 2.0), atol=1e-5)


def test_cosine_bounded_in_0_2():
    torch.manual_seed(2)
    f_hat = torch.randn(4, 10, 6, 6)
    f = torch.randn(4, 10, 6, 6)
    out = recon_err(f_hat, f, "cosine")
    assert torch.all(out >= -1e-5) and torch.all(out <= 2.0 + 1e-5)


def test_unknown_mode_raises():
    f = torch.randn(1, 4, 2, 2)
    with pytest.raises(ValueError, match="recon_loss mode must be one of"):
        recon_err(f, f, "l1")
