from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from check_cylinder_residual import body_mask, detrend_per_row
from models.depth_repr import compute_residual, pad_bbox


def _synthetic_cylinder(H=60, W=60, radius_mm=25.0, d0=400.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    cy, cx, r = H // 2, W // 2, W // 3
    obj = (xx - cx) ** 2 + (yy - cy) ** 2 <= r ** 2
    xf = (xx - cx).astype(np.float64)
    depth = np.where(obj, d0 + 0.5 * (xf ** 2) / radius_mm, 900.0).astype(np.float32)
    if noise > 0:
        depth = depth + rng.normal(0, noise, size=depth.shape).astype(np.float32)
    valid = np.ones((H, W), bool)
    return depth, valid, obj


def test_compute_residual_matches_body_mask_and_detrend_per_row_directly():
    depth, valid, _obj = _synthetic_cylinder(noise=0.3, seed=1)
    bbox = (0, 0, depth.shape[1], depth.shape[0])

    mask_ref, _d0 = body_mask(depth, valid, bbox, 30.0, 3)
    resid_ref = detrend_per_row(depth, mask_ref, deg=2)
    resid_ref_norm = np.clip(resid_ref, -8.0, 8.0) / 8.0

    resid, mask = compute_residual(depth, valid, bbox)
    assert np.array_equal(mask, mask_ref)
    assert np.allclose(resid, resid_ref_norm)


def test_residual_is_bounded_and_zero_outside_mask():
    depth, valid, _obj = _synthetic_cylinder(noise=0.5, seed=2)
    bbox = (0, 0, depth.shape[1], depth.shape[0])
    resid, mask = compute_residual(depth, valid, bbox)
    assert resid.shape == depth.shape
    assert mask.shape == depth.shape
    assert resid.dtype == np.float32
    assert np.all(resid >= -1.0) and np.all(resid <= 1.0)
    assert np.all(resid[~mask] == 0.0)


def test_clamp_mm_changes_scale_monotonically():
    depth, valid, _obj = _synthetic_cylinder(noise=0.2, seed=3)
    bbox = (0, 0, depth.shape[1], depth.shape[0])
    resid_tight, mask = compute_residual(depth, valid, bbox, clamp_mm=2.0)
    resid_wide, mask2 = compute_residual(depth, valid, bbox, clamp_mm=20.0)
    assert np.array_equal(mask, mask2)
    # same physical residual, smaller clamp -> more saturation -> larger |value| on average
    assert np.abs(resid_tight[mask]).mean() >= np.abs(resid_wide[mask]).mean()


def test_no_object_in_bbox_returns_all_zero():
    depth = np.full((40, 40), 700.0, np.float32)  # uniform background, no object cluster
    valid = np.ones((40, 40), bool)
    resid, mask = compute_residual(depth, valid, (0, 0, 40, 40))
    # a flat plane is itself a degenerate "object": body_mask will still find
    # SOME peak, but the residual after detrending a flat surface must be ~0
    assert np.allclose(resid, 0.0, atol=1e-3)


def test_tiny_roi_returns_all_zero_no_crash():
    depth = np.full((5, 5), 400.0, np.float32)
    valid = np.ones((5, 5), bool)
    resid, mask = compute_residual(depth, valid, (0, 0, 5, 5))
    assert resid.shape == (5, 5)
    assert mask.shape == (5, 5)
    assert not mask.any()  # body_mask returns None mask below its 200px floor


def test_pad_bbox_grows_symmetrically_by_fraction_of_own_size():
    bbox = (100, 100, 200, 300)  # w=100, h=200
    x0, y0, x1, y1 = pad_bbox(bbox, pad_frac=0.10, frame_w=1000, frame_h=1000)
    assert (x0, y0, x1, y1) == (90, 80, 210, 320)  # w:10px/side, h:20px/side


def test_pad_bbox_clips_to_frame():
    bbox = (5, 5, 50, 50)
    x0, y0, x1, y1 = pad_bbox(bbox, pad_frac=0.5, frame_w=640, frame_h=576)
    assert x0 == 0 and y0 == 0
    x0, y0, x1, y1 = pad_bbox((600, 500, 639, 575), pad_frac=0.5, frame_w=640, frame_h=576)
    assert x1 == 640 and y1 == 576


def test_pad_bbox_zero_frac_is_identity():
    bbox = (285, 241, 351, 398)
    assert pad_bbox(bbox, pad_frac=0.0) == bbox
