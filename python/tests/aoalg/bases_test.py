"""018: the DM masks and poke bases of moka.aoalg.bases (see specs/018-*/brief.md §3.2, §4)."""

from __future__ import annotations

import numpy as np
import pytest

from moka.aoalg.bases import (
    hadamard,
    kl,
    make_disk,
    mmse_extend,
    slope_scale,
    zonal,
)

H4 = [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
MASK = np.zeros((3, 4), bool)
MASK[[0, 1, 1, 2, 2], [1, 0, 3, 2, 3]] = True  # 5 actuators


def test_make_disk_is_y_by_x_and_strictly_within_the_radius():
    disk = make_disk((1.5, 1.0, 1.6), (4, 3))
    assert disk.shape == (3, 4)
    assert disk.astype(int).tolist() == [[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 0]]


def test_zonal_is_one_slice_per_actuator():
    cube = zonal(MASK)
    assert cube.shape == (5, 3, 4) and cube.dtype == np.float32
    assert (cube.sum(axis=(1, 2)) == 1).all()
    assert (cube.sum(axis=0).astype(bool) == MASK).all()


def test_hadamard_without_rng_is_the_sylvester_matrix():
    cube = hadamard(np.ones((2, 2), bool))
    assert cube.dtype == np.float32
    assert cube.reshape(4, 4).tolist() == H4


def test_hadamard_with_rng_permutes_the_columns():
    mask = np.ones((3, 4), bool)
    plain = hadamard(mask).reshape(16, 12)
    cube = hadamard(mask, np.random.default_rng(18))
    series = cube.reshape(16, 12)
    assert np.allclose(series.T @ series, 16 * np.eye(12))
    perm = [
        next(j for j in range(12) if (plain[:, j] == col).all()) for col in series.T
    ]
    assert sorted(perm) == list(range(12)) and perm != list(range(12))
    assert (hadamard(mask, np.random.default_rng(18)) == cube).all()


def test_hadamard_on_a_partial_mask_is_zero_outside():
    cube = hadamard(MASK)
    assert cube.shape == (8, 3, 4)
    assert (cube[:, ~MASK] == 0).all()
    assert np.allclose(cube[:, MASK].T @ cube[:, MASK], 8 * np.eye(5))


def test_one_actuator():
    mask = np.zeros((2, 2), bool)
    mask[1, 0] = True
    for cube in (zonal(mask), hadamard(mask)):
        assert cube.shape == (1, 2, 2) and cube[0, 1, 0] == 1 and cube.sum() == 1


def disk(n: int, radius: float):
    x = np.arange(n) - (n - 1) / 2
    return np.hypot(x[:, None], x[None, :]) < radius


def test_kl_modes_are_piston_free_orthogonal_and_of_unit_rms():
    for mask in (disk(8, 3.6), MASK):
        n = int(mask.sum())
        cube = kl(mask)
        assert cube.shape == (n - 1, *mask.shape) and cube.dtype == np.float32
        assert (cube[:, ~mask] == 0).all()
        modes = cube[:, mask]
        assert np.allclose(modes.sum(axis=1), 0, atol=1e-4)
        assert np.allclose(modes @ modes.T, n * np.eye(n - 1), atol=1e-3)
        assert (np.abs(modes).max(axis=1) == modes.max(axis=1)).all()


def test_kl_starts_with_tip_and_tilt_and_ends_with_the_roughest_mode():
    mask = disk(8, 3.6)
    modes = kl(mask)[:, mask].astype(float)
    y, x = (c - c.mean() for c in np.where(mask))
    for tilt in (x, y):  # in the span of the first two modes
        unit = tilt / np.linalg.norm(tilt)
        assert np.linalg.norm(modes[:2] @ unit) / np.sqrt(mask.sum()) > 0.99
    cube = kl(mask)
    pairs = mask[:, 1:] & mask[:, :-1]
    rough = [np.abs(np.diff(c, axis=1)[pairs]).mean() for c in cube]
    assert rough[0] < rough[len(rough) // 2] < rough[-1]


def test_kl_of_one_actuator_has_no_mode():
    mask = np.zeros((2, 2), bool)
    mask[1, 0] = True
    assert kl(mask).shape == (0, 2, 2)


def test_mmse_extend_keeps_the_core_and_extends_a_piston_and_a_tilt():
    core, full = disk(8, 2.6), disk(8, 3.6)
    slaved = full & ~core
    assert slaved.any()
    y, x = np.mgrid[:8, :8].astype(np.float32)
    cube = np.stack([np.ones((8, 8), np.float32), x, 5 - y]) * core
    out = mmse_extend(cube, core, full)
    assert (out[:, core] == cube[:, core]).all() and (out[:, ~full] == 0).all()
    assert np.allclose(out[0, slaved], 1, atol=1e-5)
    assert (
        np.abs(out[1] - x)[slaved].max() < 0.5
    )  # under half an actuator pitch of slope 1
    assert np.abs(out[2] - (5 - y))[slaved].max() < 0.5
    assert (cube[:, slaved] == 0).all()  # the input is not written


def test_mmse_extend_without_actuators_to_extend_is_the_cube():
    core = disk(8, 3.6)
    cube = kl(core)
    assert mmse_extend(cube, core, core) is cube
    assert (mmse_extend(cube, core, disk(8, 2.6)) == cube).all()


def test_slope_scale_raises_only_the_slices_below_the_threshold():
    mask = np.ones((2, 3), bool)
    mask[1, 2] = False  # pairs within: 3 along x, 2 along y; 5 actuators
    x, y = np.meshgrid(np.arange(3.0), np.arange(2.0))
    cube = np.stack([x, 3 * x, y, x * 0 + 7, 2 * x - y])
    g = np.sqrt([1, 9, 1, 0, 4 + 1]) * 2 * np.sqrt(5 / np.pi)  # units per diameter
    assert g[0] < 5 < g[4] < g[1]
    assert np.allclose(slope_scale(cube, mask, 5), [5 / g[0], 1, 5 / g[2], 1, 1])
    cube[:, 1, 2] = 100  # outside the mask: not seen
    assert np.allclose(slope_scale(cube, mask, 5), [5 / g[0], 1, 5 / g[2], 1, 1])
    assert (slope_scale(cube, mask, 0.1) == 1).all()


def test_a_unit_rms_tilt_has_a_gradient_of_4_per_diameter():
    mask = disk(40, 19.6)
    tilt = np.mgrid[:40, :40][1] * 1.0
    tilt = (tilt - tilt[mask].mean()) / tilt[mask].std() * mask
    assert abs(8 / slope_scale(tilt[None], mask, 8.0)[0] - 4) < 0.05
    cube = kl(mask)[:50]
    scale = slope_scale(cube, mask, 12.0)
    assert (
        scale[0] > scale[5] > 1 and scale[-1] == 1
    )  # smooth modes raised, rough ones not
    raised = slope_scale(cube * scale[:, None, None], mask, 12.0)
    assert np.allclose(raised, 1)


def test_slope_scale_without_any_gradient_is_one():
    assert slope_scale(np.ones((2, 2, 2)), np.ones((2, 2), bool), 4.0).tolist() == [
        1,
        1,
    ]
    one = np.zeros((2, 2), bool)
    one[0, 0] = True
    assert slope_scale(zonal(one), one, 4.0).tolist() == [1]
