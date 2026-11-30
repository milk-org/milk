"""018: the DM masks and poke bases of moka.aoalg.bases (see specs/018-*/brief.md §3.2, §4)."""

from __future__ import annotations

import numpy as np

from moka.aoalg.bases import hadamard, make_disk, zonal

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
