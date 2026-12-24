# SPDX-FileCopyrightText: 2026 Vincent Deo
#
# SPDX-License-Identifier: LGPL-3.0-or-later
"""
moka.aoalg.bases: DM masks and poke bases, numpy only.

Masks are bool (DMy, DMx); a cube is (n, DMy, DMx), one mode per slice.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

Array = npt.NDArray


def make_disk(
    disk_parameters: tuple[float, float, float], dm_size: tuple[int, int]
) -> Array:
    """Bool (DMy, DMx) for disk (cx, cy, r) and dm_size (DMx, DMy):
    mask[y, x] = sqrt((x - cx)^2 + (y - cy)^2) < r."""
    cx, cy, r = disk_parameters
    dm_x, dm_y = dm_size

    x = np.arange(dm_x)
    y = np.arange(dm_y)

    mask = ((x[:, None] - cx) ** 2 + (y[None, :] - cy) ** 2) ** 0.5 < r

    return mask.T


def zonal(mask: Array) -> Array:
    """Float32 cube: one slice per actuator of mask, a 1 on it, in np.where order."""
    act = np.where(mask)
    cube = np.zeros((act[0].size, *mask.shape), dtype=np.float32)
    cube[(np.arange(act[0].size), *act)] = 1.0
    return cube


def hadamard(mask: Array, rng: np.random.Generator | None = None) -> Array:
    """Float32 cube of 2^ceil(log2 n_act) slices: on the actuators of mask, slice k is row k of
    the Sylvester Hadamard matrix, column perm[a] for actuator a; perm is the identity, or
    rng.permutation(n_act)."""
    n_act = int(np.sum(mask))
    h = np.ones((1, 1))
    while len(h) < n_act:
        h = np.block([[h, h], [h, -h]])
    perm = np.arange(n_act) if rng is None else rng.permutation(n_act)
    cube = np.zeros((len(h), *mask.shape), dtype=np.float32)
    cube[:, mask] = h[:, perm]
    return cube
