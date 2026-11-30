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


def zonal_rms(pokes: Array, wfs: Array) -> tuple[Array, Array]:
    """(dm_map, wfs_map): the total RMS of the zonal response decoded from the pair pokes
    (n, DMy, DMx), wfs (n, WFSy, WFSx): its root sum of squares per actuator (over the pixels) and
    per pixel (over the actuators). Actuators no poke moves are 0."""
    n = len(pokes)
    poked = (pokes != 0).any(axis=0)
    # Marginal compute time gain over a pseudo-inverse of the modal basis.
    zonal = np.linalg.lstsq(pokes[:, poked], wfs.reshape(n, -1), rcond=None)[0]
    dm_map = np.zeros(pokes.shape[1:])
    dm_map[poked] = np.linalg.norm(zonal, axis=1)
    return dm_map, np.linalg.norm(zonal, axis=0).reshape(wfs.shape[1:])


def percentile_mask(
    values: Array, rule: tuple[float, float, float, float], within: Array | None = None
) -> Array:
    """Bool: values > c0 * P(p0) + c1 * P(p1), rule (p0, c0, p1, c1), percentiles P as fractions
    in [0, 1], taken over values[within] (all of it if None); False outside within. cacao's
    RMmkmask rule."""
    p0, c0, p1, c1 = rule
    if within is None:
        within = np.ones(values.shape, bool)
    q0, q1 = np.quantile(values[within], (p0, p1))
    return (values > c0 * q0 + c1 * q1) & within
