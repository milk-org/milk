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


def _dist53(a: Array, b: Array) -> Array:
    """(n_a, n_b): distance^(5/3) between the actuators of masks a and b (the Kolmogorov
    structure function, up to a constant)."""
    ya, xa = np.where(a)
    yb, xb = np.where(b)
    return ((ya[:, None] - yb) ** 2 + (xa[:, None] - xb) ** 2) ** (5 / 6)


def _kl_operator(mask: Array) -> Array:
    """-P D P / 2 on the actuators of mask (D: _dist53, P removes the mean)."""
    centred = _dist53(mask, mask)
    centred -= centred.mean(axis=0)
    centred -= centred.mean(axis=1, keepdims=True)
    return -centred / 2


def kl(mask: Array) -> Array:
    """Float32 cube of n_act - 1 slices, zero outside mask: the Karhunen-Loeve modes of
    Kolmogorov turbulence on the actuators of mask, without piston, from low to high spatial
    frequency. Each has zero mean and RMS 1 over the mask, and its largest value is positive.

    They are the eigenvectors of -P D P / 2 by descending eigenvalue, less the null one
    (piston); D is _dist53 and P = I - 1 1^T / n removes the mean."""
    n_act = int(np.sum(mask))
    op = _kl_operator(mask)
    modes = np.linalg.eigh(op)[1][:, :0:-1].T  # ascending: [0] is piston
    modes *= np.sign(modes[np.arange(len(modes)), np.abs(modes).argmax(axis=1)])[
        :, None
    ]
    cube = np.zeros((n_act - 1, *mask.shape), dtype=np.float32)
    cube[:, mask] = modes * np.sqrt(n_act)
    return cube


def kl_variances(mask: Array) -> Array:
    """(n_act - 1,): the eigenvalues of the slices of kl(mask), same order (descending): the
    turbulence variance of each mode, up to a common constant."""
    return np.linalg.eigvalsh(_kl_operator(mask))[:0:-1]


def synthesize(pokes: Array, wfs: Array, target: Array, tol: float = 1e-6) -> Array:
    """(m, WFSy, WFSx): the response to each slice of target (m, DMy, DMx), decoded from the
    pair pokes (n, DMy, DMx), wfs (n, WFSy, WFSx), the WFS taken as linear. When the pokes do not
    span piston, piston is taken as unsensed: a zero-response row joins them. ValueError if a
    slice of target is nonzero outside the poked actuators, or is not in the span of the pokes
    (plus piston) to tol, relative."""
    poked = (pokes != 0).any(axis=0)
    if target[:, ~poked].any():
        raise ValueError("the target is nonzero outside the poked actuators")
    a = pokes[:, poked].astype(float)
    b = wfs.reshape(len(pokes), -1).astype(float)
    ones = np.ones((1, a.shape[1]))
    if np.linalg.norm(ones - ones @ np.linalg.pinv(a) @ a) / np.sqrt(a.shape[1]) > tol:
        a, b = np.vstack([a, ones]), np.vstack([b, np.zeros((1, b.shape[1]))])
    t = target[:, poked].astype(float)
    miss = np.linalg.norm(t - t @ np.linalg.pinv(a) @ a, axis=1)
    if (miss > tol * np.linalg.norm(t, axis=1)).any():
        raise ValueError("the target is not in the span of the pokes")
    return (t @ np.linalg.lstsq(a, b, rcond=None)[0]).reshape(len(t), *wfs.shape[1:])


def mmse_extend(cube: Array, core: Array, full: Array) -> Array:
    """The cube, with each slice extended from the actuators of core to those of full outside
    core: their minimum mean square error estimate under Kolmogorov statistics (ordinary
    kriging on _dist53: the weights of an actuator sum to 1, so a piston extends to itself).
    Values on core, and outside both masks, are untouched."""
    slaved = full & ~core
    if not slaved.any():
        return cube
    n = int(np.sum(core))
    system = np.ones((n + 1, n + 1))
    system[:n, :n] = _dist53(core, core)
    system[n, n] = 0
    target = np.ones((n + 1, int(np.sum(slaved))))
    target[:n] = _dist53(core, slaved)
    weights = np.linalg.solve(system, target)[:n]
    out = cube.copy()
    out[:, slaved] = cube[:, core] @ weights
    return out


def slope_scale(cube: Array, mask: Array, threshold: float) -> Array:
    """(n,) factors, all >= 1, that raise the slices smoother than threshold to it:
    max(1, threshold / g_k). g_k is the RMS gradient of slice k in units per diameter:
    sqrt(<dx^2> + <dy^2>) * 2 sqrt(n_act / pi), the means taken over the x and the y neighbour
    pairs within mask, the diameter that of the disk of n_act actuators. A tilt of RMS 1 over a
    disk has g = 4. A slice without gradient gets 1."""
    dy = np.diff(cube, axis=1)[:, mask[1:] & mask[:-1]].astype(float)
    dx = np.diff(cube, axis=2)[:, mask[:, 1:] & mask[:, :-1]].astype(float)
    square = sum((d**2).mean(axis=1) for d in (dx, dy) if d.shape[1])
    g = np.sqrt(square) * 2 * np.sqrt(mask.sum() / np.pi) * np.ones(len(cube))
    return np.where(g > 0, np.maximum(1, threshold / np.where(g > 0, g, 1)), 1)
