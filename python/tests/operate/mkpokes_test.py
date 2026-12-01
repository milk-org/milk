"""013-2: the mkpokes plan, the MakePokes task and Pipeline.dm_mask, on a 4 x 3 [dmhint]
(see specs/013-*/brief.md §4)."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from moka.aoalg.bases import hadamard, kl, slope_scale
from moka.errors import TaskCannotRunError
from moka.operate.plans import PLANS, Step
from moka.operate.tasks import TASKS

DMHINT = "\n[dmhint]\nxsize = 4\nysize = 3\n"
BEAM = "beam_xcent = 1.5\nbeam_ycent = 1.0\nbeam_rad = 1.6\n"


@pytest.fixture
def pokes(make_tmp_pipeline, pp_env):
    """make(extra) -> pp with a do(type) helper and its cube path."""

    def make(extra: str = DMHINT):
        pp = make_tmp_pipeline(extra)
        pp.path = pp.root_folder / "calib" / "RMmodesDM.fits"

        def do(kind: str | None = None, **params) -> np.ndarray:
            if kind is not None:
                params["type"] = kind
            pp.task_do(TASKS["MakePokes"](pp, None, params))
            return fits.getdata(pp.path)

        pp.do = do
        return pp

    return make


def test_plan_has_one_step_and_a_positional_type_defaulting_to_had():
    plan = PLANS["mkpokes"]
    assert plan.steps == (Step("MakePokes"),)
    param, *flags = plan.params
    assert (param.name, param.positional, param.default) == ("type", True, "had")
    assert [(p.name, p.type, p.short) for p in flags] == [
        ("measured", bool, "m"),
        ("scale", float, "s"),
        ("force", bool, "f"),
    ]


def test_dm_mask_is_every_actuator_without_a_beam(pokes):
    mask = pokes().dm_mask()
    assert mask.shape == (3, 4) and mask.all()


def test_dm_mask_is_the_disk_strictly_within_the_beam(pokes):
    mask = pokes(DMHINT + BEAM).dm_mask()
    assert mask.astype(int).tolist() == [[0, 1, 1, 0], [1, 1, 1, 1], [0, 1, 1, 0]]


def test_dm_mask_prefers_calib_dmmask(pokes):
    pp = pokes()
    calib = np.zeros((3, 4), np.float32)
    calib[1, 2] = 1
    (pp.root_folder / "calib").mkdir(exist_ok=True)
    fits.writeto(pp.root_folder / "calib" / "dmmask.fits", calib)
    assert (pp.dm_mask() == calib.astype(bool)).all()


def test_pokes_follow_calib_dmmask_only_with_measured_and_force_rewrites(pokes):
    pp = pokes()
    calib = np.zeros((3, 4), np.uint8)
    calib[1, 2] = 1
    (pp.root_folder / "calib").mkdir(exist_ok=True)
    fits.writeto(pp.root_folder / "calib" / "dmmask.fits", calib)
    assert pp.do("zonal").shape[0] == 12
    cube = pp.do("zonal", measured=True)
    assert cube.shape[0] == 1 and (cube == 1).all()  # the one actuator, extended to all
    before = pp.path.stat().st_mtime_ns
    pp.do("zonal", measured=True)
    assert pp.path.stat().st_mtime_ns == before
    pp.do("zonal", measured=True, force=True)
    assert pp.path.stat().st_mtime_ns > before


def test_dm_mask_without_dmhint_is_scalar_true(pokes):
    assert pokes("").dm_mask() is np.True_


def test_a_partial_beam_is_refused_at_config_load(pokes):
    with pytest.raises(Exception, match="beam_xcent, beam_ycent, beam_rad"):
        pokes(DMHINT + "beam_rad = 1.0\n")


def test_zonal_is_one_1_per_slice(pokes):
    pp = pokes()
    cube = pp.do("zonal")
    assert cube.shape == (12, 3, 4) and cube.dtype == np.dtype(">f4")
    assert (cube.sum(axis=(1, 2)) == 1).all() and cube.max() == 1
    assert (cube.reshape(12, -1).sum(axis=0) == 1).all()  # one slice per actuator
    header = fits.getheader(pp.path)
    assert (header["POKETYPE"], header["NAXIS1"], header["NAXIS2"]) == ("zonal", 4, 3)


def test_zonal_pokes_only_the_beam(pokes):
    pp = pokes(DMHINT + BEAM)
    cube = pp.do("zonal")
    assert cube.shape == (8, 3, 4)
    assert (cube.sum(axis=0).astype(bool) == pp.dm_mask()).all()


def test_hadamard_is_the_default_and_actuator_series_are_orthogonal(pokes):
    pp = pokes()
    cube = pp.do()
    assert cube.shape == (16, 3, 4)  # next power of two of 12
    assert fits.getheader(pp.path)["POKETYPE"] == "had"
    series = cube.reshape(16, 12)  # one column per actuator
    assert np.allclose(series.T @ series, 16 * np.eye(12))


def test_hadamard_has_no_seed(pokes):
    pp = pokes()
    pp.do("had")
    assert "POKESEED" not in fits.getheader(pp.path)


def test_randhad_is_the_hadamard_of_its_recorded_seed(pokes):
    pp = pokes()
    cube = pp.do("randhad")
    header = fits.getheader(pp.path)
    assert header["POKETYPE"] == "randhad" and isinstance(header["POKESEED"], int)
    expected = hadamard(pp.dm_mask(), np.random.default_rng(header["POKESEED"]))
    assert (cube == expected).all()
    before = pp.path.stat().st_mtime_ns
    pp.do("randhad")
    assert pp.path.stat().st_mtime_ns == before


def test_kl_over_the_hinted_mask_is_the_kl_cube(pokes):
    pp = pokes(DMHINT + BEAM)
    cube = pp.do("kl")
    assert cube.shape == (7, 3, 4)  # 8 actuators in the beam, no piston
    assert (cube == kl(pp.dm_mask())).all()
    header = fits.getheader(pp.path)
    assert (header["POKETYPE"], header["POKEMASK"]) == ("kl", "hinted")
    before = pp.path.stat().st_mtime_ns
    pp.do("kl")
    assert pp.path.stat().st_mtime_ns == before


def test_kl_over_the_measured_mask_is_extended_to_the_hinted_mask(pokes):
    pp = pokes(DMHINT + BEAM)
    hinted = pp.dm_mask()
    core = hinted.copy()
    core[[0, 1], [1, 3]] = False  # 6 of the 8 actuators measured
    (pp.root_folder / "calib").mkdir(exist_ok=True)
    fits.writeto(pp.root_folder / "calib" / "dmmask.fits", core.astype(np.uint8))
    cube = pp.do("kl", measured=True)
    assert cube.shape == (5, 3, 4)
    assert fits.getheader(pp.path)["POKEMASK"] == "measured"
    assert (cube[:, core] == kl(core)[:, core]).all()
    assert (cube[:, hinted & ~core] != 0).any(axis=1).all()  # every mode reaches them
    assert (cube[:, ~hinted] == 0).all()
    assert np.abs(cube[:, hinted & ~core]).max() < 2 * np.abs(cube[:, core]).max()


def test_every_type_over_the_measured_mask_is_extended_to_the_hinted_mask(pokes):
    pp = pokes(DMHINT + BEAM)
    hinted = pp.dm_mask()
    core = hinted.copy()
    core[[0, 1], [1, 3]] = False
    (pp.root_folder / "calib").mkdir(exist_ok=True)
    fits.writeto(pp.root_folder / "calib" / "dmmask.fits", core.astype(np.uint8))
    for kind, slices in (("zonal", 6), ("had", 8), ("randhad", 8)):
        cube = pp.do(kind, measured=True)
        assert cube.shape == (slices, 3, 4)
        assert set(np.unique(cube[:, core])) <= {-1, 0, 1}  # the plain cube on the core
        assert (cube[:, hinted & ~core] != 0).any()
        assert (cube[:, ~hinted] == 0).all()


def test_scale_raises_the_smooth_kl_modes_and_the_threshold_is_recorded(pokes):
    pp = pokes(DMHINT + BEAM)
    mask = pp.dm_mask()
    plain = pp.do("kl")
    assert "POKESCAL" not in fits.getheader(pp.path)
    cube = pp.do("kl", scale=8.0)  # the choice changed: rewritten
    assert fits.getheader(pp.path)["POKESCAL"] == 8.0
    scale = slope_scale(plain, mask, 8.0)
    assert scale.min() == 1 and scale.max() > 1.1
    assert np.allclose(cube, plain * scale[:, None, None], atol=1e-6)
    assert np.allclose(slope_scale(cube, mask, 8.0), 1, atol=1e-5)
    before = pp.path.stat().st_mtime_ns
    pp.do("kl", scale=8.0)
    assert pp.path.stat().st_mtime_ns == before
    pp.do("kl", scale=9.0)
    assert pp.path.stat().st_mtime_ns > before
    assert (pp.do("kl") == plain).all()


def test_unknown_type_is_refused_listing_the_types(pokes):
    pp = pokes()
    with pytest.raises(
        TaskCannotRunError, match="unknown poke type.*had, randhad, zonal, kl"
    ):
        pp.do("fourier")
    assert not pp.path.exists()


def test_missing_dmhint_is_refused(pokes):
    with pytest.raises(TaskCannotRunError, match=r"no \[dmhint\]"):
        pokes("").do()


def test_a_repeat_is_a_no_op_and_a_type_change_overwrites(pokes):
    pp = pokes()
    pp.do("zonal")
    before = pp.path.stat().st_mtime_ns
    pp.do("zonal")
    assert pp.path.stat().st_mtime_ns == before
    assert pp.do("had").shape[0] == 16
    assert fits.getheader(pp.path)["POKETYPE"] == "had"


def test_a_cube_of_another_dm_size_is_replaced(pokes):
    pp = pokes()
    pp.path.parent.mkdir()
    fits.writeto(
        pp.path, np.zeros((5, 3, 3), np.float32), fits.Header({"POKETYPE": "zonal"})
    )
    assert pp.do("zonal").shape == (12, 3, 4)


def test_a_hand_made_cube_is_replaced_by_mkpokes(pokes):
    pp = pokes()
    pp.path.parent.mkdir()
    fits.writeto(pp.path, np.zeros((5, 3, 4), np.float32))  # no POKETYPE
    assert pp.do("zonal").shape[0] == 12
