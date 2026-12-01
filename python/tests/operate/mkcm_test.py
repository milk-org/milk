"""016-2: the mkcm plan and the MakeCM task, on hand-written RM files (6 pokes, 3 x 2 DM,
4 x 3 WFS; see specs/016-*/brief.md §5)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from astropy.io import fits

from moka.aoalg.bases import mmse_extend
from moka.aoalg.recon import cm_tsvd
from moka.errors import TaskCannotRunError, TaskDidNotSucceedError
from moka.operate.plans import PLANS, Step, run_plan
from moka.operate.tasks import TASKS

N, DM, WFS = 6, (2, 3), (3, 4)  # numpy (y, x)


@pytest.fixture
def cm(make_tmp_pipeline, pp_env):
    """A never-deployed pipeline with RM files in calib/, a do(**params) helper, and paths."""
    pp = make_tmp_pipeline()
    calib = pp.root_folder / "calib"
    calib.mkdir()
    pp.rm_dm, pp.rm_wfs = calib / "RMmodesDM.fits", calib / "RMmodesWFS.fits"
    pp.cm_wfs, pp.cm_dm = calib / "CMmodesWFS.fits", calib / "CMmodesDM.fits"
    rng = np.random.default_rng(16)
    fits.writeto(pp.rm_dm, rng.normal(size=(N, *DM)).astype(np.float32))
    fits.writeto(pp.rm_wfs, rng.normal(size=(N, *WFS)).astype(np.float32))

    def do(**params):
        pp.task_do(TASKS["MakeCM"](pp, None, params))
        return fits.getheader(pp.cm_wfs), fits.getheader(pp.cm_dm)

    pp.do = do
    pp.mtimes = lambda: (pp.cm_wfs.stat().st_mtime_ns, pp.cm_dm.stat().st_mtime_ns)
    return pp


def test_plan_has_one_step_a_positional_flavor_and_n_r():
    plan = PLANS["mkcm"]
    assert plan.steps == (Step("MakeCM"),)
    flavor, nmodes, reg, *masks = plan.params
    assert [(p.name, p.type) for p in masks] == [("no-wmask", bool), ("no-dmask", bool)]
    assert (flavor.name, flavor.positional, flavor.default) == ("flavor", True, "tsvd")
    assert (nmodes.name, nmodes.type, nmodes.short) == ("nmodes", int, "n")
    assert (reg.name, reg.type, reg.short) == ("reg", float, "r")


@pytest.mark.parametrize(
    "params, reason",
    [
        ({"flavor": "lsq"}, "unknown CM flavor 'lsq'; known: tsvd, tikhonov, pinv"),
        ({"flavor": "tikhonov"}, "tikhonov needs -r REG"),
        ({"reg": -0.1}, "-r -0.1 is negative"),
        ({"nmodes": 0}, "-n 0 is not in 1..6"),
        ({"nmodes": 7}, "-n 7 is not in 1..6"),
    ],
)
def test_bad_parameters_are_refused(cm, params, reason):
    with pytest.raises(TaskCannotRunError, match=reason):
        cm.do(**params)
    assert not cm.cm_wfs.exists() and not cm.cm_dm.exists()


@pytest.mark.parametrize(
    "missing, reason",
    [("rm_dm", "run `moka mkpokes`"), ("rm_wfs", "run `moka measlinresp`")],
)
def test_a_missing_rm_file_is_refused(cm, missing, reason):
    getattr(cm, missing).unlink()
    with pytest.raises(TaskCannotRunError, match=reason):
        cm.do()
    assert not cm.cm_wfs.exists() and not cm.cm_dm.exists()


def test_rm_files_of_different_mode_counts_are_refused(cm):
    fits.writeto(cm.rm_wfs, np.ones((5, *WFS), np.float32), overwrite=True)
    with pytest.raises(
        TaskCannotRunError, match="RMmodesDM.fits has 6 modes, RMmodesWFS.fits has 5"
    ):
        cm.do()
    assert not cm.cm_wfs.exists()


@pytest.mark.parametrize(
    "params, slices, kept, nsv",
    [
        ({}, N, N, N),
        ({"flavor": "tsvd", "nmodes": 4}, 4, 4, N),
        ({"flavor": "tikhonov", "reg": 0.01, "nmodes": 3}, 3, 3, N),
        ({"flavor": "pinv", "nmodes": 2}, 2, 2, 2),  # the first 2 poke modes
        ({"flavor": "pinv", "reg": 0.5}, N, 4, N),
    ],
)
def test_each_flavor_writes_both_files(cm, params, slices, kept, nsv):
    h_wfs, h_dm = cm.do(**params)
    with fits.open(cm.cm_wfs) as hdus:
        assert hdus[0].data.shape == (slices, *WFS) and hdus[0].data.dtype == np.dtype(
            ">f4"
        )
        sv = hdus["SINGVALS"].data
        assert sv.shape == (nsv,) and (np.diff(sv) <= 0).all()
    dm = fits.getdata(cm.cm_dm)
    assert dm.shape == (slices, *DM) and dm.dtype == np.dtype(">f4")
    for h in (h_wfs, h_dm):
        assert h["CMFLAVOR"] == params.get("flavor", "tsvd")
        assert h["CMREG"] == params.get("reg", 1e-6)
        assert h.get("CMNCUT") == params.get("nmodes")
        assert h["CMNKEPT"] == kept
    if "nmodes" not in params:
        assert "CMNCUT" not in h_wfs and "CMNCUT" not in h_dm


def put_mask(cm, name, shape, lit):
    """Write calib/<name>: a uint8 mask of this (y, x) shape, lit on the (ys, xs) given."""
    mask = np.zeros(shape, np.uint8)
    mask[lit] = 1
    fits.writeto(cm.root_folder / "calib" / name, mask, overwrite=True)
    return mask.astype(bool)


def test_without_mask_files_no_mask_is_recorded(cm):
    h_wfs, h_dm = cm.do()
    assert [h[k] for h in (h_wfs, h_dm) for k in ("CMWMASK", "CMDMASK")] == [False] * 4


def test_the_wfs_mask_is_honoured_unless_no_wmask(cm):
    cm.do()
    plain = fits.getdata(cm.cm_wfs)
    lit = ([0, 0, 1, 1, 2, 2, 2], [0, 1, 1, 2, 0, 2, 3])
    mask = put_mask(cm, "wfsmask.fits", WFS, lit)
    h_wfs, h_dm = cm.do()  # recomputed: the choice changed
    assert h_wfs["CMWMASK"] is True and h_dm["CMWMASK"] is True
    masked = fits.getdata(cm.cm_wfs)
    assert (masked[:, ~mask] == 0).all()
    # it is the CM of the response zeroed outside the mask
    expected = cm_tsvd(fits.getdata(cm.rm_dm), fits.getdata(cm.rm_wfs) * mask)
    assert np.allclose(masked, expected[0], rtol=1e-4, atol=1e-6)
    assert np.allclose(fits.getdata(cm.cm_dm), expected[1], rtol=1e-4, atol=1e-6)
    before = cm.mtimes()
    cm.do()
    assert cm.mtimes() == before
    h_wfs, _ = cm.do(no_wmask=True)
    assert h_wfs["CMWMASK"] is False
    assert np.allclose(fits.getdata(cm.cm_wfs), plain)


def test_the_dm_mask_is_honoured_and_extended_unless_no_dmask(cm):
    cm.do()
    plain, plain_wfs = fits.getdata(cm.cm_dm), fits.getdata(cm.cm_wfs)
    mask = put_mask(cm, "dmmask.fits", DM, ([0, 0, 1, 1], [0, 1, 0, 2]))
    _, h_dm = cm.do()
    assert h_dm["CMDMASK"] is True and h_dm["CMWMASK"] is False
    masked = fits.getdata(cm.cm_dm)
    assert np.allclose(masked[:, mask], plain[:, mask])
    # outside it: the extension of the shapes within (no [dmhint]: to the whole DM)
    assert not np.allclose(masked[:, ~mask], plain[:, ~mask])
    assert np.allclose(masked, mmse_extend(plain * mask, mask, np.True_), atol=1e-6)
    assert (fits.getdata(cm.cm_wfs) == plain_wfs).all()
    _, h_dm = cm.do(no_dmask=True)
    assert h_dm["CMDMASK"] is False
    assert np.allclose(fits.getdata(cm.cm_dm), plain)


def test_a_newer_mask_rewrites(cm):
    put_mask(cm, "wfsmask.fits", WFS, ([0, 1, 2, 2, 1, 0, 1], [0, 1, 2, 3, 3, 2, 0]))
    cm.do()
    earlier = (cm.root_folder / "calib" / "wfsmask.fits").stat().st_mtime_ns - 10**9
    for path in (cm.cm_wfs, cm.cm_dm, cm.rm_dm, cm.rm_wfs):
        os.utime(path, ns=(earlier, earlier))
    cm.do()
    assert min(cm.mtimes()) > earlier


@pytest.mark.parametrize(
    "name, shape, reason, off",
    [
        (
            "wfsmask.fits",
            (4, 3),
            "wfsmask.fits is 3 x 4, RMmodesWFS.fits is 4 x 3.*--no-wmask",
            "no_wmask",
        ),
        (
            "dmmask.fits",
            (3, 2),
            "dmmask.fits is 2 x 3, RMmodesDM.fits is 3 x 2.*--no-dmask",
            "no_dmask",
        ),
    ],
)
def test_a_mask_of_another_size_is_refused_unless_turned_off(
    cm, name, shape, reason, off
):
    put_mask(cm, name, shape, ([0], [0]))
    with pytest.raises(TaskCannotRunError, match=reason):
        cm.do()
    assert not cm.cm_wfs.exists()
    h_wfs, _ = cm.do(**{off: True})
    assert h_wfs["CMWMASK"] is False and h_wfs["CMDMASK"] is False


def test_a_repeat_is_a_no_op_and_a_parameter_change_rewrites(cm):
    cm.do()
    before = cm.mtimes()
    cm.do(flavor="tsvd", reg=1e-6)  # the default, given
    assert cm.mtimes() == before
    for params in (
        {"flavor": "pinv"},
        {"flavor": "pinv", "nmodes": 3},
        {"flavor": "pinv", "nmodes": 3, "reg": 1e-3},
    ):
        h_wfs, _ = cm.do(**params)
        assert (h_wfs["CMFLAVOR"], h_wfs.get("CMNCUT"), h_wfs["CMREG"]) == (
            params["flavor"],
            params.get("nmodes"),
            params.get("reg", 1e-6),
        )


@pytest.mark.parametrize("rm", ["rm_dm", "rm_wfs"])
def test_a_newer_rm_file_rewrites(cm, rm):
    cm.do()
    earlier = getattr(cm, rm).stat().st_mtime_ns - 10**9
    for path in (cm.cm_wfs, cm.cm_dm):  # the RM file is now the newer one
        os.utime(path, ns=(earlier, earlier))
    cm.do()
    assert min(cm.mtimes()) > earlier


def test_a_hand_made_pair_is_replaced(cm):
    fits.writeto(cm.cm_wfs, np.zeros((2, *WFS), np.float32))
    fits.writeto(cm.cm_dm, np.zeros((2, *DM), np.float32))
    h_wfs, h_dm = cm.do()
    assert h_wfs["NAXIS3"] == h_dm["NAXIS3"] == N


def test_an_empty_kept_set_fails_and_leaves_the_pair_untouched(cm):
    cm.do()
    before = cm.mtimes()
    fits.writeto(cm.rm_wfs, np.zeros((N, *WFS), np.float32), overwrite=True)
    with pytest.raises(
        TaskDidNotSucceedError, match="no singular mode kept with -n None -r 1e-06"
    ):
        cm.do()
    assert cm.mtimes() == before


def test_mkcm_runs_on_a_pipeline_never_deployed(cm):
    run_plan(cm, "mkcm", params={"flavor": "pinv"})
    assert fits.getheader(cm.cm_dm)["CMFLAVOR"] == "pinv"
