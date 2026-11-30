"""The mkmasks plan and the MakeMasks task, on a Hadamard pair over a 3 x 4 DM whose zonal response
is known: a 4 x 5 WFS, one weak actuator, one dark pixel row."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from moka.aoalg.bases import hadamard
from moka.errors import TaskCannotRunError
from moka.operate.plans import PLANS, Step
from moka.operate.tasks import TASKS

from .mkpokes_test import BEAM, DMHINT

DM, WFS = (3, 4), (4, 5)  # numpy (y, x)


@pytest.fixture
def masks(make_tmp_pipeline, pp_env, request):
    pp = make_tmp_pipeline(getattr(request, "param", ""))
    calib = pp.root_folder / "calib"
    calib.mkdir()
    rng = np.random.default_rng(17)
    zonal = 1 + rng.random((12, *WFS))
    zonal[5] *= 0.01  # a weak actuator: (1, 1)
    zonal[:, 0] = 0  # a dark pixel row
    pokes = hadamard(np.ones(DM, bool))
    fits.writeto(calib / "RMmodesDM.fits", pokes)
    wfs = np.tensordot(pokes.reshape(16, 12), zonal, 1).astype(np.float32)
    fits.writeto(calib / "RMmodesWFS.fits", wfs)

    def do(**params):
        pp.task_do(TASKS["MakeMasks"](pp, None, params))
        return [fits.getdata(calib / f) for f in ("dmmask.fits", "wfsmask.fits")]

    pp.do, pp.zonal = do, zonal
    return pp


def test_plan_has_one_step_and_d_w():
    plan = PLANS["mkmasks"]
    assert plan.steps == (Step("MakeMasks"),)
    assert [(p.name, p.short) for p in plan.params] == [("dm", "d"), ("wfs", "w")]


def test_default_rule_drops_the_weak_actuator_and_the_dark_row(masks):
    dm, wfs = masks.do()
    expected = np.ones(DM, np.uint8)
    expected[1, 1] = 0
    assert (dm == expected).all()
    assert (wfs[0] == 0).all() and (wfs[1:] == 1).all()
    assert (masks.dm_mask() == expected.astype(bool)).all()


def test_maps_are_the_total_rms_of_the_zonal_response(masks):
    masks.do()
    calib = masks.root_folder / "calib"
    dm, wfs = (fits.getdata(calib / f) for f in ("dmmap.fits", "wfsmap.fits"))
    assert dm.dtype.itemsize == wfs.dtype.itemsize == 4
    rss = lambda axis: np.sqrt((masks.zonal**2).sum(axis=axis))  # noqa: E731
    assert np.allclose(dm, rss((1, 2)).reshape(DM), rtol=1e-4)
    assert np.allclose(wfs, rss(0), rtol=1e-4, atol=1e-4)


def test_rule_is_recorded_and_a_same_rule_rerun_is_left_alone(masks):
    masks.do(dm="0,1,0,0")
    path = masks.root_folder / "calib" / "dmmask.fits"
    assert fits.getheader(path)["MASKRULE"] == "0,1,0,0"
    before = path.stat().st_mtime_ns
    dm, _ = masks.do(dm="0,1,0,0")
    assert path.stat().st_mtime_ns == before
    # strictly above the minimum: the weak actuator goes
    assert dm.sum() == 11


@pytest.mark.parametrize("masks", [DMHINT + BEAM], indirect=True)
def test_actuators_outside_the_hinted_mask_are_excluded(masks):
    dm, _ = masks.do()
    hinted = masks.dm_mask(measured=False)
    assert not hinted.all() and not (dm.astype(bool) & ~hinted).any()
    assert dm.sum() == hinted.sum() - 1  # and the weak actuator


@pytest.mark.parametrize("rule", ["0.2,0.5,0.5", "0.2,0.5,1.5,0.5", "a,b,c,d"])
def test_malformed_rule_is_refused(masks, rule):
    with pytest.raises(TaskCannotRunError, match="is not P0,C0,P1,C1"):
        masks.do(wfs=rule)
