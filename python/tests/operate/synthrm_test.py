"""The synthrm plan and the SynthRM task, on a Hadamard pair over a 4 x 3 [dmhint] whose WFS
(4 x 5) is the pokes through a random linear map G."""

from __future__ import annotations

import numpy as np
import pytest
from astropy.io import fits

from moka.aoalg.bases import hadamard, kl, kl_variances, mmse_extend
from moka.errors import TaskCannotRunError, TaskDidNotSucceedError
from moka.operate.plans import PLANS, Step
from moka.operate.tasks import TASKS

from .mkpokes_test import DMHINT

DM, WFS = (3, 4), (4, 5)  # numpy (y, x)
HINTED = np.ones(DM, bool)
CORE_A = np.ones(DM, bool)
CORE_A[[0, 0, 2, 2], [0, 3, 0, 3]] = False
CORE_B = np.roll(CORE_A, 1, axis=1)
N_ACT = int(HINTED.sum())


def _write_pair(calib, g, cube, **header):
    fits.writeto(calib / "RMmodesDM.fits", cube, fits.Header(header), overwrite=True)
    wfs = (cube.reshape(len(cube), -1) @ g).reshape(len(cube), *WFS).astype(np.float32)
    fits.writeto(calib / "RMmodesWFS.fits", wfs, overwrite=True)


def _mask_file(calib, mask):
    fits.writeto(calib / "dmmask.fits", mask.astype(np.uint8), overwrite=True)


@pytest.fixture
def synth(make_tmp_pipeline, pp_env, request):
    pp = make_tmp_pipeline(getattr(request, "param", DMHINT))
    pp.calib = calib = pp.root_folder / "calib"
    calib.mkdir()
    pp.g = np.random.default_rng(19).normal(size=(N_ACT, WFS[0] * WFS[1]))
    pp.pokes = hadamard(HINTED)
    _write_pair(
        calib,
        pp.g,
        pp.pokes,
        POKETYPE="had",
        POKEMASK="hinted",
        POKESEED=5,
        POKESCAL=2.0,
    )
    pp.names = ("RMmodesDM", "RMmodesWFS")
    pp.orig = [(calib / f"{n}.fits").read_bytes() for n in pp.names]

    def do(**params):
        pp.task_do(TASKS["SynthRM"](pp, None, params))
        return [fits.getdata(calib / f"{n}.fits") for n in pp.names]

    pp.do = do
    pp.mtimes = lambda: [(calib / f"{n}.fits").stat().st_mtime_ns for n in pp.names]
    pp.header = lambda: fits.getheader(calib / "RMmodesDM.fits")
    return pp


def _resp(target, g):
    return (target.reshape(len(target), -1) @ g).reshape(len(target), *WFS)


def test_plan_has_one_step_a_positional_basis_and_n_e():
    plan = PLANS["synthrm"]
    assert plan.steps == (Step("SynthRM"),)
    basis, nmodes, prior = plan.params
    assert (basis.name, basis.positional, basis.default) == ("basis", True, "kl")
    assert (nmodes.name, nmodes.type, nmodes.short) == ("nmodes", int, "n")
    assert (prior.name, prior.type, prior.short) == ("prior", float, "e")


def test_a_run_writes_the_kl_pair_and_keeps_the_measured_one_as_src(synth):
    dm, wfs = synth.do()
    expected = kl(HINTED)
    assert dm.dtype.itemsize == wfs.dtype.itemsize == 4 and dm.dtype.kind == "f"
    assert np.array_equal(dm, expected)
    assert np.allclose(wfs, _resp(expected, synth.g), rtol=1e-5, atol=1e-5)
    h = synth.header()
    assert (h["POKETYPE"], h["RMSYNTH"], h["RMSRC"], h["POKEMASK"]) == (
        "kl",
        "kl",
        "had",
        "hinted",
    )
    assert not {"POKESEED", "POKESCAL", "RMNCUT", "RMPRIOR"} & set(h)
    assert fits.getheader(synth.calib / "RMmodesWFS.fits")["NAXIS3"] == N_ACT - 1
    for name, original in zip(synth.names, synth.orig):
        assert (synth.calib / f"{name}.src.fits").read_bytes() == original


def test_a_repeat_is_a_no_op_and_n_rewrites_from_src(synth):
    full_dm, full_wfs = synth.do()
    before = synth.mtimes()
    synth.do()
    assert synth.mtimes() == before
    dm, wfs = synth.do(nmodes=5)
    assert synth.header()["RMNCUT"] == 5
    assert np.array_equal(dm, full_dm[:5]) and np.allclose(wfs, full_wfs[:5], atol=1e-5)


def test_prior_scales_mode_k_by_the_root_variance_ratio(synth):
    full_dm, full_wfs = synth.do()
    dm, wfs = synth.do(prior=0.5)
    var = kl_variances(HINTED)
    scale = np.sqrt(var / var[0])[:, None, None]
    assert synth.header()["RMPRIOR"] == 0.5
    assert np.allclose(dm, full_dm * scale, rtol=1e-5, atol=1e-6)
    assert np.allclose(wfs, full_wfs * scale, rtol=1e-4, atol=1e-5)


def _measured_pair(synth, core):
    _mask_file(synth.calib, core)
    cube = mmse_extend(hadamard(core), core, HINTED)
    _write_pair(synth.calib, synth.g, cube, POKETYPE="had", POKEMASK="measured")


def test_measured_pokes_are_targeted_on_the_core_and_extended(synth):
    _measured_pair(synth, CORE_A)
    dm, wfs = synth.do()
    expected = mmse_extend(kl(CORE_A), CORE_A, HINTED)
    assert np.allclose(dm, expected, atol=1e-6)
    assert np.allclose(wfs, _resp(expected, synth.g), rtol=1e-4, atol=1e-4)
    assert synth.header()["POKEMASK"] == "measured"


def test_pokes_over_another_dmmask_fail_and_leave_the_pair(synth):
    _measured_pair(synth, CORE_A)
    _mask_file(synth.calib, CORE_B)
    before = (synth.calib / "RMmodesDM.fits").read_bytes()
    with pytest.raises(
        TaskDidNotSucceedError, match=r"span of the pokes.*mkpokes \[-m\] -f"
    ):
        synth.do()
    assert (synth.calib / "RMmodesDM.fits").read_bytes() == before


def test_a_new_pair_after_a_run_becomes_the_src(synth):
    synth.do()
    g2 = np.random.default_rng(23).normal(size=synth.g.shape)
    _write_pair(synth.calib, g2, synth.pokes, POKETYPE="had", POKEMASK="hinted")
    new = [(synth.calib / f"{n}.fits").read_bytes() for n in synth.names]
    _, wfs = synth.do()
    assert np.allclose(wfs, _resp(kl(HINTED), g2), rtol=1e-5, atol=1e-5)
    for name, content in zip(synth.names, new):
        assert (synth.calib / f"{name}.src.fits").read_bytes() == content


def test_no_pair_is_refused(synth):
    for name in synth.names:
        (synth.calib / f"{name}.fits").unlink()
    with pytest.raises(TaskCannotRunError, match="does not exist"):
        synth.do()


def test_a_synthesized_pair_without_its_src_is_refused(synth):
    synth.do()
    (synth.calib / "RMmodesWFS.src.fits").unlink()
    with pytest.raises(TaskCannotRunError, match="source pair is gone"):
        synth.do()


@pytest.mark.parametrize("n", [0, N_ACT])
def test_n_outside_the_modes_is_refused(synth, n):
    with pytest.raises(
        TaskCannotRunError, match=rf"-n {n} is not in 1\.\.{N_ACT - 1}\."
    ):
        synth.do(nmodes=n)


@pytest.mark.parametrize("synth", [""], indirect=True)
def test_no_dmhint_is_refused(synth):
    with pytest.raises(TaskCannotRunError, match=r"no \[dmhint\]"):
        synth.do()


def test_mkpokes_after_synthrm_is_not_up_to_date(synth):
    synth.do()
    assert not TASKS["MakePokes"](synth, None, {"type": "kl"}).success()
