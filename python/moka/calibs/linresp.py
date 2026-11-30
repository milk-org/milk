"""Calibration plans and tasks: mkpokes (the poke cube) and measlinresp (the response to it)."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from ..operate.plans import PLANS, Param, Plan, steps_from_list
from ..operate.tasks import TASKS, Task, TaskOnOneCompu, WaitRunEnd, stream_shape

# module, not name: mlat.py imports operate.plans, which imports us
from . import mlat as _mlat

if TYPE_CHECKING:
    from pyMilk.interfacing.fps import FPS

# In rootdir/calib. The FPS gets them relative to the run's cwd, rootdir/work (63 chars max).
POKES, DONE = "RMmodesDM.fits", "RMmodesWFS.fits"
INPROGRESS, PREV = "RMmodesWFS.inprogress.fits", "RMmodesWFS.prev.fits"


POKE_TYPES = ("had", "randhad", "zonal")


def _calib(task: Task, name: str) -> Path:
    return task.pipeline.root_folder / "calib" / name


def _rm_refusal(task: Task) -> str | None:
    """Why the response matrix pair in calib/ cannot be used; None when it can."""
    from astropy.io import fits

    for name, command in ((POKES, "mkpokes"), (DONE, "measlinresp")):
        if not _calib(task, name).is_file():
            return f"{_calib(task, name)} does not exist; run `moka {command}`."
    n, n_wfs = (fits.getheader(_calib(task, f))["NAXIS3"] for f in (POKES, DONE))
    if n != n_wfs:
        return f"{POKES} has {n} modes, {DONE} has {n_wfs}."
    return None


def _newer_than_rm(task: Task, names: Sequence[str]) -> bool:
    """Whether these calib/ files and the RM pair all exist, none of them older than an RM file."""
    outs, rms = ([_calib(task, f) for f in group] for group in (names, (POKES, DONE)))
    if not all(p.is_file() for p in outs + rms):
        return False
    mtime = lambda p: p.stat().st_mtime_ns  # noqa: E731
    return min(map(mtime, outs)) >= max(map(mtime, rms))


class MakePokes(Task):
    """Writes calib/RMmodesDM.fits over the hinted DM mask, or calib/dmmask.fits if
    params["measured"]; params["type"]; params["force"] rewrites an up-to-date cube."""

    @property
    def _type(self) -> str:
        return self.params.get("type", "had")

    @property
    def _mask(self) -> str:
        """The header POKEMASK."""
        return "measured" if self.params.get("measured") else "hinted"

    # forward() ran: with params["force"], success() is False until then
    _written = False

    def _refusal(self) -> str | None:
        if self._type not in POKE_TYPES:
            return f"unknown poke type {self._type!r}; known: {', '.join(POKE_TYPES)}."
        if self.pipeline.config.dmhint is None:
            return "no [dmhint] in conf.toml."
        return None

    def forward(self) -> None:
        """Cube numpy (n, y, x) = FITS (NAXIS1, NAXIS2, NAXIS3) = DM (xsize, ysize, n)."""
        from astropy.io import fits

        from ..aoalg import bases

        mask = self.pipeline.dm_mask(measured=self._mask == "measured")
        seed = int(np.random.default_rng().integers(2**31))
        if self._type == "zonal":
            cube = bases.zonal(mask)
        else:
            rng = np.random.default_rng(seed) if self._type == "randhad" else None
            cube = bases.hadamard(mask, rng)
        hdu = fits.PrimaryHDU(cube)
        hdu.header["POKETYPE"] = self._type
        hdu.header["POKEMASK"] = self._mask
        if self._type == "randhad":
            hdu.header["POKESEED"] = seed
        _calib(self, POKES).parent.mkdir(exist_ok=True)
        hdu.writeto(_calib(self, POKES), overwrite=True)
        self._written = True

    def success(self) -> bool:
        from astropy.io import fits

        hint = self.pipeline.config.dmhint
        if hint is None or not _calib(self, POKES).is_file():
            return False
        if self.params.get("force") and not self._written:
            return False
        h = fits.getheader(_calib(self, POKES))
        # the mask itself is not compared: a new calib/dmmask.fits needs -f
        return (h.get("POKETYPE"), h.get("POKEMASK"), h["NAXIS1"], h["NAXIS2"]) == (
            self._type,
            self._mask,
            hint.xsize,
            hint.ysize,
        )


class SetLinResp(TaskOnOneCompu):
    """Writes the measlinresp FPS (files, mlat's timing, params["ampl"]) and clears the outputs."""

    def locate_defaults(self) -> None:
        self._locate_exec("cacao-fpsexec-cacaoac-measlinresp")

    def _values(self) -> dict | None:
        """The FPS writes; None without mlat's timing."""
        timing = _mlat.timing(self.pipeline)
        if timing is None:
            return None
        values = {
            "inmodes": f"../calib/{POKES}",
            "outmodes": f"../calib/{INPROGRESS}",
            "timing.WFSfrequ": timing[0],
            "timing.hardwlatfr": timing[1],
        }
        if "ampl" in self.params:
            values["ampl"] = self.params["ampl"]
        return values

    def _refusal(self) -> str | None:
        from astropy.io import fits

        if reason := self._undeployed():
            return reason
        if not _calib(self, POKES).is_file():
            return f"{_calib(self, POKES)} does not exist; run `moka mkpokes`."
        if self._values() is None:
            return "no latency from mlat; run `moka mlat`."

        fps: FPS = self.fps  # type: ignore[assignment]
        stream = str(fps["streamin"])
        shape = stream_shape(stream)
        if shape is None:
            return f"stream {stream} does not exist."
        cube = fits.getheader(_calib(self, POKES))
        if (cube["NAXIS1"], cube["NAXIS2"]) != shape:
            return f"{POKES} is {cube['NAXIS1']} x {cube['NAXIS2']}, {stream} is {shape[0]} x {shape[1]}."
        return None

    def forward(self) -> None:
        _calib(self, INPROGRESS).unlink(missing_ok=True)
        if _calib(self, DONE).exists():
            os.replace(_calib(self, DONE), _calib(self, PREV))
        fps: FPS = self.fps  # type: ignore[assignment]
        for key, value in (self._values() or {}).items():
            fps[key] = value

    def success(self) -> bool:
        fps, values = self.fps, self._values()
        if fps is None or values is None or _calib(self, DONE).exists():
            return False
        return not _calib(self, INPROGRESS).exists() and all(
            fps[k] == v if isinstance(v, str) else np.float32(fps[k]) == np.float32(v)
            for k, v in values.items()
        )


class WaitLinResp(TaskOnOneCompu, WaitRunEnd):
    """WaitRunEnd; then a complete run's in-progress file becomes RMmodesWFS.fits."""

    def locate_defaults(self) -> None:
        self._locate_exec("cacao-fpsexec-cacaoac-measlinresp")

    @property
    def TIMEOUT(self) -> float:  # type: ignore[override]
        from astropy.io import fits

        fps: FPS = self.fps  # type: ignore[assignment]
        modes = fits.getheader(_calib(self, POKES))["NAXIS3"]
        frames = 2 * modes * (float(fps["timing.NBave"]) + float(fps["timing.NBexcl"]))
        return (
            2
            * frames
            * float(fps["procinfo.loopcntMax"])
            / float(fps["timing.WFSfrequ"])
            + 10
        )

    def forward(self) -> None:
        fps: FPS = self.fps  # type: ignore[assignment]
        try:  # the procinfo file goes when the run exits: hold it from now
            pinfo = fps.pinfo_struct
        except FileNotFoundError:
            pinfo = None
        super().forward()
        if not self._ended():
            return
        done, total = (pinfo.loopcnt if pinfo else 0), int(fps["procinfo.loopcntMax"])
        if done < total:
            self.failure_reason = f"measlinresp ended after {done} of {total} cycles; partial result in {INPROGRESS}, last good one in {PREV}."
        elif not _calib(self, INPROGRESS).is_file():
            self.failure_reason = f"measlinresp completed but wrote no {INPROGRESS}."
        else:
            os.replace(_calib(self, INPROGRESS), _calib(self, DONE))

    def success(self) -> bool:
        return (
            super().success()
            and _calib(self, DONE).is_file()
            and not _calib(self, INPROGRESS).exists()
        )


for _task in (MakePokes, SetLinResp, WaitLinResp):
    TASKS.register(_task.__name__, _task)
for _plan in (
    Plan(
        "mkpokes",
        steps_from_list(["MakePokes"]),
        params=(
            Param("type", default="had", positional=True, choices=POKE_TYPES),
            Param(
                "measured",
                bool,
                short="m",
                help="Poke over calib/dmmask.fits (from mkmasks), not the hinted mask.",
            ),
            Param("force", bool, short="f", help="Rewrite an up-to-date cube."),
        ),
        help="Write the poke cube calib/RMmodesDM.fits.",
    ),
    Plan(
        "measlinresp",
        steps_from_list(
            ["RunStart[acquWFS]", "SetLinResp", "RunStart[measlinresp]", "WaitLinResp"]
        ),
        params=(
            Param(
                "ampl",
                float,
                short="a",
                help="Poke amplitude, written to the FPS (the FPS's own if not given).",
            ),
        ),
        help="Measure the response matrix calib/RMmodesWFS.fits.",
    ),
):
    PLANS.register(_plan.name, _plan)
