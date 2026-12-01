"""The response matrix pair in calib/: its file names and the checks the calibration plans share."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ..operate.tasks import Task

# In rootdir/calib. The FPS gets them relative to the run's cwd, rootdir/work (63 chars max).
POKES, DONE = "RMmodesDM.fits", "RMmodesWFS.fits"
SRC_POKES, SRC_DONE = "RMmodesDM.src.fits", "RMmodesWFS.src.fits"
INPROGRESS, PREV = "RMmodesWFS.inprogress.fits", "RMmodesWFS.prev.fits"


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
