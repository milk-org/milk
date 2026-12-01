"""The mkcm plan: the control matrix pair, from the response matrix pair in calib/."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..operate.plans import PLANS, Param, Plan, steps_from_list
from ..operate.tasks import TASKS, Task

from . import rmfiles as _rm

CM_FLAVORS = ("tsvd", "tikhonov", "pinv")
DEFAULT_RCOND = 1e-6
CM_WFS, CM_DM = "CMmodesWFS.fits", "CMmodesDM.fits"
# (file in calib/, the RM file of its shape, the param that turns it off, its header keyword)
MASKS = (
    ("wfsmask.fits", _rm.DONE, "no_wmask", "CMWMASK"),
    ("dmmask.fits", _rm.POKES, "no_dmask", "CMDMASK"),
)


class MakeCM(Task):
    """Writes calib/CMmodes{WFS,DM}.fits from calib/RMmodes{DM,WFS}.fits; params flavor, nmodes,
    reg. It honours calib/wfsmask.fits and calib/dmmask.fits when they exist, unless
    params["no_wmask"], params["no_dmask"]."""

    def _masks(self) -> list[Path | None]:
        """[WFS mask, DM mask]: the file to honour, None when absent or turned off."""
        paths = [(_rm._calib(self, name), off) for name, _, off, _ in MASKS]
        return [
            p if p.is_file() and not self.params.get(off) else None for p, off in paths
        ]

    @property
    def _args(self) -> tuple[str, int | None, float]:
        p = self.params
        return p.get("flavor", "tsvd"), p.get("nmodes"), p.get("reg", DEFAULT_RCOND)

    def _refusal(self) -> str | None:
        from astropy.io import fits

        flavor, nmodes, reg = self._args
        if flavor not in CM_FLAVORS:
            return f"unknown CM flavor {flavor!r}; known: {', '.join(CM_FLAVORS)}."
        refusal = _rm._rm_refusal(self)
        if refusal is not None:
            return refusal
        n = fits.getheader(_rm._calib(self, _rm.POKES))["NAXIS3"]
        if flavor == "tikhonov" and "reg" not in self.params:
            return "tikhonov needs -r REG."
        if reg < 0:
            return f"-r {reg} is negative."
        if nmodes is not None and not 1 <= nmodes <= n:
            return f"-n {nmodes} is not in 1..{n}."
        for path, (name, rm, off, _) in zip(self._masks(), MASKS):
            if path is None:
                continue
            mine, its = (
                f"{h['NAXIS1']} x {h['NAXIS2']}"
                for h in map(fits.getheader, (path, _rm._calib(self, rm)))
            )
            if mine != its:
                flag = "--" + off.replace("_", "-")
                return f"{name} is {mine}, {rm} is {its}; run `moka mkmasks` or use {flag}."
        return None

    def forward(self) -> None:
        from astropy.io import fits
        from ..aoalg import bases, recon

        flavor, nmodes, reg = self._args
        rm = [fits.getdata(_rm._calib(self, f)) for f in (_rm.POKES, _rm.DONE)]
        wmask, dmask = (
            None if p is None else fits.getdata(p).astype(bool) for p in self._masks()
        )
        if wmask is not None:  # pixels outside it do not enter the inversion
            rm[1] = rm[1] * wmask
        try:
            if flavor == "tikhonov":
                cm_wfs, cm_dm, sv = recon.cm_tikhonov(*rm, reg, nmodes)
            else:
                cm_wfs, cm_dm, sv = getattr(recon, f"cm_{flavor}")(*rm, nmodes, reg)
        except ValueError as error:
            self.failure_reason = f"{error} with -n {nmodes} -r {reg}."
            return
        if wmask is not None:
            cm_wfs = cm_wfs * wmask  # exact zeros where the SVD left rounding noise
        if dmask is not None:
            """The loop modes drive the actuators of the mask; the others of the hinted mask
            (of the whole DM without [dmhint]) follow them, as mkpokes -m does."""
            hinted = self.pipeline.dm_mask(measured=False)
            cm_dm = bases.mmse_extend(cm_dm * dmask, dmask, hinted)
        kept = len(cm_wfs) if flavor != "pinv" else int((sv > reg * sv[0]).sum())
        header = fits.Header({"CMFLAVOR": flavor, "CMREG": reg, "CMNKEPT": kept})
        header["CMWMASK"], header["CMDMASK"] = wmask is not None, dmask is not None
        if nmodes is not None:
            header["CMNCUT"] = nmodes
        primary = fits.PrimaryHDU(cm_wfs.astype(np.float32), header.copy())
        fits.HDUList([primary, fits.ImageHDU(sv, name="SINGVALS")]).writeto(
            _rm._calib(self, CM_WFS), overwrite=True
        )
        fits.PrimaryHDU(cm_dm.astype(np.float32), header).writeto(
            _rm._calib(self, CM_DM), overwrite=True
        )

    def success(self) -> bool:
        """Both files, of these parameters and mask choices, none older than an RM file or a
        mask it honours."""
        from astropy.io import fits

        flavor, nmodes, reg = self._args
        if not _rm._newer_than_rm(self, (CM_WFS, CM_DM)):
            return False
        masks = self._masks()
        made = min(_rm._calib(self, f).stat().st_mtime_ns for f in (CM_WFS, CM_DM))
        if any(p is not None and p.stat().st_mtime_ns > made for p in masks):
            return False
        return all(
            (h.get("CMFLAVOR"), h.get("CMNCUT")) == (flavor, nmodes)
            and [bool(h.get(m[3])) for m in MASKS] == [p is not None for p in masks]
            and np.isclose(h.get("CMREG", np.nan), reg, rtol=1e-6, atol=0)
            for h in (fits.getheader(_rm._calib(self, f)) for f in (CM_WFS, CM_DM))
        )


TASKS.register("MakeCM", MakeCM)
PLANS.register(
    "mkcm",
    Plan(
        "mkcm",
        steps_from_list(["MakeCM"]),
        accepts="cold_or_consistent",  # brief §1: mkcm works on a pipeline not deployed
        params=(
            Param("flavor", default="tsvd", positional=True, choices=CM_FLAVORS),
            Param(
                "nmodes",
                int,
                short="n",
                help="Keep the first NMODES modes: singular modes, or poke modes for pinv.",
            ),
            Param(
                "reg",
                float,
                short="r",
                help="Truncation or regularisation threshold (1e-6 if not given; required for tikhonov).",
            ),
            # the tasks get them as params["no_wmask"], params["no_dmask"]
            Param("no-wmask", bool, help="Do not honour calib/wfsmask.fits."),
            Param("no-dmask", bool, help="Do not honour calib/dmmask.fits."),
        ),
        help="Compute the control matrix pair from the response matrix pair.",
    ),
)
