"""The synthrm plan: the response matrix pair in calib/, re-targeted to another basis."""

from __future__ import annotations

import shutil

import numpy as np

from ..operate.plans import PLANS, Param, Plan, steps_from_list
from ..operate.tasks import TASKS, Task

from . import rmfiles as _rm

SYNTH_BASES = ("kl",)


class SynthRM(Task):
    """Writes calib/RMmodes{DM,WFS}.fits as the response to the params["basis"] modes (the first
    params["nmodes"], scaled by params["prior"]), from the pair kept in calib/RMmodes*.src.fits.
    """

    @property
    def _args(self) -> tuple[str, int | None, float | None]:
        p = self.params
        return p.get("basis", "kl"), p.get("nmodes"), p.get("prior")

    def _synthesized(self) -> bool:
        """Whether the pair in calib/ is the result of a synthrm."""
        from astropy.io import fits

        return "RMSYNTH" in fits.getheader(_rm._calib(self, _rm.POKES))

    def _source(self) -> tuple[str, str]:
        """The names of the source pair."""
        if self._synthesized():
            return _rm.SRC_POKES, _rm.SRC_DONE
        return _rm.POKES, _rm.DONE

    def _refusal(self) -> str | None:
        from astropy.io import fits

        if self.pipeline.config.dmhint is None:
            return "no [dmhint] in conf.toml."
        if _rm._calib(self, _rm.POKES).is_file() and self._synthesized():
            if not all(
                _rm._calib(self, f).is_file() for f in (_rm.SRC_POKES, _rm.SRC_DONE)
            ):
                return (
                    f"calib/{_rm.POKES} is synthesized and its source pair is gone; "
                    "run `moka mkpokes` and `moka measlinresp`."
                )
            names = _rm.SRC_POKES, _rm.SRC_DONE
            n, n_wfs = (fits.getheader(_rm._calib(self, f))["NAXIS3"] for f in names)
            if n != n_wfs:
                return f"{names[0]} has {n} modes, {names[1]} has {n_wfs}."
        elif refusal := _rm._rm_refusal(self):
            return refusal
        nmodes = self._args[1]
        header = fits.getheader(_rm._calib(self, self._source()[0]))
        mask = self.pipeline.dm_mask(measured=header.get("POKEMASK") == "measured")
        top = int(np.sum(mask)) - 1
        if nmodes is not None and not 1 <= nmodes <= top:
            return f"-n {nmodes} is not in 1..{top}."
        return None

    def forward(self) -> None:
        from astropy.io import fits

        from ..aoalg import bases

        basis, nmodes, prior = self._args
        if not self._synthesized():
            for src, name in ((_rm.SRC_POKES, _rm.POKES), (_rm.SRC_DONE, _rm.DONE)):
                shutil.copy2(_rm._calib(self, name), _rm._calib(self, src))
        names = self._source()
        src_dm, src_wfs = (fits.getdata(_rm._calib(self, f)) for f in names)
        head_dm, head_wfs = (fits.getheader(_rm._calib(self, f)) for f in names)
        measured = head_dm.get("POKEMASK") == "measured"
        mask = self.pipeline.dm_mask(measured=measured)
        hinted = self.pipeline.dm_mask(measured=False)
        target = bases.kl(mask)[:nmodes]
        if prior is not None:
            var = bases.kl_variances(mask)[: len(target)]
            target = target * ((var / var[0]) ** prior)[:, None, None]
        target = bases.mmse_extend(target, mask, hinted)  # no-op unless -m pokes
        try:
            wfs = bases.synthesize(src_dm, src_wfs, target)
        except ValueError as error:
            self.failure_reason = (
                f"{error}: the pokes are not over the current masks; "
                "remake them (`moka mkpokes [-m] -f`)."
            )
            return
        source = head_dm.get("POKETYPE", "none")
        for key in ("POKESEED", "POKESCAL"):
            head_dm.remove(key, ignore_missing=True)
        head_dm["POKETYPE"] = basis
        head_dm["RMSYNTH"] = basis
        head_dm["RMSRC"] = source
        if nmodes is not None:
            head_dm["RMNCUT"] = nmodes
        if prior is not None:
            head_dm["RMPRIOR"] = prior
        fits.PrimaryHDU(target.astype(np.float32), head_dm).writeto(
            _rm._calib(self, _rm.POKES), overwrite=True
        )
        fits.PrimaryHDU(wfs.astype(np.float32), head_wfs).writeto(
            _rm._calib(self, _rm.DONE), overwrite=True
        )

    def success(self) -> bool:
        """Both .src files exist, the pair in calib/ is of these parameters, and neither of its
        files is older than a .src file."""
        from astropy.io import fits

        basis, nmodes, prior = self._args
        src, cur = (_rm.SRC_POKES, _rm.SRC_DONE), (_rm.POKES, _rm.DONE)
        paths = [_rm._calib(self, f) for f in src + cur]
        if not all(p.is_file() for p in paths):
            return False
        h = fits.getheader(paths[2])
        if h.get("RMSYNTH") != basis or h.get("RMNCUT") != nmodes:
            return False
        if (prior is None) != ("RMPRIOR" not in h):
            return False
        if prior is not None and not np.isclose(h["RMPRIOR"], prior):
            return False
        mtime = [p.stat().st_mtime_ns for p in paths]
        return min(mtime[2:]) >= max(mtime[:2])


TASKS.register("SynthRM", SynthRM)
PLANS.register(
    "synthrm",
    Plan(
        "synthrm",
        steps_from_list(["SynthRM"]),
        accepts="cold_or_consistent",
        params=(
            Param("basis", default="kl", positional=True, choices=SYNTH_BASES),
            Param(
                "nmodes",
                int,
                short="n",
                help="Keep the first NMODES modes (all if not given).",
            ),
            Param(
                "prior",
                float,
                short="e",
                help="Scale mode k by (variance_k / variance_0)^PRIOR (none if not given); "
                "0.5 makes `mkcm tikhonov` the MMSE reconstructor.",
            ),
        ),
        help="Re-target the response matrix pair in calib/ to another basis.",
    ),
)
