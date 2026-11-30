"""The mkmasks plan: the DM and WFS masks and energy maps, from the response matrix pair in calib/
(as cacao's RMmkmask)."""

from __future__ import annotations

import numpy as np

from ..operate.plans import PLANS, Param, Plan, steps_from_list
from ..operate.tasks import TASKS, Task

# module, not names: linresp may be mid-import (cycle via plans)
from . import linresp as _lr

# p0,c0,p1,c1. WFS: cacao's, for a mostly dark frame. DM: over the hinted actuators, mostly lit,
# cacao's would cut about 40% of them; 0.1 x the median instead.
# The keys are the params, in the order of bases.zonal_rms()'s maps.
DEFAULT_RULES = {"dm": "0.5,0.1,0,0", "wfs": "0.2,0.5,0.5,0.5"}
# per key; the masks are the ones dm_mask() and `moka show` read
MAP, MASK = "{}map.fits", "{}mask.fits"


def _rule(text: str) -> tuple[float, float, float, float]:
    """(p0, c0, p1, c1) from "p0,c0,p1,c1", percentiles in [0, 1]; ValueError if malformed."""
    p0, c0, p1, c1 = map(float, text.split(","))
    if not (0 <= p0 <= 1 and 0 <= p1 <= 1):
        raise ValueError(text)
    return p0, c0, p1, c1


class MakeMasks(Task):
    """Writes calib/{dm,wfs}{map,mask}.fits from calib/RMmodes{DM,WFS}.fits; params dm, wfs."""

    def _text(self, key: str) -> str:
        return self.params.get(key) or DEFAULT_RULES[key]

    def _refusal(self) -> str | None:
        from astropy.io import fits

        for key in DEFAULT_RULES:
            try:
                _rule(self._text(key))
            except ValueError:
                return f"--{key} {self._text(key)!r} is not P0,C0,P1,C1 with P0, P1 in [0, 1]."
        refusal = _lr._rm_refusal(self)
        if refusal is not None:
            return refusal
        h = fits.getheader(_lr._calib(self, _lr.POKES))
        # () without a [dmhint]: the shapeless all-true mask, which fits any cube
        hinted = np.shape(self.pipeline.dm_mask(measured=False))
        if hinted and hinted != (h["NAXIS2"], h["NAXIS1"]):
            return (
                f"{_lr.POKES} is {h['NAXIS1']} x {h['NAXIS2']}, "
                f"the hinted DM mask {hinted[1]} x {hinted[0]}."
            )
        return None

    def forward(self) -> None:
        from astropy.io import fits

        from ..aoalg import bases

        pokes, wfs = (fits.getdata(_lr._calib(self, f)) for f in (_lr.POKES, _lr.DONE))
        maps = dict(zip(DEFAULT_RULES, bases.zonal_rms(pokes, wfs)))
        # DM: percentiles over, and mask within, the hinted actuators
        hinted = np.broadcast_to(self.pipeline.dm_mask(measured=False), pokes.shape[1:])
        for key, rms in maps.items():
            mask = bases.percentile_mask(
                rms, _rule(self._text(key)), hinted if key == "dm" else None
            )
            fits.writeto(
                _lr._calib(self, MAP.format(key)),
                rms.astype(np.float32),
                overwrite=True,
            )
            fits.writeto(
                _lr._calib(self, MASK.format(key)),
                mask.astype(np.uint8),
                fits.Header({"MASKRULE": self._text(key)}),
                overwrite=True,
            )

    def success(self) -> bool:
        """All four files, the masks of these rules, none older than an RM file."""
        from astropy.io import fits

        names = [f.format(key) for key in DEFAULT_RULES for f in (MAP, MASK)]
        return _lr._newer_than_rm(self, names) and all(
            fits.getheader(_lr._calib(self, MASK.format(key))).get("MASKRULE")
            == self._text(key)
            for key in DEFAULT_RULES
        )


TASKS.register("MakeMasks", MakeMasks)
PLANS.register(
    "mkmasks",
    Plan(
        "mkmasks",
        steps_from_list(["MakeMasks"]),
        accepts="cold_or_consistent",
        params=tuple(
            Param(
                key,
                short=key[0],
                help=f"{key.upper()} mask rule P0,C0,P1,C1: keep RMS > C0 * P(P0) + C1 * P(P1) "
                f"({rule} if not given).",
            )
            for key, rule in DEFAULT_RULES.items()
        ),
        help="Compute the DM and WFS masks from the response matrix pair.",
    ),
)
