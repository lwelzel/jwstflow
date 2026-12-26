"""The 12.2 um spectral leak of the MIRI MRS, taken out of 1-D band spectra.

Light of 6.1 um reaches the 12.2 um detector in second order: band 3A (3-short) shows, at every
wavelength, a small share of the flux band 1B (1-medium) has at half that wavelength -- up to 2.8 % at
12.23 um, above half of that over 12.14-12.32 um. A source that is bright at 6 um gets a broad bump
there, and H2 0-0 S(6) at 6.109 um a ghost line at 12.217 um.

The jwst pipeline corrects it in ``calwebb_spec3`` (``spectral_leak``), but only in its own ``x1d``
products and only for point sources ("No spectral leak correction for extended source data"). Spectra a
step extracts from the cubes never pass there. :func:`correct_spectral_leak` is the same correction,

    F_3A(lambda) - leak_fraction(lambda) x F_1B(lambda / 2),

for the band spectra a stitch joins; :class:`~jwstflow.spectra.stitching.StitchSegments` applies it by
default. The leak fraction is the table of the CRDS reference type ``mrsptcorr``, shipped in
``refdata/miri_mrs/spectral_leak.ecsv`` (``scripts/build_leak_table.py``); a newer reference file is
read by path.

**Extended sources.** The fraction is calibrated on point sources. Checked on the ghost of H2 S(6) in
the band cubes of four edge-on disks, both bands summed over the same circular aperture, it is
0.96 +- 0.28, 1.08 +- 0.22, 0.91 +- 0.10 and 1.31 +- 0.34 times the tabulated one: the fraction holds,
provided the two spectra hold the same light. Where they do not -- line emission that reaches past the
12 um aperture but is counted in the 6 um spectrum (HV Tau C: 0.49 +- 0.04 in the extracted spectra) --
the correction is too large for that line's ghost, not for the continuum. ``relative_error`` (0.3)
carries this into FLUX_SYS.
"""

from __future__ import annotations

import logging
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

log = logging.getLogger(__name__)

#: The bundled table (wavelength in band 3A, share of the 1B flux at half of it).
LEAK_TABLE = Path(__file__).resolve().parents[1] / "refdata" / "miri_mrs" / "spectral_leak.ecsv"
#: Where the leak is strongest [um], in band 3A; band 1B is read at half of it.
LEAK_PEAK_UM = 12.23
#: Where the leak fraction exceeds half its peak [um].
LEAK_WINDOW_UM = (12.135, 12.318)
#: 1-sigma of the leak relative to itself for spectra of extended sources (see the module text).
LEAK_RELATIVE_ERROR = 0.3


@lru_cache(maxsize=8)
def leak_fraction(reference: str | Path | None = None) -> tuple[np.ndarray, np.ndarray, str]:
    """(wavelength [um], leak fraction, name of the reference) -- the bundled table, or the ``LEAKCOR``
    extension of a CRDS ``mrsptcorr`` file given by path."""
    if reference is None:
        from astropy.table import Table

        table = Table.read(LEAK_TABLE, format="ascii.ecsv")
        wave, fraction = table["wavelength_um"], table["leak_fraction"]
        name = str(table.meta["source"])
    else:
        from astropy.io import fits

        path = Path(reference).expanduser()
        with fits.open(path) as hdul:
            if "LEAKCOR" not in hdul:
                raise ValueError(f"{path}: no LEAKCOR extension (a CRDS mrsptcorr reference file is expected)")
            data = hdul["LEAKCOR"].data
            wave, fraction = data["WAVELENGTH"].copy(), data["FRAC_LEAK"].copy()
        name = path.name
    return np.asarray(wave, dtype=float), np.asarray(fraction, dtype=float), name


def leaked_flux(wave: np.ndarray, donor_wave: np.ndarray, donor_flux: np.ndarray,
                reference: str | Path | None = None) -> np.ndarray:
    """The flux band 1B leaks into band 3A at ``wave`` [um], in the units of ``donor_flux`` (jwst's
    formula: the donor at half the wavelength times the leak fraction; 0 where the table ends)."""
    ref_wave, fraction, _ = leak_fraction(reference)
    return (np.interp(wave, 2.0 * np.asarray(donor_wave, dtype=float), donor_flux)
            * np.interp(wave, ref_wave, fraction, left=0.0, right=0.0))


def _band(segments: list[dict[str, Any]], channel: str, at_um: float) -> dict[str, Any] | None:
    """The MRS segment of ``channel`` (from its CHANNEL keyword) whose range holds ``at_um``."""
    for seg in segments:
        w = seg["WAVELENGTH"]
        if channel in str(seg.get("channel", "")) and len(w) and w.min() < at_um < w.max():
            return seg
    return None


def correct_spectral_leak(segments: list[dict[str, Any]], *, relative_error: float = LEAK_RELATIVE_ERROR,
                          reference: str | Path | None = None, enabled: bool = True) -> dict[str, Any]:
    """Subtract the leak from the band-3A segment in place; return the record of what was done.

    ``segments`` are the stitcher's segment dicts: ``label``, ``channel`` (the MRS CHANNEL keyword, empty
    for anything else), ``leak_corrected`` (the file says S_SPLEAK = COMPLETE) and the valid,
    wavelength-ordered WAVELENGTH / FLUX / FLUX_ERROR / FLUX_SYS arrays, on their extracted flux scale
    (before any rescaling: the leak is a share of the light as detected). The error of the subtracted
    flux goes into FLUX_ERROR, ``relative_error`` times the leak into FLUX_SYS.

    The record is empty when no segment is band 3A; ``applied`` is False, with the ``reason``, when it
    was corrected before, band 1B is not among the segments, or the correction is not ``enabled``.
    """
    target = _band(segments, "3", LEAK_PEAK_UM)
    if target is None:
        return {}
    if target.get("leak_corrected"):
        return {"applied": False, "segment": target["label"], "reason": "corrected before (S_SPLEAK = COMPLETE)"}
    if not enabled:
        return {"applied": False, "segment": target["label"], "reason": "switched off (spectral_leak: false)"}
    donor = _band(segments, "1", LEAK_PEAK_UM / 2)
    if donor is None:
        log.warning("%s carries the 12.2 um spectral leak and cannot be corrected: no spectrum of band 1-medium "
                    "(6.1 um) among the segments %s", target["label"], [s["label"] for s in segments])
        return {"applied": False, "segment": target["label"], "reason": "no 1-medium spectrum among the segments"}
    wave = target["WAVELENGTH"]
    leak = leaked_flux(wave, donor["WAVELENGTH"], donor["FLUX"], reference)
    leak_error = leaked_flux(wave, donor["WAVELENGTH"], np.nan_to_num(donor["FLUX_ERROR"]), reference)
    inside = (wave >= LEAK_WINDOW_UM[0]) & (wave <= LEAK_WINDOW_UM[1])
    level = float(np.median(target["FLUX"][inside])) if inside.any() else float("nan")
    target["FLUX"] = target["FLUX"] - leak
    target["FLUX_ERROR"] = np.hypot(target["FLUX_ERROR"], leak_error)
    target["FLUX_SYS"] = np.hypot(target["FLUX_SYS"], np.abs(leak) * float(relative_error))
    peak = int(np.argmax(np.abs(leak)))
    record = {"applied": True, "segment": target["label"], "from": donor["label"],
              "reference": leak_fraction(reference)[2], "relative_error": float(relative_error),
              "peak_um": float(wave[peak])}
    if np.isfinite(level) and level > 0:     # shares of the flux there, for the log and the figures
        record["share_of_flux"] = float(np.median(leak[inside]) / level)
        record["peak_share_of_flux"] = float(leak[peak] / level)
        log.info("%s: 12.2 um leak of %s subtracted: %.1f %% of the flux over %.2f-%.2f um, at most %.1f %% at %.3f um",
                 target["label"], donor["label"], 100 * record["share_of_flux"], *LEAK_WINDOW_UM,
                 100 * record["peak_share_of_flux"], record["peak_um"])
    else:
        log.info("%s: 12.2 um leak of %s subtracted", target["label"], donor["label"])
    return record
