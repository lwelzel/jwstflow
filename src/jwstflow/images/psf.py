"""Model PSFs of imaging mosaics: the ``psf_image`` step.

Forward-modeling a resampled image (``*_i2d.fits``) -- rendering a model of the
target and comparing it with a mosaic -- needs the PSF of that mosaic at the
target. ``psf_image`` writes two products per mosaic, both in the psfcube
layout of :mod:`jwstflow.cubes.psf` (PRIMARY with the ``JWFPSF*`` keywords,
``PSF`` (nw, ny, nx), ``WAVETAB``), so :class:`~jwstflow.cubes.psf.PsfCubeProduct`
reads both and ``qa_psf_image`` draws them:

    <base>_psfcube.fits   the library: monochromatic PSFs across the filter's band,
                          sampled at the detector pixel / ``oversample``, in the
                          detector (science) frame with the sky PA of its +y
                          recorded -- the consumer path of the IFU libraries applies
                          unchanged: ``PsfCubeProduct.read(f).resampled(scale, n,
                          to_sky=True).convolve(model, waves)``
    <base>_psfi2d.fits    the PSF as the mosaic shows it: the same wavelengths on the
                          mosaic's own pixel grid and orientation (``JWFPSFFR =
                          'mosaic'``), the detector pixel, the drizzle drop and the
                          output pixel included, centred on the central pixel; and
                          ``BAND``, the band-integrated PSF of a source with
                          F_nu ~ lambda^``spectral_index`` (0: flat F_nu, the
                          reference of JWST's photometric calibration)

Both carry ``EXPOSURES`` (the exposures the target fell on: detector, pixel,
PA of the detector's +y, weight) and, in ``WAVETAB``, next to wavelength /
psf_sum / fwhm_arcsec, the filter ``throughput`` at each slice and its
``weight`` in the band (photon counting: the integral of T(lambda) F_lambda
lambda over the slice's share of the band, unit sum) -- so a model cube is
band-integrated as sum_i weight_i x (model at lambda_i convolved with slice i),
or with its own SED.

What makes them the PSF of *this* mosaic:

* **Where the target fell.** The mosaic's table of input exposures
  (``HDRTAB``, written by image3) gives every exposure's detector, linear WCS,
  subarray origin, exposure time and start; the target's pixel on each
  detector it lands on is stpsf's detector position (the field-dependent
  wavefront), and detectors weigh by the exposure time on them (as the
  ESO-Ha 569 mosaics were combined, ``RESWHT = exptime``; with ``ivm``
  weights exposures of one filter weigh nearly alike as well). Each
  detector's PSF is computed at its own pixel scale (stpsf's, from the
  SIAF: NIRCam's short-wave detectors differ by up to 2 %).
* **The wavefront at the time.** ``opd: by_date`` loads the in-flight OPD
  measured nearest the observation from MAST (stpsf
  ``load_wss_opd_by_date``).
* **The detector.** The library is stpsf's ``OVERDIST``: geometric
  distortion, charge diffusion, IPC (NIRCam: and PPC), MIRI's cruciform
  scattering -- everything but the integration over a pixel.
* **The resampling.** Each detector's slices are turned by the angle between
  its +y and the mosaic's +y; the detector pixel, the drizzle drop (``PIXFRAC``
  x the input pixel, both in the detector frame) and the area of the output
  pixel are convolved in -- the PSF of a well-dithered drizzled image (Fruchter
  & Hook 2002) -- and sampled at the mosaic's pixel centres
  (``pixel_response``: ``drizzle``; ``detector`` keeps only the detector
  pixel, ``none`` the optical PSF).

The exposures' WCS in ``HDRTAB`` is the linear (FITS) part of their solution,
good to a few pixels across a detector -- plenty for a PSF that changes over
hundreds of pixels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import Field

from ..cubes.psf.grid import subsample_wavelengths
from ..cubes.psf.product import PSFCUBE_SUFFIX, PsfCubeProduct
from ..steps import RunContext, Step, StepParams

log = logging.getLogger(__name__)

#: Product suffix of the PSF of a mosaic on its own grid (``*_psfi2d.fits``).
PSFI2D_SUFFIX = "psfi2d"

#: stpsf's names of detectors whose header names differ (NIRCam long wave, the MIRI imager).
STPSF_DETECTOR = {"NRCALONG": "NRCA5", "NRCBLONG": "NRCB5", "MIRIMAGE": "MIRIM"}
#: stpsf's class per INSTRUME.
STPSF_CLASS = {"NIRCAM": "NIRCam", "MIRI": "MIRI", "NIRISS": "NIRISS"}


# --------------------------------------------------------------------------- geometry
def position_angle(here: Any, there: Any) -> float:
    """Sky position angle [deg E of N] of ``there`` seen from ``here`` (both (ra, dec) in deg)."""
    ra1, dec1, ra2, dec2 = (np.deg2rad(float(v)) for v in (*here, *there))
    y = np.sin(ra2 - ra1) * np.cos(dec2)
    x = np.cos(dec1) * np.sin(dec2) - np.sin(dec1) * np.cos(dec2) * np.cos(ra2 - ra1)
    return float(np.rad2deg(np.arctan2(y, x)) % 360.0)


def frame_angles(wcs: Any, x: float, y: float) -> tuple[float, bool]:
    """(sky PA of the array's +y at pixel (x, y) [deg E of N], whether the frame has the sky's
    handedness -- east 90 deg counter-clockwise from north, as in every JWST product)."""
    here, up, right = wcs.all_pix2world([[x, y], [x, y + 1.0], [x + 1.0, y]], 0)
    pa_y, pa_x = position_angle(here, up), position_angle(here, right)
    return pa_y, abs(((pa_y - pa_x) % 360.0) - 90.0) < 45.0      # +90 (sky) or +270 (mirrored); skew is small


@dataclass(frozen=True)
class Exposure:
    """One input exposure of a mosaic, as far as the PSF at a sky position is concerned."""

    name: str
    detector: str        #: DETECTOR as the header says it
    x: float             #: 0-based science-frame pixel of the position on the full detector
    y: float
    pa_y_deg: float      #: sky PA of the detector's +y at the position [deg E of N]
    weight: float        #: exposure time [s] (resample's RESWHT = exptime), else 1
    date: str | None     #: DATE-BEG


def mosaic_exposures(i2d: Path | str, ra: float, dec: float) -> list[Exposure]:
    """The input exposures of a mosaic that hold the sky position (ra, dec), from its ``HDRTAB``."""
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(i2d) as hdul:
        if "HDRTAB" not in hdul:
            raise ValueError(f"{Path(i2d).name}: no HDRTAB (image3's table of the input exposures); "
                             "the detector positions of the PSF are unknown")
        table = hdul["HDRTAB"].data
        names = set(table.columns.names)
        rows = [{k: row[k] for k in names} for row in table]
    base = ("CTYPE1", "CTYPE2", "CRPIX1", "CRPIX2", "CRVAL1", "CRVAL2")
    cd = ("CD1_1", "CD1_2", "CD2_1", "CD2_2")
    pc = ("PC1_1", "PC1_2", "PC2_1", "PC2_2", "CDELT1", "CDELT2")
    linear = cd if set(cd) <= names else pc if set(pc) <= names else None
    if not set(base) <= names or linear is None:
        raise ValueError(f"{Path(i2d).name}: HDRTAB lacks the exposures' WCS keywords (CTYPE/CRPIX/CRVAL and CD, or "
                         "PC + CDELT)")
    out: list[Exposure] = []
    for row in rows:
        header = fits.Header({"WCSAXES": 2, **{k: (str(row[k]).strip() if k.startswith("CTYPE") else float(row[k]))
                                               for k in (*base, *linear)}})
        wcs = WCS(header)
        x, y = (float(v) for v in wcs.all_world2pix([[float(ra), float(dec)]], 0)[0])
        nx, ny = (int(row.get(k) or 0) or 2048 for k in ("SUBSIZE1", "SUBSIZE2"))
        if not (-0.5 <= x <= nx - 0.5 and -0.5 <= y <= ny - 0.5):
            continue
        pa_y, standard = frame_angles(wcs, x, y)
        if not standard:
            raise ValueError(f"{row.get('FILENAME')}: its WCS is mirrored against the sky; not a JWST science frame")
        x0, y0 = (int(row.get(k) or 1) - 1 for k in ("SUBSTRT1", "SUBSTRT2"))
        weight = next((float(row[k]) for k in ("XPOSURE", "EFFEXPTM", "EXPTIME")
                       if row.get(k) is not None and np.isfinite(float(row[k])) and float(row[k]) > 0), 1.0)
        date = str(row.get("DATE-BEG") or "").strip() or None
        out.append(Exposure(str(row.get("FILENAME") or "").strip(), str(row.get("DETECTOR") or "").strip().upper(),
                            x + x0, y + y0, pa_y, weight, date))
    return out


@dataclass(frozen=True)
class DetectorGroup:
    """The exposures of one detector: one PSF computation at their weighted mean position."""

    detector: str
    x: float
    y: float
    pa_y_deg: float      #: weighted circular mean
    weight: float        #: summed
    n: int
    date: str | None     #: the earliest start


def group_by_detector(exposures: list[Exposure]) -> list[DetectorGroup]:
    groups: list[DetectorGroup] = []
    for det in sorted({e.detector for e in exposures}):
        sel = [e for e in exposures if e.detector == det]
        w = np.array([e.weight for e in sel])
        angle = np.deg2rad([e.pa_y_deg for e in sel])
        pa = float(np.rad2deg(np.arctan2((w * np.sin(angle)).sum(), (w * np.cos(angle)).sum())) % 360.0)
        dates = sorted(e.date for e in sel if e.date)
        groups.append(DetectorGroup(det, float(np.average([e.x for e in sel], weights=w)),
                                    float(np.average([e.y for e in sel], weights=w)), pa, float(w.sum()), len(sel),
                                    dates[0] if dates else None))
    return groups


def turn(angle_deg: float) -> float:
    """An angle difference folded into (-180, 180]."""
    return float(-((-float(angle_deg) + 180.0) % 360.0 - 180.0))


# --------------------------------------------------------------------------- the band
def band_sampling(band: Any, *, throughput_floor: float = 0.01, max_fractional_step: float = 0.02,
                  n: int | None = None, spectral_index: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(wavelengths [um], throughput there, band weights) of the PSF slices of an imaging band.

    The slices span the band where its throughput is at least ``throughput_floor`` of its peak,
    log-spaced (:func:`~jwstflow.cubes.psf.subsample_wavelengths`). Each slice stands for its share
    of the band -- from the geometric midpoints to its neighbours -- and weighs by the photons a
    source with F_nu ~ lambda^``spectral_index`` puts there: the integral of T(lambda) F_lambda
    lambda = T lambda^(index - 1) over that share; unit sum.
    """
    from .filters import throughput

    w, t = (np.asarray(a, dtype=float) for a in throughput(band))
    t = np.clip(t, 0.0, None)
    keep = t >= float(throughput_floor) * t.max()
    lo, hi = float(w[keep].min()), float(w[keep].max())
    waves = subsample_wavelengths(lo, hi, max_fractional_step=max_fractional_step, n=n)
    edges = np.concatenate([[lo], np.sqrt(waves[:-1] * waves[1:]), [hi]])
    fine = np.geomspace(lo, hi, 4001)
    density = np.interp(fine, w, t) * fine ** (float(spectral_index) - 1.0)
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(fine))])
    weights = np.diff(np.interp(edges, fine, cumulative))
    return waves, np.interp(waves, w, t), weights / weights.sum()


# --------------------------------------------------------------------------- engines
class GaussianImagingEngine:
    """Circular Gaussians at the diffraction FWHM (1.03 lambda / D): offline, for dry runs and tests.
    No diffraction structure, no detector effects."""

    name = "gaussian"
    opd_file = "none"

    def __init__(self, pixelscale_arcsec: float) -> None:
        self.pixelscale_arcsec = float(pixelscale_arcsec)

    def compute(self, instrument: str, filter_name: str, group: DetectorGroup, waves_um: np.ndarray, *,
                fov_pixels: int, oversample: int) -> tuple[np.ndarray, float]:
        from .filters import diffraction_fwhm_arcsec

        scale = self.pixelscale_arcsec / int(oversample)
        n = int(fov_pixels) * int(oversample)
        c = (n - 1) / 2.0
        yy, xx = np.indices((n, n), dtype=float)
        r2 = (yy - c) ** 2 + (xx - c) ** 2
        out = np.empty((len(waves_um), n, n))
        for i, lam in enumerate(np.asarray(waves_um, dtype=float)):
            sigma = diffraction_fwhm_arcsec(float(lam)) / 2.354820045 / scale
            out[i] = np.exp(-r2 / (2 * sigma**2)) / (2 * np.pi * sigma**2)
        return out, scale


class StpsfImagingEngine:
    """stpsf's imaging PSF at a detector position: ``calc_psf`` per wavelength, ``OVERDIST`` kept.

    Needs the ``jwstflow[psf]`` extra and the stpsf data files (``$STPSF_PATH``).
    ``opd``: ``default`` (stpsf's stock wavefront, offline), ``by_date`` (the
    in-flight OPD measured nearest the exposure; queries MAST, cached under
    ``$STPSF_PATH``) or the path of an OPD file.
    """

    name = "stpsf"

    def __init__(self, opd: str = "default") -> None:
        self.opd = opd
        self.opd_file = "default"
        self.pixelscale_arcsec: float | None = None

    def compute(self, instrument: str, filter_name: str, group: DetectorGroup, waves_um: np.ndarray, *,
                fov_pixels: int, oversample: int) -> tuple[np.ndarray, float]:
        from ..cubes.psf.engines import _import_stpsf

        stpsf = _import_stpsf()
        if instrument not in STPSF_CLASS:
            raise ValueError(f"psf_image models NIRCam, MIRI and NIRISS images, not INSTRUME={instrument!r}")
        inst = getattr(stpsf, STPSF_CLASS[instrument])()
        inst.filter = filter_name
        inst.detector = STPSF_DETECTOR.get(group.detector, group.detector)
        npix = inst._detector_npixels
        ny, nx = npix if isinstance(npix, tuple) else (npix, npix)
        inst.detector_position = (int(np.clip(round(group.x), 0, nx - 1)), int(np.clip(round(group.y), 0, ny - 1)))
        if self.opd == "by_date":
            if group.date is None:
                log.warning("opd 'by_date' but no DATE-BEG for %s; stpsf's default OPD", group.detector)
            else:
                inst.load_wss_opd_by_date(group.date, choice="closest", verbose=False, plot=False)
        elif self.opd not in ("default", ""):
            inst.pupilopd = self.opd
        self.pixelscale_arcsec = float(inst.pixelscale)
        out, scale = [], None
        for lam in np.asarray(waves_um, dtype=float):
            hdul = inst.calc_psf(monochromatic=float(lam) * 1e-6, fov_pixels=int(fov_pixels),
                                 oversample=int(oversample), add_distortion=True)
            out.append(np.asarray(hdul["OVERDIST"].data, dtype=float))
            scale = float(hdul["OVERDIST"].header["PIXELSCL"])
            self.opd_file = str(hdul[0].header.get("OPD_FILE") or hdul["OVERDIST"].header.get("OPD_FILE")
                                or self.opd)
        return np.stack(out), float(scale)


# --------------------------------------------------------------------------- the pixel response
def box_kernel(width: float) -> np.ndarray:
    """A centred box ``width`` pixels wide on the pixel grid -- edge pixels by their overlap --
    with unit sum and odd length (no shift)."""
    half = float(width) / 2.0
    n = max(0, int(np.ceil(half - 0.5)))
    offsets = np.arange(-n, n + 1, dtype=float)
    overlap = np.clip(np.minimum(offsets + 0.5, half) - np.maximum(offsets - 0.5, -half), 0.0, None)
    return overlap / overlap.sum()


def boxed(stack: np.ndarray, widths: list[float]) -> np.ndarray:
    """Slices convolved with square boxes of the given widths [pixels], along both axes."""
    from scipy.ndimage import convolve1d

    out = np.asarray(stack, dtype=float)
    for width in widths:
        kernel = box_kernel(width)
        if len(kernel) > 1:
            out = convolve1d(convolve1d(out, kernel, axis=-1, mode="constant"), kernel, axis=-2, mode="constant")
    return out


def mosaic_psf(stacks: list[np.ndarray], groups: list[DetectorGroup], waves: np.ndarray, fine_scales: list[float],
               oversample: int, shape: tuple[int, int], x0: float, y0: float, mosaic_scale: float, mosaic_pa: float,
               *, pixfrac: float = 1.0, pixel_response: str = "drizzle") -> np.ndarray:
    """The PSF as a mosaic shows it, with the source at its pixel (x0, y0): every detector's slices
    with the detector pixel and the drizzle drop convolved in (detector frame), turned onto the
    mosaic's grid and averaged over each output pixel (``drizzle``), weighted by exposure time.
    ``fine_scales``: the pixel scale [arcsec] of each detector's slices."""
    total = sum(g.weight for g in groups)
    out = np.zeros((len(waves), int(shape[0]), int(shape[1])))
    for stack, group, fine_scale in zip(stacks, groups, fine_scales):
        if pixel_response == "drizzle":
            response, sampling = boxed(stack, [float(oversample), float(pixfrac) * oversample]), "spaxel"
        elif pixel_response == "detector":
            response, sampling = boxed(stack, [float(oversample)]), "point"
        else:
            response, sampling = stack, "point"
        lib = PsfCubeProduct(response, waves, fine_scale)
        out += group.weight / total * lib.placed(shape, x0, y0, mosaic_scale,
                                                 rotation_deg=turn(group.pa_y_deg - mosaic_pa), sampling=sampling)
    return out


# --------------------------------------------------------------------------- the step
class PsfImage(Step):
    """Model PSF of an imaging mosaic at the target: a library across the band and the PSF as the mosaic shows it.

    For each ``*_i2d.fits`` (NIRCam, MIRI, NIRISS imaging) stpsf computes the
    PSF at the detector position where the target fell in every input
    exposure (the mosaic's ``HDRTAB``), at log-spaced wavelengths across the
    filter's band (where the throughput is above ``throughput_floor`` of its
    peak; adjacent wavelengths within ``max_fractional_step``), with the
    distortion and detector effects of stpsf's ``OVERDIST`` and, with ``opd:
    by_date``, the in-flight wavefront measured nearest the observation.
    Detectors weigh by the exposure time on them.

    Two products (layout: ``jwstflow.images.psf``; both readable as
    ``PsfCubeProduct``): ``*_psfcube.fits``, the library -- detector pixel /
    ``oversample`` over ``fov_arcsec``, in the frame of the detector with the
    most exposure time and its sky PA recorded, so modeling code scales and
    orients it onto any model grid as for the IFU libraries; and
    ``*_psfi2d.fits``, the PSF on the mosaic's grid and orientation with the
    detector pixel, the drizzle drop (``PIXFRAC``) and the output pixel
    convolved in (``pixel_response``), per wavelength and band-integrated
    (``BAND``, for F_nu ~ lambda^``spectral_index``). ``WAVETAB`` carries the
    throughput and band weight of every slice; ``EXPOSURES`` the exposures
    used. ``ra``/``dec`` place the PSF elsewhere than the target (default:
    the workflow's target coordinates, else ``TARG_RA``/``TARG_DEC``).
    """

    inputs = ("*_i2d.fits",)
    outputs = (PSFCUBE_SUFFIX, PSFI2D_SUFFIX)
    version = "1"

    class Params(StepParams):
        ra: float | str | None = Field(None, description="RA of the PSF's position [deg or sexagesimal] (default: "
                                       "the workflow's target coordinates, else TARG_RA)")
        dec: float | str | None = Field(None, description="Dec of the PSF's position (as ra)")
        oversample: int = Field(4, ge=2, le=16, description="library sampling: the detector pixel divided by this "
                                "(at least 2: the pixel response is convolved in on this grid)")
        fov_arcsec: float = Field(6.0, gt=0, le=60, description="angular field of the PSFs [arcsec] (rounded up "
                                  "to an odd number of detector / mosaic pixels)")
        max_fractional_step: float = Field(0.02, gt=0, le=0.5, description="wavelength sampling: adjacent PSF "
                                           "wavelengths differ by at most this fraction")
        n_wavelengths: int | None = Field(None, ge=2, description="fixed number of PSF wavelengths instead")
        throughput_floor: float = Field(0.01, gt=0, lt=1, description="the slices span the band where its "
                                        "throughput is at least this fraction of its peak")
        spectral_index: float = Field(0.0, description="BAND and the slice weights are for F_nu ~ lambda^this "
                                      "(0: flat F_nu, JWST's photometric reference)")
        engine: Literal["stpsf", "gaussian"] = Field("stpsf", description="PSF engine: stpsf, or circular "
                                                     "Gaussians at the diffraction FWHM (offline)")
        opd: str = Field("default", description="stpsf wavefront map: 'default' (offline), 'by_date' (measured "
                         "nearest the exposure, queries MAST) or an OPD file path")
        pixel_response: Literal["drizzle", "detector", "none"] = Field(
            "drizzle", description="what the mosaic product includes beyond the optics: the detector pixel, the "
            "drizzle drop and the output pixel (drizzle), the detector pixel only, or nothing")

    def run(self, inputs: list[Path], ctx: RunContext, *, ra: float | str | None = None,
            dec: float | str | None = None, oversample: int = 4, fov_arcsec: float = 6.0,
            max_fractional_step: float = 0.02, n_wavelengths: int | None = None, throughput_floor: float = 0.01,
            spectral_index: float = 0.0, engine: str = "stpsf", opd: str = "default",
            pixel_response: str = "drizzle", **params: Any) -> list[Path]:
        from astropy.io import fits
        from astropy.wcs import WCS

        from ..cubes.psf.engines import stpsf_version
        from ..data.targets import parse_coords
        from .filters import band_of

        (i2d,) = inputs
        with fits.open(i2d) as hdul:
            primary = hdul[0].header.copy()
            sci = hdul["SCI"].header.copy()
        instrument = str(primary.get("INSTRUME", "")).strip().upper()
        band = band_of(instrument, primary.get("FILTER"), primary.get("PUPIL"))
        if band is None:
            raise ValueError(f"{i2d.name}: no imaging band for {instrument} {primary.get('FILTER')}/"
                             f"{primary.get('PUPIL')}")
        if ra is not None and dec is not None:
            tra, tdec = parse_coords(ra, dec)
        elif ctx.target_coords and ctx.target_coords.get("ra") is not None:
            tra, tdec = parse_coords(ctx.target_coords["ra"], ctx.target_coords["dec"])
        else:
            tra, tdec = float(primary["TARG_RA"]), float(primary["TARG_DEC"])

        wcs = WCS(sci).celestial
        mx, my = (float(v) for v in wcs.all_world2pix([[tra, tdec]], 0)[0])
        mosaic_pa, standard = frame_angles(wcs, mx, my)
        if not standard:
            raise ValueError(f"{i2d.name}: the mosaic's WCS is mirrored against the sky")
        mosaic_scale = float(np.sqrt(abs(np.linalg.det(wcs.pixel_scale_matrix)))) * 3600.0   # the grid's own
        pixfrac = float(primary.get("PIXFRAC") or sci.get("PIXFRAC") or 1.0)
        exposures = mosaic_exposures(i2d, tra, tdec)
        if not exposures:
            raise ValueError(f"{i2d.name}: no input exposure holds RA {tra:.6f} Dec {tdec:.6f}")
        groups = group_by_detector(exposures)
        waves, thr, weights = band_sampling(band, throughput_floor=throughput_floor,
                                            max_fractional_step=max_fractional_step, n=n_wavelengths,
                                            spectral_index=spectral_index)

        ratio = float(primary.get("PXSCLRT") or 1.0)
        eng = GaussianImagingEngine(mosaic_scale / ratio) if engine == "gaussian" else StpsfImagingEngine(opd=opd)
        native = mosaic_scale / ratio
        fov_pixels = int(np.ceil(fov_arcsec / native)) | 1
        ctx.log.info("%s: %s %s at RA %.6f Dec %.6f -- %d exposure(s) on %s; %d wavelengths %.3f-%.3f um, engine %s",
                     i2d.name, instrument, band.name, tra, tdec, len(exposures),
                     ", ".join(f"{g.detector} ({g.n}, pixel {g.x:.0f},{g.y:.0f})" for g in groups), len(waves),
                     waves[0], waves[-1], eng.name)
        stacks, scales = [], []
        for group in groups:
            stack, scale = eng.compute(instrument, band.name, group, waves, fov_pixels=fov_pixels,
                                       oversample=oversample)
            stacks.append(stack)
            scales.append(scale)
        total = sum(g.weight for g in groups)

        # -- the library: every detector turned into the frame (and onto the pixel) of the one with the most
        #    exposure time
        k_ref = max(range(len(groups)), key=lambda k: groups[k].weight)
        ref, fine_scale = groups[k_ref], scales[k_ref]
        native = fine_scale * int(oversample)
        npix = stacks[k_ref].shape[-1]
        library = np.zeros_like(stacks[k_ref])
        for stack, group, scale in zip(stacks, groups, scales):
            delta = turn(group.pa_y_deg - ref.pa_y_deg)
            if abs(delta) > 1e-3 or abs(scale / fine_scale - 1.0) > 1e-6 or stack.shape[-1] != npix:
                stack = PsfCubeProduct(stack, waves, scale).resampled(fine_scale, npix, rotation_deg=delta).data
            library += group.weight / total * stack

        # -- the PSF on the mosaic's grid, centred on the central pixel
        m = int(np.ceil(fov_arcsec / mosaic_scale)) | 1
        on_mosaic = mosaic_psf(stacks, groups, waves, scales, oversample, (m, m), (m - 1) / 2.0, (m - 1) / 2.0,
                               mosaic_scale, mosaic_pa, pixfrac=pixfrac, pixel_response=pixel_response)
        band_frame = np.tensordot(weights, on_mosaic, axes=1)

        common: dict[str, Any] = {
            "JWFPSFVE": (self.version, "psf_image step version"),
            "JWFPSFKD": ("image", "PSF of an imaging mosaic (psf_image)"),
            "JWFPSFEN": (eng.name, "PSF engine"),
            "JWFPSFST": (stpsf_version() or "none", "stpsf version"),
            "JWFPSFMD": ("exact" if eng.name == "stpsf" else "analytic", "computation method"),
            "JWFPSFOP": (opd if eng.name == "stpsf" else "none", "OPD map selection"),
            "JWFPSFOF": (str(eng.opd_file)[:60], "OPD map used"),
            "JWFPSFBR": ("detector" if eng.name == "stpsf" else "none", "stpsf OVERDIST: distortion + detector"),
            "JWFPSFBD": (band.name, "imaging band"),
            "JWFPSFRA": (tra, "[deg] RA of the PSF's position"),
            "JWFPSFDE": (tdec, "[deg] Dec of the PSF's position"),
            "JWFPSFNE": (len(exposures), "exposures holding the position"),
            "JWFPSFDT": (",".join(f"{g.detector}:{g.n}" for g in groups), "detectors:exposures"),
            "JWFPSFNW": (len(waves), "number of PSF wavelengths"),
            "JWFPSFFS": (max_fractional_step, "max fractional wavelength step"),
            "JWFPSFTF": (throughput_floor, "slices span throughput >= this x peak"),
            "JWFPSFSI": (spectral_index, "BAND / weights for F_nu ~ lambda^this"),
            "JWFPSFNS": (native, "[arcsec/pix] detector pixel (of JWFPSFRD)"),
            "JWFPSFFV": (float(fov_arcsec), "[arcsec] requested angular field"),
            "JWFPSFV3": ("none", "[deg] slice +y from V3 (engine frame)"),
        }
        lib_meta = {**common,
                    "JWFPSFOV": (int(oversample), "library sampling: detector pixel/this"),
                    "JWFPSFNP": (npix, "spatial size [pix]"),
                    "JWFPSFPS": (fine_scale, "[arcsec/pix] PSF sampling"),
                    "JWFPSFFR": ("ideal", "slices in the detector frame of JWFPSFRD"),
                    "JWFPSFRD": (ref.detector, "detector whose frame the slices are in"),
                    "JWFPSFPA": (ref.pa_y_deg, "[deg E of N] sky PA of the slices' +y axis")}
        mos_meta = {**common,
                    "JWFPSFOV": ("none", "on the mosaic's grid"),
                    "JWFPSFNP": (m, "spatial size [pix]"),
                    "JWFPSFPS": (mosaic_scale, "[arcsec/pix] the mosaic's pixel"),
                    "JWFPSFFR": ("mosaic", "slices on the mosaic's grid and axes"),
                    "JWFPSFPA": (mosaic_pa, "[deg E of N] sky PA of the mosaic's +y"),
                    "JWFPSFRS": (pixel_response, "pixel response included"),
                    "JWFPSFPF": (pixfrac, "drizzle PIXFRAC of the mosaic")}

        lib_path = ctx.derived_path(i2d, PSFCUBE_SUFFIX)
        PsfCubeProduct(library, waves, fine_scale, meta=lib_meta).write(lib_path, like=i2d)
        _complete(lib_path, thr, weights, exposures)
        mos_path = ctx.derived_path(i2d, PSFI2D_SUFFIX)
        PsfCubeProduct(on_mosaic, waves, mosaic_scale, meta=mos_meta).write(mos_path, like=i2d)
        _complete(mos_path, thr, weights, exposures, band_frame=band_frame, mosaic_scale=mosaic_scale)
        ctx.log.info("%s -> %s (%d px of %.4f\"), %s (%d px of %.4f\", BAND in-field energy %.3f); OPD %s",
                     i2d.name, lib_path.name, npix, fine_scale, mos_path.name, m, mosaic_scale,
                     float(band_frame.sum()), eng.opd_file)
        return [lib_path, mos_path]


def _complete(path: Path, throughput: np.ndarray, weights: np.ndarray, exposures: list[Exposure], *,
              band_frame: np.ndarray | None = None, mosaic_scale: float | None = None) -> None:
    """Add what the psfcube writer does not know: the band columns of WAVETAB, BAND, EXPOSURES."""
    from astropy.io import fits
    from astropy.table import Table

    with fits.open(path, mode="update") as hdul:
        table = Table(hdul["WAVETAB"].data)
        table["throughput"] = np.asarray(throughput, dtype=float)
        table["weight"] = np.asarray(weights, dtype=float)
        table["wavelength"].unit, table["fwhm_arcsec"].unit = "um", "arcsec"
        hdul[hdul.index_of("WAVETAB")] = fits.BinTableHDU(table, name="WAVETAB")
        if band_frame is not None:
            hdu = fits.ImageHDU(np.asarray(band_frame, dtype="f4"), name="BAND")
            n = band_frame.shape[0]
            for axis in (1, 2):
                hdu.header[f"CTYPE{axis}"] = "OFFSET"
                hdu.header[f"CUNIT{axis}"] = "arcsec"
                hdu.header[f"CRPIX{axis}"] = (n + 1) / 2.0
                hdu.header[f"CRVAL{axis}"] = 0.0
                hdu.header[f"CDELT{axis}"] = mosaic_scale
            hdu.header["PIXELSCL"] = (mosaic_scale, "[arcsec/pix] PSF sampling")
            hdu.header["COMMENT"] = "band-integrated PSF: WAVETAB weights x PSF slices"
            hdul.append(hdu)
        rows = Table({"filename": [e.name for e in exposures], "detector": [e.detector for e in exposures],
                      "x": [e.x for e in exposures], "y": [e.y for e in exposures],
                      "pa_y_deg": [e.pa_y_deg for e in exposures], "weight": [e.weight for e in exposures],
                      "date_beg": [e.date or "" for e in exposures]})
        hdul.append(fits.BinTableHDU(rows, name="EXPOSURES"))
        hdul.flush()
