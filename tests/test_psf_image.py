"""The psf_image step: model PSFs of imaging mosaics (jwstflow.images.psf).

Offline: the Gaussian engine (and an elongated stand-in for orientation) on a
synthetic mosaic whose HDRTAB lists exposures on two detectors.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jwstflow.cubes.psf import PsfCubeProduct, measure_fwhm_arcsec
from jwstflow.images import band_of
from jwstflow.images import psf as ipsf
from jwstflow.testing import run_step, synthetic_i2d

RA, DEC = 10.0, -20.0


def _hdrtab(rows: list[dict]) -> object:
    from astropy.io import fits
    from astropy.table import Table

    return fits.BinTableHDU(Table(rows=rows, names=list(rows[0])), name="HDRTAB")


def _exposure(name: str, detector: str, pa_deg: float, *, crpix=(1024.5, 1024.5), crval=(RA, DEC),
              pix=0.031, xposure=500.0) -> dict:
    """A detector whose +y points to sky PA ``pa_deg`` (standard handedness)."""
    t = np.deg2rad(pa_deg)
    s = pix / 3600.0
    # +y points to PA pa: (east, north) = (sin, cos); +x to PA pa - 90: (-cos, sin). Rows: east (RA), north (Dec)
    cd = np.array([[-s * np.cos(t), s * np.sin(t)], [s * np.sin(t), s * np.cos(t)]])
    return {"FILENAME": name, "DETECTOR": detector, "CTYPE1": "RA---TAN", "CTYPE2": "DEC--TAN",
            "CRPIX1": crpix[0], "CRPIX2": crpix[1], "CRVAL1": crval[0], "CRVAL2": crval[1],
            "CD1_1": cd[0, 0], "CD1_2": cd[0, 1], "CD2_1": cd[1, 0], "CD2_2": cd[1, 1],
            "SUBSTRT1": 1, "SUBSTRT2": 1, "SUBSIZE1": 2048, "SUBSIZE2": 2048, "XPOSURE": xposure,
            "DATE-BEG": "2024-05-07T11:39:33.870"}


def _mosaic(tmp_path: Path, rows: list[dict]) -> Path:
    from astropy.io import fits

    path = synthetic_i2d(tmp_path / "jw01234-o001_t001_nircam_clear-f200w_i2d.fits", shape=(200, 200),
                         pix_arcsec=0.031, ra=RA, dec=DEC, PIXFRAC=1.0)
    with fits.open(path, mode="update") as hdul:
        hdul.append(_hdrtab(rows))
    return path


def test_box_kernel_is_centred_with_unit_sum():
    assert np.allclose(ipsf.box_kernel(4.0), np.array([0.5, 1, 1, 1, 0.5]) / 4)
    assert np.allclose(ipsf.box_kernel(0.5), [1.0])
    k = ipsf.box_kernel(2.6)
    assert len(k) % 2 == 1 and k.sum() == pytest.approx(1.0) and np.allclose(k, k[::-1])


def test_band_sampling_spans_the_band_with_unit_weights():
    band = band_of("NIRCAM", "F200W", "CLEAR")
    waves, thr, w = ipsf.band_sampling(band)
    assert band.wave_min_um > waves[0] and band.wave_max_um < waves[-1]   # beyond the half-maximum edges
    assert np.all(waves[1:] / waves[:-1] <= 1.02 + 1e-9)
    assert w.sum() == pytest.approx(1.0) and np.all(w >= 0) and np.all(thr > 0)
    red = ipsf.band_sampling(band, spectral_index=2.0)[2]   # a red source weighs the long end more
    assert np.average(waves, weights=red) > np.average(waves, weights=w)


def test_exposures_from_hdrtab(tmp_path):
    rows = [_exposure("a_cal.fits", "NRCB1", 30.0), _exposure("b_cal.fits", "NRCB2", 31.0, xposure=250.0),
            _exposure("c_cal.fits", "NRCB3", 30.0, crval=(RA, DEC + 0.2))]          # 12' away: not on it
    found = ipsf.mosaic_exposures(_mosaic(tmp_path, rows), RA, DEC)
    assert [e.detector for e in found] == ["NRCB1", "NRCB2"]
    assert found[0].x == pytest.approx(1023.5, abs=1e-3) and found[0].pa_y_deg == pytest.approx(30.0, abs=1e-3)
    groups = ipsf.group_by_detector(found)
    assert [g.weight for g in groups] == [500.0, 250.0]


def test_psf_image_products(tmp_path):
    rows = [_exposure("a_cal.fits", "NRCB1", 30.0), _exposure("b_cal.fits", "NRCB2", 31.0, xposure=250.0)]
    out = run_step("psf_image", _mosaic(tmp_path, rows), tmp_path,
                   params={"engine": "gaussian", "ra": RA, "dec": DEC, "fov_arcsec": 3.0})
    lib_path, mos_path = sorted(out, key=lambda p: p.name)   # *_psfcube, *_psfi2d
    lib, mos = PsfCubeProduct.read(lib_path), PsfCubeProduct.read(mos_path)
    assert lib.frame == "ideal" and lib.position_angle_deg == pytest.approx(30.0, abs=1e-3)   # NRCB1 has more time
    assert mos.frame == "mosaic" and mos.position_angle_deg == pytest.approx(0.0, abs=1e-3)   # north-up mosaic
    assert lib.pixelscale_arcsec == pytest.approx(0.031 / 4)
    assert np.allclose(lib.sums(), 1.0, atol=1e-3) and np.allclose(mos.sums(), 1.0, atol=1e-2)
    # detector pixel + drop + output pixel widen the PSF beyond the optics
    assert np.all(mos.fwhm_arcsec() > lib.fwhm_arcsec() * 1.05)
    from astropy.io import fits

    with fits.open(mos_path) as hdul:
        band = hdul["BAND"].data
        tab = hdul["WAVETAB"].data
        assert len(hdul["EXPOSURES"].data) == 2
    assert tab["weight"].sum() == pytest.approx(1.0)
    n = band.shape[0]
    yy, xx = np.indices(band.shape)
    assert (band * xx).sum() / band.sum() == pytest.approx((n - 1) / 2, abs=0.02)
    assert (band * yy).sum() / band.sum() == pytest.approx((n - 1) / 2, abs=0.02)
    assert measure_fwhm_arcsec(band, mos.pixelscale_arcsec) > 0


def test_detector_frame_turns_onto_the_mosaic(tmp_path, monkeypatch):
    """A PSF long along its detector's +y lands along PA 60 deg on a north-up mosaic."""

    def elongated(self, instrument, filter_name, group, waves, *, fov_pixels, oversample):
        scale = self.pixelscale_arcsec / oversample
        n = fov_pixels * oversample
        c = (n - 1) / 2
        yy, xx = np.indices((n, n), dtype=float)
        sx, sy = 0.04 / scale, 0.2 / scale
        plane = np.exp(-((xx - c) ** 2 / (2 * sx**2) + (yy - c) ** 2 / (2 * sy**2)))
        return np.stack([plane / plane.sum()] * len(waves)), scale

    monkeypatch.setattr(ipsf.GaussianImagingEngine, "compute", elongated)
    out = run_step("psf_image", _mosaic(tmp_path, [_exposure("a_cal.fits", "NRCB1", 60.0)]), tmp_path,
                   params={"engine": "gaussian", "ra": RA, "dec": DEC, "fov_arcsec": 2.0,
                           "pixel_response": "none"})
    mos = PsfCubeProduct.read(next(p for p in out if "psfi2d" in p.name))
    img = mos.data[0]
    yy, xx = np.indices(img.shape, dtype=float)
    c = (img.shape[0] - 1) / 2
    dx, dy = xx - c, yy - c
    mxx, myy, mxy = ((img * a * b).sum() / img.sum() for a, b in ((dx, dx), (dy, dy), (dx, dy)))
    major = 0.5 * np.degrees(np.arctan2(2 * mxy, mxx - myy))        # angle of the major axis from +x
    # north up, east left: PA 60 lies 60 deg from +y towards -x, i.e. at 150 deg from +x
    assert (major - 150.0 + 90.0) % 180.0 - 90.0 == pytest.approx(0.0, abs=1.0)


def test_qa_psf_image_figure(tmp_path):
    rows = [_exposure("a_cal.fits", "NRCB1", 30.0)]
    out = run_step("psf_image", _mosaic(tmp_path, rows), tmp_path / "psf",
                   params={"engine": "gaussian", "ra": RA, "dec": DEC, "fov_arcsec": 2.0})
    mos = next(p for p in out if "psfi2d" in p.name)
    (png,) = run_step("qa_psf_image", mos, tmp_path / "qa")
    assert png.suffix == ".png" and png.stat().st_size > 0


def test_detectors_with_their_own_pixel_scale(tmp_path, monkeypatch):
    """Each detector's slices keep their own scale: a 2 % larger pixel on NRCB2 changes no width on the sky."""
    original = ipsf.GaussianImagingEngine.compute

    def per_detector(self, instrument, filter_name, group, waves, *, fov_pixels, oversample):
        stack, scale = original(self, instrument, filter_name, group, waves, fov_pixels=fov_pixels,
                                oversample=oversample)
        if group.detector != "NRCB2":
            return stack, scale
        from scipy.ndimage import zoom

        n = stack.shape[-1]
        squeezed = np.stack([zoom(p, 1 / 1.02, order=3) for p in stack])   # same sky PSF on 2 % larger pixels
        pad = (n - squeezed.shape[-1]) // 2
        out = np.zeros_like(stack)
        out[:, pad:pad + squeezed.shape[-1], pad:pad + squeezed.shape[-1]] = squeezed
        return out / out.sum(axis=(1, 2), keepdims=True), scale * 1.02

    rows = [_exposure("a_cal.fits", "NRCB1", 30.0), _exposure("b_cal.fits", "NRCB2", 30.0, xposure=500.0)]
    params = {"engine": "gaussian", "ra": RA, "dec": DEC, "fov_arcsec": 3.0}
    products = {}
    for case in ("one scale", "own scales"):
        if case == "own scales":
            monkeypatch.setattr(ipsf.GaussianImagingEngine, "compute", per_detector)
        where = tmp_path / case.replace(" ", "_")
        where.mkdir()
        out = run_step("psf_image", _mosaic(where, rows), where, params=params)
        products[case] = [PsfCubeProduct.read(next(p for p in out if s in p.name)) for s in ("psfcube", "psfi2d")]
    for one, own in zip(products["one scale"], products["own scales"]):
        # read at NRCB1's scale, NRCB2's slices would be 2 % too narrow: half the weight, ~1 % on the mean
        assert np.allclose(own.fwhm_arcsec(), one.fwhm_arcsec(), rtol=0.003)
        assert np.allclose(own.sums(), one.sums(), atol=5e-3)
