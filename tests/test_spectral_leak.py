"""The 12.2 um spectral leak of the MIRI MRS (jwstflow.spectra.leak) and its default in the stitcher."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from jwstflow.spectra import leak
from jwstflow.spectra.stitching import StitchSegments
from jwstflow.testing import run_step, synthetic_x1d

W1B = np.arange(5.66, 6.63, 0.0008)
W3A = np.arange(11.551, 13.47, 0.0025)
W2C = np.arange(10.02, 11.70, 0.0013)


def flux_1b(w: np.ndarray) -> np.ndarray:
    """A continuum with H2 0-0 S(6), as bright as in ESO-Ha 569 (seven times the continuum)."""
    return 0.5 + 0.1 * (w - 6.1) + 3.0 * np.exp(-0.5 * ((w - 6.1088) / 0.0009) ** 2)


def true_3a(w: np.ndarray) -> np.ndarray:
    return 0.9 + 0.05 * (w - 12.2)


def bands(tmp_path: Path, *, with_1b: bool = True, **keys_3a) -> list[Path]:
    """1-medium, 2-long and a 3-short that carries the leak of 1-medium."""
    f3 = true_3a(W3A) + leak.leaked_flux(W3A, W1B, flux_1b(W1B))
    out = [synthetic_x1d(tmp_path / "jw001_miri_ch2-long_s1d.fits", wave=W2C, flux=np.full(len(W2C), 0.8),
                         CHANNEL="2", BAND="LONG"),
           synthetic_x1d(tmp_path / "jw001_miri_ch3-short_s1d.fits", wave=W3A, flux=f3,
                         CHANNEL="3", BAND="SHORT", **keys_3a)]
    if with_1b:
        out.append(synthetic_x1d(tmp_path / "jw001_miri_ch1-medium_s1d.fits", wave=W1B, flux=flux_1b(W1B),
                                 CHANNEL="1", BAND="MEDIUM"))
    return out


def stitched(paths: list[Path], out: Path, **params) -> Table:
    out.mkdir(exist_ok=True)
    return Table.read(run_step(StitchSegments, paths, out, params=params)[0])


def part_3a(tab: Table) -> tuple[np.ndarray, np.ndarray, Table]:
    sel = tab[np.asarray(tab["SEGMENT"]) == "3-short"]
    return np.asarray(sel["WAVELENGTH"], float), np.asarray(sel["FLUX"], float), sel


def test_the_bundled_leak_fraction():
    wave, fraction, name = leak.leak_fraction()
    assert name == "jwst_miri_mrsptcorr_0002.fits"
    assert fraction.max() == pytest.approx(0.0281, abs=1e-4) and wave[fraction.argmax()] == pytest.approx(leak.LEAK_PEAK_UM, abs=0.003)
    half = wave[fraction > fraction.max() / 2]
    assert (half[0], half[-1]) == (pytest.approx(leak.LEAK_WINDOW_UM[0], abs=0.003), pytest.approx(leak.LEAK_WINDOW_UM[1], abs=0.003))
    assert leak.leaked_flux(np.array([10.0, 14.0]), W1B, flux_1b(W1B)).tolist() == [0.0, 0.0]     # nothing outside 3A


def test_the_formula_is_the_jwst_pipelines(tmp_path: Path):
    datamodels = pytest.importorskip("stdatamodels.jwst.datamodels")
    do_correction = pytest.importorskip("jwst.spectral_leak.spectral_leak").do_correction
    from astropy.io import fits

    wave, fraction, _ = leak.leak_fraction()
    reference = tmp_path / "mrsptcorr.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.BinTableHDU.from_columns(
        [fits.Column("WAVELENGTH", "E", array=wave), fits.Column("FRAC_LEAK", "E", array=fraction),
         fits.Column("ERR_LEAK", "E", array=np.zeros(len(wave)))], name="LEAKCOR")]).writeto(reference)
    one_b, three_a = (next(p for p in bands(tmp_path) if b in p.name) for b in ("1-medium", "3-short"))
    with datamodels.open(one_b) as b, datamodels.open(three_a) as a:
        official, _ = do_correction(str(reference), b, a)
    f3 = true_3a(W3A) + leak.leaked_flux(W3A, W1B, flux_1b(W1B))
    ours = f3 - leak.leaked_flux(W3A, W1B, flux_1b(W1B), reference)      # a reference file given by path
    assert np.allclose(official, ours, rtol=1e-6)


def test_a_stitch_subtracts_the_leak_by_default(tmp_path: Path):
    tab = stitched(bands(tmp_path), tmp_path / "out")
    w, f, sel = part_3a(tab)
    assert np.allclose(f, true_3a(w), rtol=1e-9)                              # continuum bump and S(6) ghost gone
    rec = tab.meta["spectral_leak"]
    assert rec["applied"] and (rec["segment"], rec["from"]) == ("3-short", "1-medium")
    assert rec["peak_um"] == pytest.approx(12.2176, abs=0.003) and rec["peak_share_of_flux"] > 0.05   # the ghost
    assert 0.01 < rec["share_of_flux"] < 0.02                                                         # the continuum
    removed = leak.leaked_flux(w, W1B, flux_1b(W1B))
    assert np.allclose(sel["FLUX_SYS"], leak.LEAK_RELATIVE_ERROR * removed, rtol=1e-6)
    assert np.allclose(sel["FLUX_ERROR"], 0.01, rtol=1e-3)                    # the 6 um noise adds nothing visible
    others = tab[np.asarray(tab["SEGMENT"]) != "3-short"]
    assert np.all(others["FLUX_SYS"] == 0)
    one_b = others[np.asarray(others["SEGMENT"]) == "1-medium"]
    assert np.allclose(one_b["FLUX"], flux_1b(np.asarray(one_b["WAVELENGTH"])), rtol=1e-9)            # 1-medium untouched


def test_the_leak_stays_in_when_switched_off(tmp_path: Path, caplog):
    off = stitched(bands(tmp_path), tmp_path / "off", spectral_leak=False)
    w, f, sel = part_3a(off)
    assert np.allclose(f - true_3a(w), leak.leaked_flux(w, W1B, flux_1b(W1B))) and np.all(sel["FLUX_SYS"] == 0)
    assert off.meta["spectral_leak"] == {"applied": False, "segment": "3-short", "reason": "switched off (spectral_leak: false)"}
    louder = stitched(bands(tmp_path), tmp_path / "err", spectral_leak_error=1.0)
    w, _, sel = part_3a(louder)
    assert np.allclose(sel["FLUX_SYS"], leak.leaked_flux(w, W1B, flux_1b(W1B)), rtol=1e-6)


def test_the_leak_is_taken_before_rescaling_and_wavelength_limits(tmp_path: Path):
    # 3-short scaled onto 2-long: what is subtracted is the leak of the light as detected, then scaled ...
    tab = stitched(bands(tmp_path), tmp_path / "scaled", rescale=True, reference="2-long")
    w, f, _ = part_3a(tab)
    scale = tab.meta["scales_applied"][tab.meta["segments"].index("3-short")]
    assert scale != 1.0 and np.allclose(f, scale * true_3a(w), rtol=1e-9)
    # ... and a limit that cuts 6.1 um out of the product does not cut it out of the correction
    cut = stitched(bands(tmp_path), tmp_path / "cut", min_wavelength=6.3)
    w, f, _ = part_3a(cut)
    assert np.asarray(cut["WAVELENGTH"]).min() >= 6.3 and np.allclose(f, true_3a(w), rtol=1e-9)


def test_flagged_1_medium_samples_leak_nothing(tmp_path: Path):
    # a spike clean_spectrum flagged in 1-medium must not print a ghost of its own into 3-short
    from jwstflow.spectra import Spectrum1D, read_x1d, write_x1d

    paths = bands(tmp_path)
    one_b = next(p for p in paths if "1-medium" in p.name)
    spec = read_x1d(one_b)
    k = int(np.argmin(np.abs(spec.wavelength - 6.15)))
    spec.flux[k], spec.dq[k] = 50.0, 1
    write_x1d(one_b, Spectrum1D(spec.wavelength, spec.flux, spec.error, spec.dq), like=one_b,
              header={"INSTRUME": "MIRI", "CHANNEL": "1", "BAND": "MEDIUM"})
    w, f, _ = part_3a(stitched(paths, tmp_path / "out"))
    assert np.allclose(f, true_3a(w), rtol=1e-5)


def test_a_corrected_file_is_not_corrected_again(tmp_path: Path):
    tab = stitched(bands(tmp_path, S_SPLEAK="COMPLETE"), tmp_path / "out")
    w, f, sel = part_3a(tab)
    assert np.allclose(f, true_3a(w) + leak.leaked_flux(w, W1B, flux_1b(W1B))) and np.all(sel["FLUX_SYS"] == 0)
    assert not tab.meta["spectral_leak"]["applied"] and "S_SPLEAK" in tab.meta["spectral_leak"]["reason"]


def test_without_1_medium_the_leak_is_reported(tmp_path: Path, caplog):
    with caplog.at_level("WARNING"):
        tab = stitched(bands(tmp_path, with_1b=False), tmp_path / "out")
    assert "cannot be corrected" in caplog.text
    assert tab.meta["spectral_leak"] == {"applied": False, "segment": "3-short",
                                         "reason": "no 1-medium spectrum among the segments"}


def test_a_stitched_input_keeps_its_record_and_an_old_one_is_reported(tmp_path: Path, caplog):
    nir = synthetic_x1d(tmp_path / "jw001_nirspec_g395h-f290lp_s1d.fits", wave=np.linspace(2.9, 5.7, 400),
                        flux=np.full(400, 0.5), instrument="NIRSPEC", GRATING="G395H", FILTER="F290LP")
    (tmp_path / "miri").mkdir()
    miri = run_step(StitchSegments, bands(tmp_path), tmp_path / "miri")[0]
    with caplog.at_level("WARNING"):
        joined = stitched([nir, miri], tmp_path / "join")
    assert "without a record" not in caplog.text
    w, f, _ = part_3a(joined)
    assert np.allclose(f, true_3a(w), rtol=1e-9)                              # once, not twice
    assert joined.meta["spectral_leak"] == Table.read(miri).meta["spectral_leak"]

    old = Table.read(miri)
    del old.meta["spectral_leak"]                                             # as stitched before version 14
    old.write(miri, format="ascii.ecsv", overwrite=True)
    with caplog.at_level("WARNING"):
        again = stitched([nir, miri], tmp_path / "old")
    assert "without a record" in caplog.text and again.meta["spectral_leak"] == {}


def test_other_spectra_are_untouched(tmp_path: Path, caplog):
    # a MIRI LRS spectrum covers 6 and 12 um in one piece: no band 1B, no band 3A, no leak
    lrs = synthetic_x1d(tmp_path / "jw001_miri_p750l_x1d.fits", wave=np.linspace(5, 13.4, 400), flux=np.full(400, 1.0),
                        CHANNEL="N/A", BAND="N/A")
    nir = synthetic_x1d(tmp_path / "jw001_nirspec_g395h-f290lp_x1d.fits", wave=np.linspace(2.9, 5.2, 400),
                        flux=np.full(400, 1.0), instrument="NIRSPEC", GRATING="G395H", FILTER="F290LP")
    with caplog.at_level("WARNING"):
        tab = stitched([lrs, nir], tmp_path / "out")
    assert tab.meta["spectral_leak"] == {} and np.all(tab["FLUX"] == 1.0) and "leak" not in caplog.text


def test_plot_stitch_says_so(tmp_path: Path):
    from jwstflow.qa.steps.stitch import _leak_note

    note, = _leak_note(stitched(bands(tmp_path), tmp_path / "out").meta["spectral_leak"])
    assert note.startswith("stitched: 12.2 um leak of 1-medium subtracted from 3-short (1.")
    assert _leak_note({}) == [] and _leak_note({"applied": False, "reason": "x"}) == []


def test_a_wrong_reference_file_is_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="LEAKCOR"):
        leak.leak_fraction(synthetic_x1d(tmp_path / "x_x1d.fits"))
