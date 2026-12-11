"""QA of the PSFs of imaging mosaics: ``qa_psf_image``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ... import qa
from ...cubes.psf import PSFCUBE_SUFFIX, PsfCubeProduct, diffraction_fwhm_arcsec
from ...steps import RunContext, Step


class QaPsfImage(Step):
    """Figure of the PSFs ``psf_image`` made for a mosaic: the library and the PSF on the mosaic's grid.

    One figure per ``*_psfi2d.fits``, read with the ``*_psfcube.fits`` of the
    same mosaic beside it. Top, two frames over the same angular field (log
    stretch, offsets in pixels and arcsec from the PSF's centre): the library
    band-integrated with the band weights of ``WAVETAB`` (detector frame,
    detector pixel / oversample, optics and detector effects only) and
    ``BAND``, the PSF as the mosaic shows it (its grid and axes; detector
    pixel, drizzle drop and output pixel included). Below, the FWHM of every
    slice of both against wavelength, with the diffraction limit 1.025
    lambda/D, and their in-field energy fractions. The notes give the
    exposures the PSF was computed at, the OPD and the pixel response.
    """

    level = "qa"
    inputs = ("*_psfi2d.fits",)
    version = "1"

    def run(self, inputs: list[Path], ctx: RunContext, *, dpi: int = 150, fmt: str = "png",
            **params: Any) -> list[Path]:
        from astropy.io import fits

        out: list[Path] = []
        for inp in inputs:
            mosaic = PsfCubeProduct.read(inp)
            library_path = inp.with_name(inp.name.replace("_psfi2d.fits", f"_{PSFCUBE_SUFFIX}.fits"))
            library = PsfCubeProduct.read(library_path) if library_path.is_file() else None
            with fits.open(inp) as hdul:
                band = np.asarray(hdul["BAND"].data, dtype=float)
                weights = np.asarray(hdul["WAVETAB"].data["weight"], dtype=float)
            fig = qa.figure(figsize=(8.6, 7.4))
            gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])
            frames = [(band, mosaic.pixelscale_arcsec, f"on the mosaic ({mosaic.meta_value('JWFPSFRS')})")]
            if library is not None:
                frames.insert(0, (np.tensordot(weights, library.data, axes=1), library.pixelscale_arcsec,
                                  "library (detector frame)"))
            # surface brightness: the grids differ in pixel area (detector pixel / oversample vs the mosaic's)
            frames = [(img / img.sum() / scale**2, scale, what) for img, scale, what in frames]
            vmax = max(float(np.nanmax(img)) for img, _, _ in frames)
            for col, (img, scale, what) in enumerate(frames):
                last = col == len(frames) - 1
                sky = qa.SkyFrame.from_scale(scale, img.shape, reference="PSF centre")
                frame = qa.Frame(fig.add_subplot(gs[0, col]))
                frame.image(img, sky=sky, stretch="log", vmin=vmax * 1e-5, vmax=vmax, cbar=last,
                            cbar_label=qa.label("PSF (unit sum)", r"arcsec$^{-2}$"),
                            sides="bt" + ("l" if col == 0 else "") + ("r" if last else ""))
                qa.tag(frame.ax, f"{what}, band-integrated")
            ax_fwhm, ax_sum = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
            wave = mosaic.wavelengths
            if library is not None:
                qa.step(ax_fwhm, wave, library.fwhm_arcsec(), color=qa.CONTEXT_COLOR, label="library")
                qa.step(ax_sum, wave, library.sums(), color=qa.CONTEXT_COLOR)
            qa.step(ax_fwhm, wave, mosaic.fwhm_arcsec(), color=qa.MAIN_COLOR, label="on the mosaic")
            qa.step(ax_sum, wave, mosaic.sums(), color=qa.MAIN_COLOR)
            fine = np.geomspace(wave[0], wave[-1], 200)
            ax_fwhm.plot(fine, diffraction_fwhm_arcsec(fine), color=qa.REF_COLOR, lw=qa.LW["reference"], ls="--",
                         label=r"diffraction limit 1.025 $\lambda/D$")
            for ax, ylabel in ((ax_fwhm, qa.label("FWHM", "arcsec")), (ax_sum, "in-field energy fraction")):
                ax.set_xlabel(qa.WAVE_LABEL)
                ax.set_ylabel(ylabel)
            ax_sum.set_ylim(0, 1.05)
            dets = mosaic.meta_value("JWFPSFDT") or "?"
            qa.annotate(fig.axes[0], inp.name,
                        f"{mosaic.meta_value('JWFPSFBD')}: {len(wave)} wavelengths "
                        f"{wave[0]:.3f}-{wave[-1]:.3f} um; exposures per detector {dets}; "
                        f"OPD {mosaic.meta_value('JWFPSFOF') or '?'}",
                        f"mosaic {mosaic.data.shape[-1]} pix of {mosaic.pixelscale_arcsec:.4f} arcsec, +y at PA "
                        f"{mosaic.position_angle_deg:.1f}, PIXFRAC {mosaic.meta_value('JWFPSFPF')}"
                        + (f"; library {library.data.shape[-1]} pix of {library.pixelscale_arcsec:.4f} arcsec, "
                           f"+y at PA {library.position_angle_deg:.1f}" if library is not None else
                           "; no library beside it"),
                        f"engine {mosaic.meta_value('JWFPSFEN') or '?'}, BAND for F_nu ~ lambda^"
                        f"{mosaic.meta_value('JWFPSFSI')}")
            qa.figlegend(fig)
            out.append(qa.save(fig, ctx.output_dir / f"{inp.stem}.{fmt}", dpi=dpi))
        return out
