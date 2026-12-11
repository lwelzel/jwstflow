# PSF cubes

`psf_cube` generates, per observed IFU cube, a **distance-independent library
of the instrument PSF** your models of the target are convolved with before
they can be compared to that cube: one `*_psfcube.fits` per `*_s3d.fits`,
spectrally sub-sampled, on a fixed fine angular grid, in the instrument's own
frame. `qa_psf_cube` plots every product. Supported today: **NIRSpec IFU**
and **MIRI MRS**; the PSFs of imaging mosaics come from `psf_image`
([below](#imaging-mosaics-psf_image)).

```yaml
  - step: psf_cube                       # -> stage4/psf_cube; the defaults just work
    inputs: [{stage: calwebb_spec3, pattern: "*_s3d.fits"}]

  - step: qa_psf_cube                    # -> qa/qa_psf_cube
    inputs: [{stage: psf_cube, pattern: "*_psfcube.fits"}]
    tags: [qa]
```

Downstream, in your modeling code -- the library is generated once, and each
model (at each trial distance) resamples it onto its own grid in one step:

```python
from jwstflow.cubes.psf import PsfCubeProduct, model_pixel_scale

library = PsfCubeProduct.read("jw01751-o010_t005_miri_ch1-short_psfcube.fits")
for d in trial_distances_pc:                        # e.g. your 256 px / +-300 AU rendering
    psf = library.resampled(model_pixel_scale(d), 256, to_sky=True)
    convolved = psf.convolve(model_cube_at(d), model_wavelengths_um)
```

`resampled()` performs the scale change and the rotation to the sky frame in
a *single* interpolation; `convolve()` then matches kernels to your model
wavelengths. `at()` gives one interpolated slice when that is all you need.

## Why a library, not a per-model product

The observation fixes the PSF (instrument configuration, wavelengths,
wavefront, orientation); the model fixes the grid (its distance and pixel
convention). Baking a model's distance into the PSF product would conflate
the two -- every trial distance would need its own generation run. So the
step knows nothing about your models: it emits the instrument PSF at a fixed
fine angular sampling, and distance scaling lives in the one resampling the
consumer does anyway. `model_pixel_scale(d)` (the `(600 AU / 256 px) / d`
arcsec convention of this ecosystem) stays available as a modeling-side
convenience for picking the target grid.

## Why it lives where it lives

The generation engine is [stpsf](https://stpsf.readthedocs.io) (formerly
WebbPSF) -- a heavy optional dependency with its own reference-data download.
That argues for a contributed package; but a PSF product is only useful if
*everything* agrees on its layout: the generating step, the QA step, and the
modeling code of every program (MIDAS and JOYS+ both consume cubes of disks).
Shared product layouts are exactly what `jwstflow` core fixes for the
ecosystem (the mask contract in `jwstflow.cubes.masks`, stitching in
`jwstflow.spectra.stitching`, `jwstflow.cubes.apcorr` -- see "Shared step contracts" in the
guide). So the split follows the graduation ladder:

* **the contract and every consumer** (`jwstflow.cubes.psf`: product I/O,
  resampling, wavelength interpolation, convolution, the offline Gaussian
  engine, and `qa_psf_cube`) ship with the core and add **no dependencies**
  -- the base install is unchanged;
* **the stpsf engine** hides behind the `psf` extra and a lazy import:

  ```bash
  uv pip install "jwstflow[psf]"       # adds stpsf
  ```

  plus the stpsf reference files: set `STPSF_PATH` (an `.env` line in your
  project root works) or let stpsf download them on first use. Without the
  extra, `psf_cube` fails with exactly this instruction, and
  `engine: gaussian` still works.

If the engine ever warrants its own release cadence, it can graduate into a
`jwstflow-psf` contributed package without breaking anything: the YAML name,
the product contract and the consumers all stay in place.

## The product

```
<cube base>_psfcube.fits
  PRIMARY               copied from the source cube (instrument keys travel along)
                        + JWFPSF* provenance: engine, stpsf version, method, OPD,
                        broadening, sampling (oversample / native spaxel scale /
                        pixel scale / field), frame, recorded PA
  PSF   f4 (nw, ny, nx) PSF slices; each centred on the geometric array centre
                        ((n-1)/2 -- an integer pixel: the grid is rounded up to
                        odd, matching stpsf/poppy centring)
  WAVETAB               wavelength_um, psf_sum (in-field energy fraction),
                        fwhm_arcsec (measured) per slice
```

Slices are stored **as computed** (stpsf `normalize='first'`: unit flux enters
the telescope, so a slice sum is the fraction landing inside the field --
QA-relevant, and the wing loss an extended-source aperture correction cares
about). `PsfCubeProduct.at()/.convolve()` renormalize each slice to unit sum
by default, so convolution conserves surface brightness; pass
`normalized=False` to keep the absolute normalization. `convolve()` shifts
the kernel centre to the origin analytically (Fourier shift theorem), so no
half-pixel displacement ever enters -- pinned by a test. `resampled()`
conserves each slice's total flux (values scaled by the pixel-area ratio;
cubic-spline undershoot clipped to zero).

`find_psf_product` / `psf_from_stage` locate the product matching a cube's
instrument configuration (same `INSTRUMENT_KEYS` matching as the mask
contract), so a consuming step never hardcodes file names.

## Spectral sub-sampling

The PSF core scales as lambda/D, so storing every cube plane (~1000 per
grating) would be ~50x redundant. Slices are computed at **log-spaced
wavelengths** covering the cube exactly, adjacent wavelengths within
`max_fractional_step` (default 2%):

| product | range [um] | slices at 2% |
|---|---|---|
| MRS 1A | 4.90-5.74 | 9 |
| MRS 4C | 24.4-28.6 | 9 |
| NIRSpec G235H/F170LP | 1.66-3.17 | 34 |
| NIRSpec G395H/F290LP | 2.87-5.27 | 32 |

Between stored slices the nearest-slice FWHM error is at most step/2 (1%),
and the **linear interpolation** `at()`/`convolve()` perform cuts the
residual to O(step^2/8) ~ 1e-4 -- far below the fidelity of the PSF model
itself. Endpoints are included, so interpolation never extrapolates.
`n_wavelengths` overrides the count (a PRISM cube at 2% would want
`max_fractional_step: 0.05` or `method: fast`).

## The library grid

The sampling is the cube's own spaxel scale divided by `oversample`
(default 4): 26 mas for NIRSpec, 33/43/61/87 mas for MRS ch1-ch4 -- read
from the s3d WCS, so per-band scales come out right automatically. Is /4
fine enough? The *optical* PSF is band-limited at lambda/2D (15 mas at
NIRSpec's shortest wavelengths), but the stored slices are the *broadened*
cube-frame PSF: NIRSpec's 50 mas-sigma Gaussian leaves ~1e-8 of the power at
the 26 mas Nyquist frequency, and every MRS scale sits below even the
optical lambda/2D of its band. Interpolating this library onto a much finer
model grid (12 mas at 190 pc for the 256 px / +-300 AU convention) is
therefore lossless in practice, while the library stays small and cheap.

The angular field is `fov_arcsec` (default 6", generous for the PSF wings
that matter in convolution); the pixel count follows, rounded up to odd so
the kernel centre is an integer pixel. An explicit `pixelscale_arcsec`
overrides the oversample rule.

## What the slices contain, and orientation

stpsf's IFU mode is used with its **as-built broadening** left on: for MIRI
MRS the empirical model tuned to commissioning cubes (Argyriou et al. 2023;
Law et al. 2023: FWHM = 0.033 lambda + 0.106") -- a Gaussian along the
along-slice axis plus a **slice-width boxcar across slices**, so the kernel
is anisotropic -- and for NIRSpec a 0.05"-sigma Gaussian. The slices
therefore approximate the PSF **as realised in reconstructed s3d cubes**;
the bare optical PSF is available with `broadening: none`.

stpsf computes (and its docs recommend comparing) in the instrument-aligned
frame, and the default `frame: ideal` keeps exactly that (for NIRSpec,
stpsf's extra 90-degree IFU-align display rotation is disabled so the two
instruments share one convention), and *nothing is ever interpolated at
generation*. That frame's +y lies at stpsf's `_rotation` from V3
(`JWFPSFV3`): the SIAF V3IdlYAngle of `NRS_FULL_IFU`, and for an MRS band
the angle of its along-slice axis, 7.5-8.4 deg. Its sky position angle --
the PA of V3 at the aperture (`PA_APER` minus the aperture's V3IdlYAngle)
plus that angle, overridable via `position_angle_deg` -- is recorded in
`JWFPSFPA`. For NIRSpec that is `PA_APER` itself; for MRS it is `PA_APER`
+ 7.5-8.4 deg, because the SIAF gives the MRS channel apertures no
V3IdlYAngle, so an MRS cube's `PA_APER` is the PA of V3. (Until psf_cube
v3 `PA_APER` was recorded for both: fitted to HH 48 SW in all four MRS
channels, the library is best within 2 deg of the new angle, and 1.5-2.8x
worse in chi2 at `PA_APER`.) `resampled(to_sky=True)` folds the rotation to the
north-up/east-left frame of `skyalign` cubes into the same interpolation as
the scale change. `frame: sky` instead rotates the slices once at
generation, for direct overlay on skyalign cubes (PSF photometry, quick
looks).

Fidelity notes: the MRS aperture ideal frame is itself an approximation
(stpsf averages the skewed slice geometry), parity of the faint speckle
pattern is not guaranteed, and a NIRSpec `ifualign` *cube* may be rotated by
a further +-90 degrees relative to the library frame (use
`resampled(rotation_deg=...)` if you compare in that frame). Treat
sub-degree PA effects and speckle-level structure as beyond this product's
fidelity. If your model is rendered in a frame other than sky (e.g. disk
major axis along x), compose that angle into `rotation_deg` yourself.

## A bright neighbour: `subtract_psf_neighbour`

When a faint target shares the field with a much brighter point source
(HH 48 NE, 2.3" from HH 48 SW, 10-100x brighter in the mid-infrared), the
neighbour's PSF is fitted to every plane and subtracted, so that the
target's mask and extraction see the target alone:

```yaml
  - step: psf_cube
    inputs: [{stage: calwebb_spec3, pattern: "*_s3d.fits"}]
    parameters: {fov_arcsec: 17}           # the library must reach every spaxel from the neighbour

  - step: subtract_psf_neighbour           # -> stage4/subtract_psf_neighbour: *_s3d.fits + *_nbrfit.fits
    inputs: [{stage: calwebb_spec3, pattern: "*_s3d.fits"}]
    depends_on: [psf_cube]
    parameters: {ra: 166.09405, dec: -77.30231}

  - step: qa_psf_neighbour                 # -> qa/qa_psf_neighbour
    inputs: [{stage: subtract_psf_neighbour, pattern: "*_nbrfit.fits"}]
    tags: [qa]
```

Downstream steps take the cleaned cubes (`stage: subtract_psf_neighbour,
pattern: "*_s3d.fits"`). The library field must be twice the largest
distance from the neighbour to a spaxel; the step logs it (`JWFNBNED`) and
fits only what the library reaches. For HH 48 NE: 12" (MRS ch1-ch2), 14"
(ch3), 17" (ch4), 10" (NIRSpec G395H) -- the 6" default is far too small.

What it does (the step's docstring has the detail): the position is
fitted when the core is in the field; the PSF (+ a constant) is fitted
plane by plane over the field minus a protected region around the target
and minus a control ring, weighted by ERR with a 5 % model error; a radial
wing profile -- what the PSF model lacks at a few FWHM (scattered light, a
broader PSF than stpsf's), measured on block-stacked residuals at all
azimuths but the target's -- is folded into the model; model and wing are
subtracted (the background is not); the core of the neighbour, where no
model is good to the percent, is blanked; `*_nbrfit.fits`
(`jwstflow.cubes.psf.subtraction`) records the fit per plane and the
control ring -- the mean residual at the target's distance from the
neighbour, held out of the fit, which a correct subtraction leaves at zero.

**Line planes.** Gas-line emission spread over the field (HH 48: H2 and
[Fe II] everywhere in the MRS field, +170 MJy/sr at the control ring in the
H2 S(5) plane) is more structured than the background terms, and the fit
over the field takes part of it for the neighbour: SW's line flux came out
1.3-3.2x its own aperture's and the excess was subtracted under NE (up to
15 % of NE's [Fe II] 17.94 um). `line_planes: core` gives the planes within
`line_window` (300 km/s) of the lines of `line_features` (default
`{gas_lines: all}`, lines only) the model of the `line_context` continuum
planes on either side -- every component, the wing, the background --
scaled by the neighbour's brightness in the plane over the continuum's,
both fitted on its core (`line_core` = 1 FWHM, local `line_background`
plane) with one fixed weighting, so that the core's mismatch with the PSF
model cancels. Continuum planes are identical to the default to the bit;
the record gains `LINE`, `LINE_SCALE(_ERR)` and `FLUX_FIELD` (the fit over
the field). Where the core is not in the field the fit over the field
stands (logged). Planes outside the listed lines where the fitted flux
jumps are logged as lines the list may lack.

```yaml
  - step: subtract_psf_neighbour
    parameters: {ra: 166.094061, dec: -77.302306, line_planes: core}
```

## Imaging mosaics: `psf_image`

`psf_image` (`jwstflow.images.psf`) makes the PSF of a NIRCam, MIRI or NIRISS
mosaic (`*_i2d.fits`) at the target, in the same product layout, and
`qa_psf_image` draws it:

```yaml
  - step: psf_image                      # -> stage4/psf_image
    inputs: [{run: nircam_imaging, stage: calwebb_image3, pattern: "*_i2d.fits"}]
    parameters: {opd: by_date}
  - step: qa_psf_image                   # -> qa/qa_psf_image
    inputs: [{stage: psf_image, pattern: "*_psfi2d.fits"}]
```

Two products per mosaic:

* `*_psfcube.fits` -- the **library**: monochromatic stpsf PSFs at log-spaced
  wavelengths across the band (where the throughput is at least
  `throughput_floor` of its peak), detector pixel / `oversample` over
  `fov_arcsec`, in the detector (science) frame with `JWFPSFPA` recorded:
  the consumer path above (`resampled(..., to_sky=True).convolve(...)`)
  applies unchanged.
* `*_psfi2d.fits` -- the **PSF as the mosaic shows it**: the same
  wavelengths on the mosaic's pixel grid and axes (`JWFPSFFR = 'mosaic'`,
  centred on the central pixel), plus `BAND`, the band-integrated PSF for
  F_nu ~ lambda^`spectral_index` (0: flat F_nu).

`WAVETAB` of both adds `throughput` and `weight` (the slice's photon-weighted
share of the band, unit sum: band-integrate a model as sum_i weight_i x
(model at lambda_i convolved with slice i), or reweight with its own SED);
`EXPOSURES` lists the exposures used.

What goes in:

* **Detector positions.** From the mosaic's `HDRTAB` (image3's table of its
  input exposures: detector, linear WCS, subarray origin, exposure time,
  start): the target's pixel on every detector it fell on. One stpsf
  computation per detector at the exposure-time-weighted mean position; the
  detectors weigh by exposure time, as resample does with `RESWHT = exptime`.
  A short-wave mosaic can hold the target on several detectors (one per
  dither).
* **Wavefront.** `opd: by_date` loads the in-flight OPD measured nearest the
  exposures (MAST; cached under `$STPSF_PATH`).
* **Detector effects.** The library is stpsf's `OVERDIST`: distortion, charge
  diffusion, IPC (NIRCam also PPC), MIRI's cruciform -- everything except
  the integration over a pixel.
* **Resampling.** For `*_psfi2d`, each detector's slices are convolved with the
  detector pixel and the drizzle drop (`PIXFRAC` x the input pixel), turned by
  the angle between the detector's +y and the mosaic's +y, and averaged over
  each output pixel (`pixel_response: drizzle`; `detector` or `none` for the
  detector pixel only or the bare optics) -- the PSF of a well-dithered
  drizzled image.

Checked on ESO-Ha 569 (program 4290, 2024-05-07) against the three brightest
isolated, unsaturated point sources of every mosaic, each fitted with the
model at its own position (flux, sky, sub-pixel shift). With the drizzle
response, the ratio of the core FWHM of the data to that of the model is
0.93-1.09 in F115W, 0.99-1.04 in F200W, 1.02-1.12 in F300M, 1.00-1.01 in F460M
and 0.95-0.99 in F770W. The core residual (rms within two diffraction FWHM)
is 0.2-4 % of the peak, against 0.8-10 % with only the detector pixel and
1.8-16 % with the bare optics: the drizzle response fits best for 14 of the 15
stars (one F770W star fits slightly better with the detector pixel alone, 0.8
against 1.3 %). The undersampled F115W core scatters most, since four
dithers sample few sub-pixel phases.

## Engines, methods, OPD

| parameter | choices | notes |
|---|---|---|
| `engine` | `stpsf` (default) / `gaussian` | `gaussian` is an offline analytic stand-in at the empirical FWHM -- no spikes/rings; dry-runs, tests |
| `method` | `exact` (default) / `fast` | `exact` = one full `calc_psf` per wavelength; `fast` = stpsf's `calc_datacube_fast` (one pupil propagation for all wavelengths, ~100x faster) + stpsf's broadening applied per slice; assumes a wavelength-independent exit-pupil wavefront |
| `opd` | `default` / `by_date` / file | `by_date` fetches the measured in-flight wavefront nearest DATE-OBS from MAST (network!); `default` is offline |
| `broadening` | `default` / `gaussian` / `none` | `default` = empirical (MRS) / Gaussian (NIRSpec) |

Generation cost with `exact` is minutes per band product (and band products
run in parallel like any other per-file stage); results are checkpointed
like every jwstflow task, so reruns are free -- and because the library is
distance-independent, model iteration never triggers regeneration.

## Testing

`tests/test_psf.py` runs entirely offline: the Gaussian engine exercises the
full product path (generation -> write -> read -> resample -> interpolate ->
convolve -> QA), the geometry/rotation/centring conventions are pinned
numerically (rotation sign, the (n-1)/2 kernel centre, flux conservation,
zero displacement, resampling that preserves angular FWHM and flux), and a
stub of the verified stpsf 2.x IFU API pins how `StpsfEngine` must drive the
real package -- in particular that the pixel scale is applied *after* band
selection (stpsf resets it on any IFU aperture change) and that the broadened
`DET_DIST` plane is the one stored.
