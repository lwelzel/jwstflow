---
myst:
  html_meta:
    "description lang=en": "jwstflow runs the official STScI jwst calibration pipeline from one YAML file: data from MAST, CRDS references, associations, parallel execution with checkpoints, provenance and QA figures, for NIRSpec, MIRI and NIRCam."
    "google-site-verification": "lklXSdUeEHJJEZquZBp4UdT8P4FmIrgZHR8OZInD5Gs"
---

# jwstflow

**Reproducible JWST reductions from one YAML file and one command.**

jwstflow (pronounced *"justflow"*) orchestrates the official STScI
[`jwst`](https://github.com/spacetelescope/jwst) calibration pipeline and automates
everything around it. You describe a reduction in one YAML file: the target, where its
data come from, and the pipeline stages with their parameters. jwstflow downloads and
verifies the data from MAST, pins and prefetches the CRDS references, builds the
associations, and runs the stages in parallel with checkpoints, so you can interrupt and
resume at any time. Products get DMS names in a clean per-target, per-run tree, next to
QA figures. Your own science steps plug in through a small, validated contract.

```{image} overview_dag.png
:alt: A simplified jwstflow workflow, with what jwstflow does at each step annotated
```

## Install

```bash
uv add jwstflow        # in a uv project
pip install jwstflow   # or with pip
```

## A reduction

Start from a preset and name the data:

```yaml
target: ESO-Ha 569
run: nirspec_ifu
extends: preset:nirspec_ifu
download: {program: 1751, observations: [6]}
```

```bash
jwstflow run nirspec_ifu.yaml
```

## Read on

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} Getting started
:link: getting_started
:link-type: doc

Installation, the workflow YAML, every command, and what is covered.
:::

:::{grid-item-card} Guide
:link: guide
:link-type: doc

The run model, naming, data products, scheduling and the full YAML reference.
:::

:::{grid-item-card} Custom steps
:link: custom_steps
:link-type: doc

Write your own steps, and package them for others.
:::

:::{grid-item-card} API reference
:link: api/jwstflow/index
:link-type: doc

Every module, class and function, generated from the source.
:::
::::

## Citing

```{include} ../README.md
:start-after: "## Citing"
:end-before: "## Author & license"
```

[GitHub](https://github.com/lwelzel/jwstflow) ·
[PyPI](https://pypi.org/project/jwstflow/) ·
BSD 3-Clause license · Lukas Welzel, Leiden Observatory

```{toctree}
:hidden:
:caption: User guide

getting_started
guide
custom_steps
archival_data
psf_cubes
```

```{toctree}
:hidden:
:caption: Reference

API reference <api/jwstflow/index>
qa_figures
testing
changelog
```
