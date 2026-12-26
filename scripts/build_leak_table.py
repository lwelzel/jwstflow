"""Rebuild the table of the MIRI MRS 12.2 um spectral leak from a CRDS ``mrsptcorr`` reference file.

Run it from the repository root::

    python scripts/build_leak_table.py /path/to/jwst_miri_mrsptcorr_0002.fits            # report only
    python scripts/build_leak_table.py /path/to/jwst_miri_mrsptcorr_0002.fits --write    # update the ECSV

The reference's ``LEAKCOR`` table (WAVELENGTH, FRAC_LEAK) is copied as it is: the share of the flux
of band 1B (1-medium) at half the wavelength that appears in band 3A (3-short). CRDS selects one file
for every MRS observation (``USEAFTER`` 2000-01-01), so one table serves every epoch;
``jwstflow.spectra.leak`` reads it, or any newer reference file by path.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

TABLE = Path(__file__).resolve().parents[1] / "src" / "jwstflow" / "refdata" / "miri_mrs" / "spectral_leak.ecsv"


def main() -> None:
    from astropy.io import fits
    from astropy.table import Table

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("reference", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with fits.open(args.reference) as hdul:
        head, data = hdul[0].header, hdul["LEAKCOR"].data
        table = Table({"wavelength_um": np.round(np.asarray(data["WAVELENGTH"], float), 6),
                       "leak_fraction": np.asarray(data["FRAC_LEAK"], float)})
        table["leak_fraction"].info.format = ".6e"
        table.meta.update({
            "description": "MIRI MRS spectral leak: flux in band 3A (3-short) per flux of band 1B (1-medium) at half "
                           "the wavelength (second-order light)",
            "source": args.reference.name, "origin": "STScI CRDS, reference type mrsptcorr, extension LEAKCOR",
            "author": str(head.get("AUTHOR", "")), "pedigree": str(head.get("PEDIGREE", "")),
            "created": str(head.get("DATE", "")), "built_by": "scripts/build_leak_table.py"})
    peak = int(np.argmax(table["leak_fraction"]))
    print(f"{args.reference.name}: {len(table)} rows, {table['wavelength_um'][0]:.4f}-{table['wavelength_um'][-1]:.4f} um, "
          f"peak {table['leak_fraction'][peak]:.4f} at {table['wavelength_um'][peak]:.4f} um")
    if args.write:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        table.write(TABLE, format="ascii.ecsv", overwrite=True)
        print(f"wrote {TABLE}")


if __name__ == "__main__":
    main()
