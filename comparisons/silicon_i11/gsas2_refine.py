"""The xrpd-toolbox silicon refinement (src/xrpd_toolbox/fit_engine/examples.py,
refine_silicon) repeated in GSAS-II, with the same data, range, model and stages.

Run with GSAS-II's Python (GSAS-II is not a dependency of xrpd-toolbox):

    python gsas2_refine.py /path/to/1410696_summed_mythen3.xye

Writes, next to this script:
    si_i11.gpx            the GSAS-II project (open it in the GSAS-II GUI)
    gsas2_results.json    refined values, esds and agreement factors
    gsas2_fit.csv         x, yobs, ycalc, background, weight
which compare.py reads.
"""

import contextlib
import csv
import io
import json
import sys
import time
from pathlib import Path

try:  # GSAS-II >= 5800 (pip/pixi install)
    from GSASII import GSASIIscriptable as G2sc
except ImportError:  # older installs, with GSASII on sys.path
    import GSASIIscriptable as G2sc  # type: ignore[no-redef]

HERE = Path(__file__).resolve().parent
TWO_THETA_MIN, TWO_THETA_MAX = 5.0, 74.82
CHEBYSHEV_TERMS = 13  # xrpd-toolbox: ChebyshevBackground degree 12
# GSAS-II stops after 3 cycles by default; allow it to converge (it stops when
# chi^2 changes by less than "min dM/M", 0.001)
MAX_CYCLES = 100

INSTRUMENT_KEYS = ["Lam", "Zero", "Polariz.", "U", "V", "W", "X", "Y", "SH/L"]


def main(xye: Path) -> None:
    gpx = G2sc.G2Project(newgpx=str(HERE / "si_i11.gpx"))
    hist = gpx.add_powder_histogram(
        str(xye), str(HERE / "si_i11.instprm"), fmthint="xye"
    )
    phase = gpx.add_phase(
        str(HERE / "Si_origin2.cif"), phasename="Si", histograms=[hist], fmthint="CIF"
    )

    # a capillary: displacement as DisplaceX cos(2theta) + DisplaceY sin(2theta)
    hist.data["Sample Parameters"]["Type"] = "Debye-Scherrer"
    hist.set_refinements({"Limits": [TWO_THETA_MIN, TWO_THETA_MAX]})
    # one scale: the histogram's (the phase fraction is fixed)
    phase.set_HAP_refinements({"Scale": False}, histograms=[hist])
    # no sample broadening: xrpd-toolbox's widths are all instrumental. GSAS-II's
    # defaults (1 micron crystallites, 1000 microstrain) add Lorentzian width
    # that X and Y would otherwise go negative to cancel
    hap = phase.data["Histograms"][hist.name]
    hap["Size"][1][:2] = [1e4, 1e4]  # microns
    hap["Mustrain"][1][:2] = [0.0, 0.0]
    gpx.set_Controls("cycles", MAX_CYCLES)

    # the xrpd-toolbox stages. The lattice parameter is fixed (Si is the
    # wavelength standard: the wavelength is refined instead)
    stages = [
        # 1. scale, wavelength, zero and background, peak shape fixed
        {
            "set": {
                "Background": {
                    "type": "chebyschev-1",
                    "no. coeffs": CHEBYSHEV_TERMS,
                    "refine": True,
                },
                "Instrument Parameters": ["Lam", "Zero"],
                "Sample Parameters": ["Scale"],
            }
        },
        # 2. + Gaussian (U, W) and Lorentzian (X, Y) widths
        {"set": {"Instrument Parameters": ["U", "W", "X", "Y"]}},
        # 3. + axial divergence, sample displacement, Si Uiso
        {
            "set": {
                "Instrument Parameters": ["SH/L"],
                "Sample Parameters": ["DisplaceX", "DisplaceY"],
                "Atoms": {"all": "U"},
            }
        },
    ]
    log = io.StringIO()
    start = time.perf_counter()
    with contextlib.redirect_stdout(log):
        gpx.do_refinements(stages)
    seconds = time.perf_counter() - start
    cycles = log.getvalue().count("Cycle ")
    gpx.save()

    write_results(gpx, hist, phase, {"seconds": seconds, "cycles": cycles})


def write_results(gpx, hist, phase, timing: dict) -> None:
    instrument = hist.data["Instrument Parameters"][0]
    sample = hist.data["Sample Parameters"]
    covariance = gpx["Covariance"]["data"]
    esds = dict(zip(covariance["varyList"], covariance["sig"], strict=True))

    results = {
        "program": "GSAS-II",
        "residuals": hist.residuals,  # wR, R, ... (percent)
        "gof": covariance.get("Rvals", {}).get("GOF"),
        "instrument": {key: instrument[key][1] for key in INSTRUMENT_KEYS},
        "scale": sample["Scale"][0],
        "displace_x": sample["DisplaceX"][0],
        "displace_y": sample["DisplaceY"][0],
        "goniometer_radius": sample["Gonio. radius"],
        "uiso": phase.atoms()[0].uiso,
        "esds": esds,
        "timing": timing,  # the three refinement stages, without loading
    }
    (HERE / "gsas2_results.json").write_text(json.dumps(results, indent=2))

    columns = ["x", "yobs", "ycalc", "background", "yweight"]
    data = [list(hist.getdata(name)) for name in columns]
    with open(HERE / "gsas2_fit.csv", "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(columns)
        writer.writerows(zip(*data, strict=True))

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
