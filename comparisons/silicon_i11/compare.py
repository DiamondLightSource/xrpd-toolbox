"""Compare the xrpd-toolbox silicon refinement with GSAS-II and TOPAS.

    python compare.py /path/to/1410696_summed_mythen3.xye

Runs the xrpd-toolbox refinement (the same stages as rietveld.py's __main__),
then reads whichever of the GSAS-II (gsas2_results.json, gsas2_fit.csv) and
TOPAS (si_topas_results.txt, si_topas_fit.txt) outputs are next to this file,
and compares, in xrpd-toolbox units:
  - Rwp, Rexp and GoF recalculated from each program's calculated pattern with
    the same weights (1 / sigma^2 from the file) and range, as well as each
    program's own values (their definitions differ in detail)
  - wavelength, zero, B_iso
  - the Si peak positions each program's refined values give (the wavelength,
    zero and displacement are strongly correlated, so the positions are the
    meaningful comparison) and the peak widths (FWHM) against 2theta
"""

import contextlib
import csv
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.background import ChebyshevBackground
from xrpd_toolbox.fit_engine.pattern_refinement import PatternRefinement
from xrpd_toolbox.fit_engine.peak_shape_functions import FCJPseudoVoigt
from xrpd_toolbox.fit_engine.phases import Phases, RietveldPhase
from xrpd_toolbox.fit_engine.profile_corrections import (
    CapillaryAbsorption,
    Polarisation,
    SampleDisplacement,
)
from xrpd_toolbox.fit_engine.radiation import SynchrotronXray
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
TWO_THETA_MIN, TWO_THETA_MAX = 5.0, 74.82
FWHM_ANGLES = [10, 20, 30, 45, 60, 74]
EIGHT_LN2 = 8 * math.log(2)


def xrpd_toolbox_refinement(
    xye: Path, as_gsas2: bool = False, ftol: float | None = None
) -> tuple[PatternRefinement, dict]:
    """The refined model, and the time (seconds) and solver steps the three
    refinement stages took.

    as_gsas2: the closest equivalent of gsas2_refine.py - S/L = H/L (GSAS-II's
    SH/L), and no absorption correction (fixed at muR = 0 in rietveld.py's
    example, so it changes nothing but the time).
    ftol: the solver's convergence tolerance (scipy's default, 1e-8, if None).
    1e-3 is GSAS-II's: it stops when chi^2 changes by less than 0.1%."""
    data = ScatteringData.from_xye(
        str(xye),
        x_unit="tth",
        radiation=SynchrotronXray.from_energy(15),  # keV, its wavelength refined
    ).trim_data(x_min=TWO_THETA_MIN, x_max=TWO_THETA_MAX)

    irf = FCJPseudoVoigt()
    model = PatternRefinement(
        data=data,
        background=ChebyshevBackground.estimate(data.x, data.y, degree=12),
        phases=Phases.from_cif(REPO / "cifs" / "Si.cif"),
        irf=irf,
        corrections=[Polarisation(fraction=Parameter(1.0, refine=False))],
    )
    silicon = model.phase_as(0, RietveldPhase).structure
    model.fix_parameters(silicon.lattice.a)
    if as_gsas2:
        irf.h_l = Parameter(expr="irf.s_l")
        model.apply_constraints()
    solver: dict[str, Any] = {} if ftol is None else {"ftol": ftol}

    steps = 0

    def refine() -> None:
        nonlocal steps
        steps += model.refine_model(verbose=False, **solver)[2].nfev

    model.calculate_profile()  # compile the numba kernels outside the timing
    start = time.perf_counter()
    with contextlib.redirect_stdout(io.StringIO()):
        model.fix_parameters(irf)
        model.refine_parameters(model.data.radiation)  # its wavelength
        refine()
        model.refine_parameters(irf.u, irf.w, irf.x, irf.y)
        refine()
        model.corrections.append(SampleDisplacement())
        if not as_gsas2:
            model.corrections.append(CapillaryAbsorption())
        model.refine_parameters(irf.s_l, silicon.atoms[0].b_iso)
        refine()
    timing = {"seconds": time.perf_counter() - start, "steps": steps}
    return model, timing


# everything in xrpd-toolbox units: degrees, FWHM^2 in deg^2, B in A^2
def ours(model: PatternRefinement, timing: dict) -> dict:
    irf = model.irf_as(FCJPseudoVoigt)
    displacement = model.get_correction(SampleDisplacement)
    x = model.data.x
    return {
        "own": {"Rwp": model.rwp, "Rexp": model.rexp, "GoF": model.goof},
        "seconds": timing["seconds"],
        "iterations": timing["steps"],
        "wavelength": float(model.data.wavelength),  # type: ignore[arg-type]
        "zero": float(model.zero_offset),
        "perpendicular": float(displacement.perpendicular),
        "parallel": float(displacement.parallel),
        "B_iso": float(model.phase_as(0, RietveldPhase).structure.atoms[0].b_iso),
        "u": float(irf.u),
        "v": float(irf.v),
        "w": float(irf.w),
        "x": float(irf.x),
        "y": float(irf.y),
        "s_l": float(irf.s_l),
        "h_l": float(irf.h_l),
        "curve": (x, model.data.y, np.asarray(model.calculate_profile()), model.data.e),
    }


def gsas2() -> dict | None:
    results_file, fit_file = HERE / "gsas2_results.json", HERE / "gsas2_fit.csv"
    if not (results_file.exists() and fit_file.exists()):
        return None
    results = json.loads(results_file.read_text())
    inst = results["instrument"]
    # Debye-Scherrer shift (GSAS-II GSASIIstrMath.GetReflPos), DisplaceX/Y in
    # microns: 2theta -= 2 * 0.09 / (pi R) (DisplaceX cos 2theta + DisplaceY sin 2theta)
    per_micron = 2 * 9e-2 / (math.pi * results["goniometer_radius"])
    with open(fit_file) as file:
        rows = np.array([[float(v) for v in row] for row in list(csv.reader(file))[1:]])
    x, yobs, ycalc, _, weight = rows.T
    sigma = np.where(weight > 0, 1 / np.sqrt(np.maximum(weight, 1e-300)), np.inf)
    return {
        "own": {
            "Rwp": results["residuals"].get("wR"),
            "Rexp": None,
            "GoF": results.get("gof"),
        },
        "seconds": results.get("timing", {}).get("seconds"),
        "iterations": results.get("timing", {}).get("cycles"),
        "wavelength": inst["Lam"],
        "zero": inst["Zero"],
        "perpendicular": -per_micron * results["displace_x"],
        "parallel": -per_micron * results["displace_y"],
        "B_iso": 8 * math.pi**2 * results["uiso"],
        # sigma^2 in centideg^2 -> FWHM^2 in deg^2; Lorentzian FWHM centideg -> deg
        "u": inst["U"] * EIGHT_LN2 / 1e4,
        "v": inst["V"] * EIGHT_LN2 / 1e4,
        "w": inst["W"] * EIGHT_LN2 / 1e4,
        "x": inst["X"] / 100,
        "y": inst["Y"] / 100,
        # GSAS-II has one SH/L = (S + H) / L, with S = H
        "s_l": inst["SH/L"] / 2,
        "h_l": inst["SH/L"] / 2,
        "curve": (x, yobs, ycalc, sigma),
    }


def topas() -> dict | None:
    results_file, fit_file = HERE / "si_topas_results.txt", HERE / "si_topas_fit.txt"
    if not (results_file.exists() and fit_file.exists()):
        return None
    values = {}
    for line in results_file.read_text().splitlines():
        if line.strip():
            name, value, *_ = line.split()
            values[name] = float(value)
    x, yobs, ycalc, sigma = np.loadtxt(fit_file).T
    return {
        "own": {"Rwp": values["r_wp"], "Rexp": values["r_exp"], "GoF": values["gof"]},
        # TOPAS reports its time in the .out file and console, not here
        "seconds": values.get("seconds"),
        "iterations": None,
        "wavelength": values["lambda"],
        "zero": values["zero"],
        "perpendicular": values["disp_perp"],
        "parallel": values["disp_par"],
        "B_iso": values["beq"],
        "u": values["U"],
        "v": values["V"],
        "w": values["W"],
        # TOPAS X multiplies tan(theta) (xrpd-toolbox y), Y 1/cos(theta) (x)
        "x": values["Y"],
        "y": values["X"],
        "s_l": values["s_l"],
        "h_l": values["h_l"],
        "curve": (x, yobs, ycalc, sigma),
    }


def common_agreement(curve, n_parameters: int) -> dict:
    """Rwp, Rexp and GoF (percent) with the same definition for every program"""
    x, yobs, ycalc, sigma = (np.asarray(c, dtype=float) for c in curve)
    keep = (
        (x >= TWO_THETA_MIN) & (x <= TWO_THETA_MAX) & np.isfinite(sigma) & (sigma > 0)
    )
    yobs, ycalc, weight = yobs[keep], ycalc[keep], 1 / sigma[keep] ** 2
    rwp = math.sqrt(np.sum(weight * (yobs - ycalc) ** 2) / np.sum(weight * yobs**2))
    rexp = math.sqrt((keep.sum() - n_parameters) / np.sum(weight * yobs**2))
    return {
        "Rwp": 100 * rwp,
        "Rexp": 100 * rexp,
        "GoF": rwp / rexp,
        "points": int(keep.sum()),
    }


def peak_positions(result: dict, d_spacings: np.ndarray) -> np.ndarray:
    two_theta = np.degrees(2 * np.arcsin(result["wavelength"] / (2 * d_spacings)))
    radians = np.radians(two_theta)
    return (
        two_theta
        + result["zero"]
        + result["perpendicular"] * np.cos(radians)
        + result["parallel"] * np.sin(radians)
    )


def fwhm(result: dict, two_theta: np.ndarray) -> np.ndarray:
    """Thompson-Cox-Hastings FWHM (degrees), as all three programs combine it"""
    tan = np.tan(np.radians(two_theta / 2))
    cos = np.cos(np.radians(two_theta / 2))
    hg = np.sqrt(np.maximum(result["u"] * tan**2 + result["v"] * tan + result["w"], 0))
    hl = result["x"] / cos + result["y"] * tan
    return (
        hg**5
        + 2.69269 * hg**4 * hl
        + 2.42843 * hg**3 * hl**2
        + 4.47163 * hg**2 * hl**3
        + 0.07842 * hg * hl**4
        + hl**5
    ) ** 0.2


def fmt(value, spec: str) -> str:
    return "-" if value is None else format(value, spec)


def main(xye: Path) -> None:
    model, timing = xrpd_toolbox_refinement(xye)
    n_parameters = len(model.get_refinement_parameters())
    results = {"xrpd-toolbox": ours(model, timing)}
    # the closest equivalent of the GSAS-II refinement, with scipy's and with
    # GSAS-II's convergence tolerance
    for name, ftol in (("S=H", None), ("S=H ftol 1e-3", 1e-3)):
        results[name] = ours(*xrpd_toolbox_refinement(xye, as_gsas2=True, ftol=ftol))
    for name, read in (("GSAS-II", gsas2), ("TOPAS", topas)):
        result = read()
        if result is None:
            print(
                f"(no {name} results next to this file - run it first, see README.md)"
            )
        else:
            results[name] = result

    names = list(results)
    print("\n" + " " * 30 + "".join(f"{n:>16}" for n in names))

    def row(label: str, values: list, spec: str) -> None:
        print(f"{label:<30}" + "".join(f"{fmt(v, spec):>16}" for v in values))

    common = {n: common_agreement(r["curve"], n_parameters) for n, r in results.items()}
    limits = f"{TWO_THETA_MIN}-{TWO_THETA_MAX} deg"
    print(f"Same definition ({n_parameters} parameters, {limits}):")
    for key in ("Rwp", "Rexp", "GoF"):
        row(f"  {key}", [common[n][key] for n in names], ".4f")
    print("Each program's own:")
    for key in ("Rwp", "Rexp", "GoF"):
        row(f"  {key}", [results[n]["own"][key] for n in names], ".4f")
    row("Refinement time (s)", [results[n]["seconds"] for n in names], ".2f")
    # xrpd-toolbox: solver steps (scipy's nfev, which leaves out the
    # n_parameters evaluations of each finite-difference Jacobian); GSAS-II:
    # least-squares cycles (analytic derivatives)
    row("Steps / cycles", [results[n]["iterations"] for n in names], "d")

    print("Refined values (xrpd-toolbox units):")
    for key, spec in [
        ("wavelength", ".7f"),
        ("zero", ".5f"),
        ("perpendicular", ".5f"),
        ("parallel", ".5f"),
        ("B_iso", ".4f"),
        ("u", ".3e"),
        ("w", ".3e"),
        ("x", ".3e"),
        ("y", ".3e"),
        ("s_l", ".5f"),
        ("h_l", ".5f"),
    ]:
        row(f"  {key}", [results[n][key] for n in names], spec)

    # the Si peaks in range, from xrpd-toolbox's reflections
    reflections = model.phase_as(0, RietveldPhase).structure.calculate_reflections(
        float(model.data.wavelength)  # type: ignore[arg-type]
    )
    bragg = reflections.two_theta
    in_range = (bragg > TWO_THETA_MIN) & (bragg < TWO_THETA_MAX)
    d_spacings = float(model.data.wavelength) / (  # type: ignore[arg-type]
        2 * np.sin(np.radians(bragg[in_range] / 2))
    )
    # eg. "311": the first hkl of each peak, as positive indices, largest first
    labels = [
        "".join(str(i) for i in sorted(np.abs(hkl[0]), reverse=True))
        for hkl, keep in zip(reflections.hkl, in_range, strict=True)
        if keep
    ]

    reference = peak_positions(results["xrpd-toolbox"], d_spacings)
    print("Peak positions (deg), and differences from xrpd-toolbox (millidegrees):")
    for i, label in enumerate(labels):
        if i % 4 and i != len(labels) - 1:
            continue  # every 4th peak, and the last
        diffs = [
            1000 * (peak_positions(results[n], d_spacings)[i] - reference[i])
            for n in names[1:]
        ]
        row(f"  {label} at {reference[i]:.4f}", [0.0, *diffs], "+.2f")

    print("FWHM (deg) against 2theta:")
    angles = np.array(FWHM_ANGLES, dtype=float)
    widths = {n: fwhm(results[n], angles) for n in names}
    for i, angle in enumerate(angles):
        row(f"  {angle:.0f} deg", [widths[n][i] for n in names], ".5f")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
