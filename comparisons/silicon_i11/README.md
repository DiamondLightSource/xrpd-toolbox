# Silicon (I11, MYTHEN): xrpd-toolbox vs GSAS-II vs TOPAS

The same Rietveld refinement in three programs: the silicon example in
`src/xrpd_toolbox/fit_engine/examples.py` (`refine_silicon`).

- **Data:** `tests/data/i11/1410696_summed_mythen3.xye`, 5.0–74.82° 2θ (17,451 points). It is weighted by 1/σ² from the file's esds.
- **Model:**
  - Si (Fd-3m, a = 5.4307 Å, fixed); the wavelength is refined from 15 keV.
  - A 13-term Chebyshev background.
  - Thompson–Cox–Hastings pseudo-Voigt peaks with Finger–Cox–Jephcoat axial divergence. S/L is refined and H/L is fixed at 0.005.
  - Zero offset and capillary displacement.
  - No angle-dependent polarisation (vertical scattering plane).
  - B_iso is refined.
- **Stages:**
  1. scale, wavelength, zero and background;
  2. adds the peak widths (u, w, x, y);
  3. adds S/L, the displacement and B_iso.

## Running it

1. **GSAS-II.** Run this with GSAS-II's Python, not xrpd-toolbox's:
   ```
   python gsas2_refine.py /path/to/1410696_summed_mythen3.xye
   ```
   It writes `si_i11.gpx`, `gsas2_results.json` and `gsas2_fit.csv`.
2. **TOPAS.** Copy the `.xye` file next to `si_i11_topas.inp` and run it in three stages, as the comments at the top of the file describe. Each stage starts from the previous `.out` file and removes some `!` (fix) markers. TOPAS writes `si_topas_results.txt` and `si_topas_fit.txt`.
3. **Compare.** Run this with xrpd-toolbox's Python, from this folder:
   ```
   python compare.py /path/to/1410696_summed_mythen3.xye
   ```
   It runs the xrpd-toolbox refinement and reads whichever of the GSAS-II and TOPAS outputs are present.

## What is compared

- **Agreement factors:** Rwp, Rexp and GoF are recalculated from every program's calculated pattern with one definition: the same weights, range and number of parameters. Each program's own figures are also shown; their definitions differ in detail, such as point counting and whether the background is included.
- **Peak positions** of the Si reflections. Wavelength, zero and displacement are strongly correlated, and each program splits the same positions between them differently, so the positions are the meaningful comparison.
- **Peak widths (FWHM)** at a range of angles.
- **Refined values,** converted to xrpd-toolbox units.

## How parameters correspond

| xrpd-toolbox | GSAS-II | TOPAS |
|---|---|---|
| `u`, `v`, `w`: Gaussian FWHM² = u tan²θ + v tanθ + w (deg²) | `U`, `V`, `W`: σ² in centideg²; U = u·10⁴/(8 ln 2) | `TCHZ_Peak_Type` U, V, W (deg², as xrpd-toolbox) |
| `x`, `y`: Lorentzian FWHM = x/cosθ + y tanθ (deg) | `X`, `Y` (centideg): X = 100x, Y = 100y | Y = x (1/cosθ), X = y (tanθ): **swapped names** |
| `s_l`, `h_l` (FCJ S/L, H/L) | `SH/L` = (S + H)/L, **assumes S = H** | `Finger_et_al(s_l, …, h_l, …)` |
| `Polarisation(fraction=K)`: P = K + (1−K)cos²2θ | `Polariz.` = K (same form) | `LP_Factor(90)` for K = 1 |
| `SampleDisplacement`: Δ2θ = perpendicular·cos2θ + parallel·sin2θ (deg) | Debye–Scherrer `DisplaceX`, `DisplaceY` (µm): Δ2θ = −2·0.09/(πR)·(DX cos2θ + DY sin2θ) | user equation: `th2_offset = disp_perp Cos(2 Th) + disp_par Sin(2 Th)` |
| `zero_offset` (peaks at Bragg + zero) | `Zero` | `Zero_Error` |
| `b_iso` (Å²) | `Uiso` = B/(8π²) | `beq` |
| `phases[0].scale` | histogram `Scale` (phase fraction fixed) | `scale` |

The intended differences between the programs:

- **GSAS-II's SH/L** cannot represent xrpd-toolbox's S/L = 0.0134 with H/L = 0.005, because it assumes S = H. Its axial-divergence asymmetry is therefore not identical, which will show up as small differences in the widths and positions of low-angle peaks. For an exact match, constrain xrpd-toolbox's H/L to equal S/L:
  ```python
  irf.h_l = Parameter(expr="irf.s_l")  # irf: the FCJPseudoVoigt given to the model
  ```
- **Backgrounds:** all three use 13 Chebyshev terms, but the programs scale 2θ onto [−1, 1] differently, so the coefficients aren't comparable. Only the fitted curves are.
- **Structure:** `Si_origin2.cif` is `cifs/Si.cif` (Si at 0, 0, 0 in origin choice 1) written in origin choice 2, with Si at ⅛, ⅛, ⅛. Origin choice 2 is the default for GSAS-II and TOPAS. Do not load it into xrpd-toolbox: with no symmetry operators in the file, xrpd-toolbox uses origin choice 1 for Fd-3m and would describe a different structure.

- **Sample broadening:** `gsas2_refine.py` switches off GSAS-II's default crystallite size (1 µm) and microstrain (1000 µε) broadening, because xrpd-toolbox's widths are all instrumental. With the defaults left on, X and Y refine negative to cancel them.
- **Cycles:** GSAS-II stops after 3 cycles by default, before this refinement has converged. `gsas2_refine.py` allows up to 100.

## Results: GSAS-II

GSAS-II 2.0.0, built from source (Python 3.11, aarch64 Linux in Docker).

`compare.py` runs xrpd-toolbox three ways:

- **as-is:** as in `examples.py`'s `refine_silicon`.
- **S=H:** the closest equivalent of the GSAS-II refinement. It constrains H/L = S/L, as GSAS-II's single SH/L parameter does, and leaves out the absorption correction. The stages and the 24 refined parameters are then the same as GSAS-II's.
- **S=H ftol 1e-3:** the same, but stopping when χ² changes by less than 0.1%. That is GSAS-II's convergence test; scipy's default is 10⁻⁸.

| | as-is | S=H | S=H ftol 1e-3 | GSAS-II |
|---|---|---|---|---|
| Rwp (same definition, %) | 3.704 | 3.747 | 3.747 | 3.886 |
| GoF | 4.043 | 4.089 | 4.089 | 4.241 |
| wavelength (Å) | 0.830770 | 0.830869 | 0.830868 | 0.830583 |
| B_iso (Å²) | 0.435 | 0.435 | 0.435 | 0.454 |
| S/L, H/L | 0.0134, 0.005 | 0.0092 (S = H) | 0.0092 (S = H) | 0.0091 (S = H) |
| largest peak-position difference from as-is (millidegrees) | — | 1.2 | 1.2 | 1.1 |
| FWHM at 10° / 45° / 74° (°) | 0.0213 / 0.0267 / 0.0350 | 0.0218 / 0.0268 / 0.0345 | 0.0218 / 0.0268 / 0.0345 | 0.0216 / 0.0265 / 0.0338 |
| **refinement time, 3 stages (s)** | 0.78 | 0.70 | **0.62** | **0.95** |
| solver steps / cycles | 59 | 56 | 43 | 32 |

Notes on the results:

- **Speed:** for the equivalent refinement with the same convergence test, xrpd-toolbox takes 0.62 s and GSAS-II 0.95 s.
  - GSAS-II takes fewer cycles (32), each about 30 ms, with analytic derivatives.
  - xrpd-toolbox takes more steps (43), each about 14 ms, because it builds its Jacobian by finite differences: 24 extra model evaluations per step, each about 0.29 ms.
  - Most of those evaluations reuse the reflection list, expanded atoms and structure factors from the previous one; only a change in the lattice, wavelength or atoms rebuilds them. Before this reuse, one evaluation took 0.79 ms and the equivalent refinement 0.96 s.
  - The tighter default tolerance adds about 15% to xrpd-toolbox's time and changes Rwp in the fifth significant figure.
  - The timings cover only the three refinement stages, without loading or setup, on 17,451 points, and were repeatable to about ±0.05 s over three runs each.
  - "Steps" is scipy's `nfev`, which doesn't count the Jacobian's evaluations.
- **Positions agree:** the programs divide them differently between zero, wavelength and displacement, but the positions themselves agree to within about 1 millidegree, about 5% of a peak width.
- **Rwp:** with the same S = H restriction, xrpd-toolbox finds S/L = 0.0092, close to GSAS-II's 0.0091. Its Rwp of 3.747% is still below GSAS-II's 3.886%; the gap is unexplained. Possible causes are the two programs' axial-divergence calculations and peak cut-offs.

## What has been checked, and what has not

- **GSAS-II:** run, as above.
- **TOPAS:** not run, because no licence was available.
- **`compare.py`:** fed xrpd-toolbox's own results converted into TOPAS units, it reads them back to identical values.

**TOPAS, to check on first use:**
  - The argument order of `TCHZ_Peak_Type` (U, V, W, Z, X, Y) and of `Finger_et_al` against your `topas.inc`.
  - That `space_group "F d -3 m"` is origin choice 2 in your installation. In origin choice 2, 200 must be absent and 222 almost absent; if 200 appears, use the origin-1 position (0, 0, 0).
  - The `Out(...)` and `xdd_out` syntax.
