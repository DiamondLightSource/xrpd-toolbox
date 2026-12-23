# Writing your own IRF

An IRF (instrument resolution function) gives the **shape and width of every
peak** in a pattern. The built-in ones are in
[peak_shape_functions.py](peak_shape_functions.py). To make your own, subclass
`IRF` and write two methods.

## A complete example

Lorentzian peaks whose width grows linearly with angle:

```python
from typing import Literal

import numpy as np
from scipy import sparse

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.peak_shape_functions import (
    IRF,
    lorentzian_shape,
    windowed_peaks,
)


class LinearLorentzian(IRF):
    """Lorentzian peaks, FWHM = a + b * 2theta"""

    irf_type: Literal["LinearLorentzian"] = "LinearLorentzian"

    a: Parameter = Parameter(value=0.02, bounds=[0, np.inf])
    b: Parameter = Parameter(value=0.0, refine=False)

    def calculate_peak_widths(self, peak_centres: np.ndarray) -> np.ndarray:
        return float(self.a) + float(self.b) * peak_centres

    def calculate_peaks(
        self, x: np.ndarray, peak_centres: np.ndarray
    ) -> sparse.csc_array:
        fwhm = self.calculate_peak_widths(peak_centres)
        return windowed_peaks(x, peak_centres, fwhm, self.wdt, lorentzian_shape, fwhm)
```

Use it like any other IRF:

```python
model = PatternRefinement(data=data, phases=phases, irf=LinearLorentzian())
model.refine_parameters(model.irf.a)
model.refine_model()
```

## The parts, and why

**Parameters.** Each field that is a `Parameter` can be refined, and is saved
and loaded with the model.
- Give a parameter `bounds` if some values make no sense. For example, a width
  can't be negative.
- Set `refine=False` on a parameter that the data can hardly determine. Users
  can still free it.

**`irf_type`.** This is the name your IRF is saved under. When a model is
loaded, it is matched back to your class. You must import the module that
defines the class before loading, so that it is registered. If you leave
`irf_type` out, the class name is used.

**`calculate_peak_widths(peak_centres)`** returns each peak's FWHM, in degrees
2θ. The refinement uses the widths for more than the shape:
- each peak is calculated only within `wdt` × FWHM of its centre;
- Le Bail extraction uses them to find peaks too close together to separate;
- they are recorded on the profile, as each phase's `peak_fwhm`.

It may return `(fwhm, eta)` instead, as the Thompson-Cox-Hastings IRFs do. The
first value must be the FWHM.

**`calculate_peaks(x, peak_centres)`** returns **every peak at unit
intensity, as a column of a sparse matrix**. It does not return the summed
pattern, for two reasons:
- **Speed.** The matrix is kept, and the pattern is `peaks @ intensities`.
  While a refinement moves something that changes only intensities, the peaks
  are not calculated again. That includes scales, atom positions, occupancies
  and B factors, as well as the background.
- **Le Bail extraction** needs each peak on its own, to share the observed
  intensity between them.

`windowed_peaks` builds that matrix for you. Give it:
- `x` and the peak centres;
- the FWHM and `self.wdt`, which set each peak's window;
- a shape function;
- one array of values per peak for each extra argument of the shape function.
  In the example, that is `fwhm`.

You don't write `calculate_profile`. The base class gives it as `peaks @
intensities`.

**The shape function**, `shape(dx, *parameters)`, gives the peak's height at a
distance `dx = x - centre` from its centre. It must follow three rules:
- **It must have unit area.** A reflection's intensity is then its integrated
  intensity, whatever its width. Otherwise refining a width would change the
  intensities. `gaussian_shape`, `lorentzian_shape`, `pseudo_voigt_shape` and
  `pearson_vii_shape` are ready to use.
- **It must work on whole arrays, element by element.** It is called once,
  with every point of every peak. `parameters` give each point its own peak's
  values, so write `np.exp(...)` and not `math.exp(...)`.
- **It must depend only on its arguments and the IRF's fields.** The peaks are
  reused until a field or an argument changes, so a value kept anywhere else
  would be missed.

## What you are given

- `x` is sorted, in degrees 2θ, with the zero offset already removed. The
  shape is calculated at the true angle.
- `peak_centres` lists one peak per reflection. With Kα1 and Kα2 radiation it
  lists one per reflection and wavelength. You don't need to handle the
  doublet: the refinement adds the wavelengths together.

## Optional extras

**Sample broadening.** To work with `Microstructure` (crystallite size and
strain), accept `gaussian` and `lorentzian` FWHM arrays and add them to the
instrument's widths. `ThompsonCoxHastingsWidths` shows how:

```python
def calculate_peaks(self, x, peak_centres, **broadening):
    fwhm, eta = self.calculate_peak_widths(peak_centres, **broadening)
    ...
```

**Asymmetric peaks.**
- If the asymmetry is a factor that depends on the peak, pass what it needs as
  shape parameters. For example, `TCHZ.calculate_shape` takes each peak's
  `two_theta`.
- If a peak is a sum of shifted peaks, use `windowed_peaks` for those, then
  `combine_peaks` to add them into one column per peak. `FCJPseudoVoigt` does
  this, with a pseudo-Voigt at each point of its axial-divergence quadrature.

## Checking it

[tests/test_peak_shapes.py](../../../tests/test_peak_shapes.py) checks every
built-in IRF. Write the same three checks for yours:
- **The area is the intensity, whatever the width.** Use a wide `wdt` so the
  tails are included, and integrate with `np.trapezoid`.
- **The peak is where you put it**, with the FWHM that
  `calculate_peak_widths` gives.
- **The profile is the sum of the peaks.** `calculate_profile(x, centres,
  intensities)` equals `calculate_peaks(x, centres) @ intensities`, and each
  column equals that peak calculated on its own.
