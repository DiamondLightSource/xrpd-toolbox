"""The calculated pattern of a Rietveld refinement, and everything it was
calculated from: each phase's reflections (hkl, positions, intensities,
widths) and pattern, and the background.

ReitveldRefinement.calculate_profile builds a Profile, ProfileCorrections
then modify it (eg. intensities, positions), and finally the peaks are
calculated from the corrected reflections.
"""

import numpy as np
from pydantic import Field, model_validator

from xrpd_toolbox.core import SerialisableNDArray, XRPDBaseModel
from xrpd_toolbox.fit_engine.reflections import Reflections


class PhaseProfile(XRPDBaseModel):
    """One phase's reflections and its contribution to the pattern.

    Per reflection (merged peak) i:
        hkl[i]              every hkl at that position (symmetry equivalents)
        bragg_two_theta[i]  the Bragg angle (degrees), from the structure alone
        structure_factors[i]  |F| of the peak: the multiplicity-weighted rms
                            |F| of its reflections (|F| itself when they are
                            all symmetry equivalents)
        multiplicities[i]   the number of reflections in the peak
        peak_positions[i]   where the peak is on the data axis: the Bragg angle
                            plus the zero offset and any position corrections
        peak_intensities[i] the integrated intensity: multiplicity * |F|^2 / V^2,
                            Lorentz factor, phase scale and any intensity
                            corrections
        peak_fwhm[i]        the peak width, from the IRF (once calculated)
        gaussian_broadening[i], lorentzian_broadening[i]
                            sample broadening (FWHM, degrees 2theta) added to
                            the IRF's widths, eg. by Microstructure (None: none)
    pattern_intensity is the phase's calculated intensity at each x (zero
    until the peaks are calculated). reciprocal_lattice_matrix has the
    reciprocal lattice vectors a*, b*, c* as rows (q = hkl @ it, see
    q_vectors_from_hkl).
    """

    name: str | None = None
    hkl: list[SerialisableNDArray] = Field(repr=False)
    bragg_two_theta: SerialisableNDArray = Field(repr=False)
    structure_factors: SerialisableNDArray = Field(repr=False)
    multiplicities: SerialisableNDArray = Field(repr=False)
    peak_positions: SerialisableNDArray = Field(repr=False)
    peak_intensities: SerialisableNDArray = Field(repr=False)
    peak_fwhm: SerialisableNDArray | None = Field(default=None, repr=False)
    gaussian_broadening: SerialisableNDArray | None = Field(default=None, repr=False)
    lorentzian_broadening: SerialisableNDArray | None = Field(default=None, repr=False)
    pattern_intensity: SerialisableNDArray = Field(repr=False)
    reciprocal_lattice_matrix: SerialisableNDArray = Field(repr=False)

    @model_validator(mode="after")
    def check_lengths(self):
        n = len(self.hkl)
        for name in [
            "bragg_two_theta",
            "structure_factors",
            "multiplicities",
            "peak_positions",
            "peak_intensities",
        ]:
            if len(getattr(self, name)) != n:
                raise ValueError(
                    f"{n} reflections but {len(getattr(self, name))} {name}"
                )
        return self

    def __len__(self) -> int:
        return len(self.hkl)

    def broaden(
        self, gaussian: np.ndarray | float = 0.0, lorentzian: np.ndarray | float = 0.0
    ) -> None:
        """Add sample broadening (FWHM, degrees 2theta) to every reflection:
        Gaussian widths add in quadrature, Lorentzian ones linearly"""
        old_g = 0.0 if self.gaussian_broadening is None else self.gaussian_broadening
        old_l = (
            0.0 if self.lorentzian_broadening is None else self.lorentzian_broadening
        )
        n = len(self)
        self.gaussian_broadening = np.broadcast_to(np.hypot(old_g, gaussian), n).copy()
        self.lorentzian_broadening = np.broadcast_to(old_l + lorentzian, n).copy()

    def reflections(self) -> Reflections:
        """hkl and positions of every reflection"""
        return Reflections(hkl=self.hkl, positions=self.peak_positions)


class Profile(XRPDBaseModel):
    """The calculated pattern: what ReitveldRefinement.calculate_profile
    produced, and everything it was calculated from.

    intensity (the calculated y at each x) is background + every phase's
    pattern. phases are in the same order as the refinement's phases."""

    x: SerialisableNDArray = Field(repr=False)
    background: SerialisableNDArray = Field(repr=False)
    phases: list[PhaseProfile] = Field(repr=False)
    wavelength: float | None = None  # Angstrom

    @property
    def intensity(self) -> np.ndarray:
        """The calculated pattern: background + every phase's pattern"""
        total = np.array(self.background, dtype=float, copy=True)
        for phase in self.phases:
            total += phase.pattern_intensity
        return total

    @property
    def reflections(self) -> list[Reflections]:
        """Each phase's reflections inside the data range"""
        x_min, x_max = float(np.min(self.x)), float(np.max(self.x))
        return [phase.reflections().in_range(x_min, x_max) for phase in self.phases]

    @property
    def peak_positions(self) -> np.ndarray:
        """Positions of every phase's reflections inside the data range"""
        return np.concatenate([r.positions for r in self.reflections] or [np.zeros(0)])
