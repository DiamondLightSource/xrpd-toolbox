"""The incident radiation: x-rays or neutrons, and their wavelengths.

A model stores one as `radiation: RadiationType`.

    SynchrotronXray(wavelength=Parameter(value=0.826, refine=False))
    SynchrotronXray.from_energy(15)          # keV
    LabXray.from_anode("Cu")                 # Cu Ka1 + Ka2
    LabXray.from_anode("Cu", ka2=False)      # Ka1 only

Everything here is constant wavelength (x is 2theta in degrees). Neutrons
will be further subclasses: constant wavelength neutrons only need
kind = "neutron" and polarisation_fraction = 1; time-of-flight needs its own
d <-> x conversion (see unit_conversion.d_to_tof).
"""

from typing import Any, ClassVar, Literal, TypeAlias

import numpy as np
from pydantic import Field

from xrpd_toolbox.core import Parameter
from xrpd_toolbox.fit_engine.fitting_core import (
    Component,
    RefinementBaseModel,
)
from xrpd_toolbox.fit_engine.profile_corrections import (
    Polarisation,
    ProfileCorrectionType,
)
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
    d_to_two_theta,
    q_space_to_d,
    two_theta_to_q,
    wavelength_to_beam_energy,
)

RadiationType: TypeAlias = Literal["xray", "neutron"]
Anode: TypeAlias = Literal["Cr", "Fe", "Co", "Ni", "Cu", "Mo", "Ag"]

# Ka1, Ka2 wavelengths (Angstrom). Cr - Cu: Hoelzer et al., Phys. Rev. A 56,
# 4554 (1997). Mo, Ag: International Tables Vol. C, Table 4.2.2.1.
K_ALPHA_WAVELENGTHS: dict[str, tuple[float, float]] = {
    "Cr": (2.2897260, 2.2936510),
    "Fe": (1.9360410, 1.9399730),
    "Co": (1.7889960, 1.7928350),
    "Ni": (1.6579300, 1.6617560),
    "Cu": (1.5405929, 1.5444274),
    "Mo": (0.7093171, 0.7136075),
    "Ag": (0.5594075, 0.5637981),
}

KA2_KA1_RATIO = 0.5


def _fixed(value: float | Parameter) -> Parameter:
    """value as a Parameter that is not refined (a Parameter is kept)"""
    if isinstance(value, Parameter):
        return value
    return Parameter(value=float(value), refine=False, bounds=[0, np.inf])


def monochromator_polarisation(monochromator_two_theta: float) -> float:
    """The polarisation fraction of an unpolarised beam after a crystal
    monochromator at monochromator_two_theta (degrees), scattering in the
    same plane as the sample:

        K = 1 / (1 + cos^2(2theta_m))

    eg. graphite (002) with Cu: 26.6 -> 0.556; Ge (111) with Cu: 27.3."""
    cos2 = np.cos(np.radians(monochromator_two_theta)) ** 2
    return float(1 / (1 + cos2))


class Radiation(Component):
    """Base class for the incident radiation.

    A subclass sets kind, gives the main wavelength as a Parameter named
    `wavelength` (so it can be refined), and implements wavelengths(). With
    more than one wavelength (eg. Ka1 + Ka2) it also implements
    intensities().

    polarisation_fraction: the starting fraction of the Polarisation
    correction (see there). 1 means no correction (eg. neutrons)."""

    type_field: ClassVar[str] = "radiation_type"
    kind: ClassVar[RadiationType]

    polarisation_fraction: float = Field(default=0.5, ge=0, le=1)

    def wavelengths(self) -> np.ndarray:
        """Each wavelength (Angstrom), the main one first"""
        raise NotImplementedError

    def intensities(self) -> np.ndarray:
        """Each wavelength's intensity relative to the main one"""
        return np.ones(len(self.wavelengths()))

    @property
    def energy(self) -> float:
        """The energy (keV) of the main wavelength"""
        return wavelength_to_beam_energy(float(self.wavelengths()[0]), unit="keV")

    def bragg_two_theta(self, d: np.ndarray) -> np.ndarray:
        """2theta (degrees) of each d (Angstrom) at each wavelength, shape
        (wavelengths, d). NaN where lambda / 2d > 1."""
        d = np.atleast_1d(np.asarray(d, dtype=float))
        with np.errstate(invalid="ignore"):
            return np.stack([d_to_two_theta(d, w) for w in self.wavelengths()])

    def d_spacing(self, two_theta: np.ndarray) -> np.ndarray:
        """d (Angstrom) of 2theta (degrees) at the main wavelength"""
        q = two_theta_to_q(two_theta, float(self.wavelengths()[0]))
        return np.asarray(q_space_to_d(q))

    def d_min(self, two_theta_max: float = 180.0) -> float:
        """The smallest d (Angstrom) any wavelength reaches by two_theta_max"""
        shortest = float(np.min(self.wavelengths()))
        return float(q_space_to_d(two_theta_to_q(min(two_theta_max, 180.0), shortest)))

    def default_corrections(self) -> list[ProfileCorrectionType]:
        """The corrections a refinement starts with: a fixed Polarisation,
        unless polarisation_fraction is 1"""
        if self.polarisation_fraction == 1:
            return []
        fraction = Parameter(
            value=self.polarisation_fraction, refine=False, bounds=[0, 1]
        )
        return [Polarisation(fraction=fraction)]


class SynchrotronXray(Radiation):
    """A monochromatic synchrotron x-ray beam.

    wavelength: Angstrom. To refine it against a standard (eg. Si), fix the
        standard's lattice parameter: the two are 100% correlated.
    polarisation_fraction: ~0.95 - 1 for a vertical scattering plane (eg. I11)."""

    radiation_type: Literal["synchrotron_xray"] = "synchrotron_xray"
    kind: ClassVar[RadiationType] = "xray"

    wavelength: Parameter = Parameter(value=1.0, refine=False, bounds=[0, np.inf])
    polarisation_fraction: float = Field(default=0.95, ge=0, le=1)

    @classmethod
    def from_energy(
        cls, energy: float, unit: Literal["keV", "eV"] = "keV", **kwargs: Any
    ) -> "SynchrotronXray":
        wavelength = beam_energy_to_wavelength(energy, unit=unit)
        return cls(wavelength=_fixed(wavelength), **kwargs)

    def wavelengths(self) -> np.ndarray:
        return np.array([float(self.wavelength)])


class EmissionLine(RefinementBaseModel):
    """One emission line of an x-ray tube. relative_intensity is relative to
    the main line (Ka2 / Ka1 ~ 0.5)."""

    name: str = ""
    wavelength: Parameter = Parameter(value=1.0, refine=False, bounds=[0, np.inf])
    relative_intensity: Parameter = Parameter(
        value=1.0, refine=False, bounds=[0, np.inf]
    )


class LabXray(Radiation):
    """A laboratory x-ray tube: its emission lines, the main one first.
    Every reflection gives one peak per line.

    polarisation_fraction: 0.5 (unpolarised), or with a monochromator
        monochromator_polarisation(its 2theta)."""

    radiation_type: Literal["lab_xray"] = "lab_xray"
    kind: ClassVar[RadiationType] = "xray"

    lines: list[EmissionLine] = Field(min_length=1)

    @classmethod
    def from_anode(
        cls,
        anode: Anode,
        ka2: bool = True,
        ka2_ratio: float = KA2_KA1_RATIO,
        polarisation_fraction: float = 0.5,
    ) -> "LabXray":
        if anode not in K_ALPHA_WAVELENGTHS:
            raise ValueError(
                f"Unknown anode {anode!r}: one of {list(K_ALPHA_WAVELENGTHS)}"
            )
        ka1_wavelength, ka2_wavelength = K_ALPHA_WAVELENGTHS[anode]
        lines = [EmissionLine(name=f"{anode} Ka1", wavelength=_fixed(ka1_wavelength))]
        if ka2:
            lines.append(
                EmissionLine(
                    name=f"{anode} Ka2",
                    wavelength=_fixed(ka2_wavelength),
                    relative_intensity=_fixed(ka2_ratio),
                )
            )
        return cls(lines=lines, polarisation_fraction=polarisation_fraction)

    @property
    def wavelength(self) -> Parameter:
        """The main line's wavelength"""
        return self.lines[0].wavelength

    def wavelengths(self) -> np.ndarray:
        return np.array([float(line.wavelength) for line in self.lines])

    def intensities(self) -> np.ndarray:
        return np.array([float(line.relative_intensity) for line in self.lines])
