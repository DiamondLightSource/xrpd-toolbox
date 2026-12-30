"""The incident radiation: x-rays or neutrons, and their wavelengths.

ScatteringData holds one as `radiation: RadiationType`.

    SynchrotronXray.from_wavelength(0.826)   # Angstrom
    SynchrotronXray.from_energy(15)          # keV
    LabXray.from_anode("Cu")                 # Cu Ka1 + Ka2
    LabXray.from_anode("Cu", ka2=False)      # Ka1 only
    ConstantWavelengthNeutron.from_wavelength(1.594)

Everything here is constant wavelength (x is 2theta in degrees):
time-of-flight neutrons will need their own d <-> x conversion (see
unit_conversion.d_to_tof).
"""

from typing import Annotated, Any, ClassVar, Literal, Self, TypeAlias

import numpy as np
from pydantic import Field

from xrpd_toolbox.core import Parameter, to_parameter
from xrpd_toolbox.fit_engine.fitting_core import (
    Component,
    ComponentOf,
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

RadiationKind: TypeAlias = Literal["xray", "neutron"]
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


class Radiation(Component):
    """Base class for the incident radiation.

    A subclass sets kind, gives the main wavelength as a Parameter named
    `wavelength` (so it can be refined), and implements wavelengths(). With
    more than one wavelength (eg. Ka1 + Ka2) it also implements
    intensities().

    polarisation_fraction: the starting fraction of the Polarisation
    correction (see there). 1 means no correction (eg. neutrons)."""

    type_field: ClassVar[str] = "radiation_type"
    kind: ClassVar[RadiationKind]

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

    def emission_lines(self, two_theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For peaks at Bragg angles two_theta (degrees) at the main
        wavelength: how far (degrees) each wavelength puts them from there,
        and its intensity (see intensities), each shape (wavelengths, peaks).
        A wavelength that cannot reach a peak (lambda / 2d > 1) adds nothing"""
        two_theta = np.atleast_1d(np.asarray(two_theta, dtype=float))
        offsets = self.bragg_two_theta(self.d_spacing(two_theta)) - two_theta
        reached = np.isfinite(offsets)
        intensities = np.where(reached, self.intensities()[:, None], 0.0)
        return np.where(reached, offsets, 0.0), intensities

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


class Monochromatic(Radiation):
    """The base of a beam of one wavelength.

    wavelength: Angstrom. To refine it against a standard (eg. Si), fix the
        standard's lattice parameter: the two are 100% correlated."""

    wavelength: Parameter = Parameter(value=1.0, refine=False, bounds=[0, np.inf])

    @classmethod
    def from_wavelength(cls, wavelength: float, **kwargs: Any) -> Self:
        """eg. SynchrotronXray.from_wavelength(0.826), the wavelength fixed"""
        parameter = Parameter(value=wavelength, refine=False, bounds=[0, np.inf])
        return cls(wavelength=parameter, **kwargs)

    @classmethod
    def from_energy(
        cls, energy: float, unit: Literal["keV", "eV"] = "keV", **kwargs: Any
    ) -> Self:
        return cls.from_wavelength(
            beam_energy_to_wavelength(energy, unit=unit), **kwargs
        )

    def wavelengths(self) -> np.ndarray:
        return np.array([float(self.wavelength)])


class SynchrotronXray(Monochromatic):
    """A monochromatic synchrotron x-ray beam.

    polarisation_fraction: ~0.95 - 1 for a vertical scattering plane (eg. I11)."""

    radiation_type: Literal["synchrotron_xray"] = "synchrotron_xray"
    kind: ClassVar[RadiationKind] = "xray"

    polarisation_fraction: float = Field(default=0.95, ge=0, le=1)


class ConstantWavelengthNeutron(Monochromatic):
    """A monochromatic neutron beam: unpolarised, so no polarisation
    correction"""

    radiation_type: Literal["cw_neutron"] = "cw_neutron"
    kind: ClassVar[RadiationKind] = "neutron"

    polarisation_fraction: float = Field(default=1.0, ge=0, le=1)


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
    kind: ClassVar[RadiationKind] = "xray"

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
        lines = [
            EmissionLine(
                name=f"{anode} Ka1",
                wavelength=to_parameter(value=ka1_wavelength, refine=False),
            )
        ]
        if ka2:
            lines.append(
                EmissionLine(
                    name=f"{anode} Ka2",
                    wavelength=to_parameter(ka2_wavelength, refine=False),
                    relative_intensity=Parameter(
                        value=ka2_ratio, refine=False, bounds=[0, 1]
                    ),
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


RadiationType = Annotated[Radiation, ComponentOf(Radiation)]
