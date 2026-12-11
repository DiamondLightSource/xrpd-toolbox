"""The incident radiation (x-ray / neutron, wavelength / energy)."""

# from numba import njit
from pydantic import model_validator

from xrpd_toolbox.core import (
    DataType,
)
from xrpd_toolbox.fit_engine.fitting_core import (
    RefinementBaseModel,
)
from xrpd_toolbox.utils.unit_conversion import (
    beam_energy_to_wavelength,
)


class Radiation(RefinementBaseModel):
    """This defines the type of radiation that is diffracting"""

    radiation: DataType
    wavelength: float | int | None = None
    energy: float | int | None = None

    @model_validator(mode="after")
    def check_wavelength_or_energy(self):
        if (
            self.radiation in ["xray", "lab-xray", "cw-neutron"]
            and self.energy is not None
            and self.wavelength is None
        ):
            self.wavelength = beam_energy_to_wavelength(self.energy)

        return self
