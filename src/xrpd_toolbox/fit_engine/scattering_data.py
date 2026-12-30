"""Powder diffraction data, and the radiation it was measured with."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from pydantic import model_validator

from xrpd_toolbox.core import XUnit, XYEData
from xrpd_toolbox.fit_engine.radiation import RadiationType


class ScatteringData(XYEData):
    """x (in x_unit), y and e, measured with radiation: its wavelengths (eg.
    LabXray.from_anode("Cu"), Ka1 and Ka2) are refined like any other
    parameters, eg. model.refine_parameters(data.radiation)."""

    x_unit: XUnit = "tth"  # type: ignore[override]
    radiation: RadiationType

    @model_validator(mode="after")
    def validate_data_units(self):
        if self.radiation.kind == "xray" and self.x_unit == "tof":
            raise ValueError("x_unit cannot be 'tof' for x-ray data")
        return self

    @property
    def wavelength(self) -> float:
        """The main wavelength (Angstrom), eg. Ka1: see radiation"""
        return float(self.radiation.wavelengths()[0])

    def plot(self, show: bool = True):
        plt.figure(figsize=(16, 10))
        plt.errorbar(self.x, self.y, yerr=self.e, fmt="o", label="Data")
        plt.xlabel(f"{self.x_unit}")
        plt.ylabel("Intensity (a.u.)")
        plt.title(f"Scattering Data ({type(self.radiation).__name__})")

        if show:
            plt.legend()
            plt.show()

    # If this doesn't accept the data format:
    # I recommend using POWDLL to convert data to TOPAS style .xye format
    @classmethod
    def from_xye(
        cls, filepath: str | Path, x_unit: XUnit, radiation: RadiationType
    ) -> "ScatteringData":
        """Loads scattering data from a CSV file. The file should have 3 (or 2) columns:
        x, y and optionally e (error)
        Equivalent the TOPAS xye format
        """
        try:
            x, y, e = np.genfromtxt(str(filepath), unpack=True, dtype=float)
        except ValueError:
            x, y = np.genfromtxt(str(filepath), unpack=True, dtype=float)
            e = None

        return cls(
            title=Path(filepath).stem,
            x=x,
            y=y,
            e=e,
            x_unit=x_unit,
            radiation=radiation,
            filepath=str(filepath),
        )

    @classmethod
    def from_fullprof(
        cls, filepath: str | Path, x_unit: XUnit, radiation: RadiationType
    ) -> "ScatteringData":
        """Loads scattering data from a .xy or .dat file.
        The file should have 3 columns x, y and error
        Equivalent the fullprof INSTRM=10 format
        """
        x, y, e = np.genfromtxt(
            str(filepath),
            skip_header=1,
            comments="!",
            unpack=True,
            dtype=float,
        )

        return cls(
            title=Path(filepath).stem,
            x=x,
            y=y,
            e=e,
            x_unit=x_unit,
            radiation=radiation,
            filepath=str(filepath),
        )
