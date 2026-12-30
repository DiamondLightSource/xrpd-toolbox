"""The opXRD data set of real powder patterns (one JSON file each, as written
by xrdpattern), and what is known about each one.

A pattern file holds:

    two_theta_values, intensities   the pattern (2theta in degrees)
    label       JSON (as a string): the phases, the x-ray wavelengths, ...
    metadata    JSON (as a string): who measured it, where, the original
                file format, ...

Within label each phase is JSON again, and so is each atom of its basis.
OpxrdPattern decodes all of them:

    pattern = OpxrdPattern.load("opxrd/CNRS/pattern_0.json")
    pattern.label.phases[0].lattice      # (a, b, c, alpha, beta, gamma) or None
    data = pattern.to_scattering_data()  # for the fit engine (eg. indexing)

Labels are as the contributors gave them: most patterns have no phases, some
only a space group or only a cell, and some name a wavelength pair in either
order (see XrayInfo).
"""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import Field, field_validator

from xrpd_toolbox.core import DataType, Parameter, XRPDBaseModel
from xrpd_toolbox.fit_engine.radiation import (
    K_ALPHA_WAVELENGTHS,
    Anode,
    EmissionLine,
    LabXray,
    RadiationType,
    SynchrotronXray,
)
from xrpd_toolbox.fit_engine.scattering_data import ScatteringData

# how close (Angstrom) a wavelength must be to a tube's line to be that line:
# contributors give them to 3 - 7 decimals (eg. Cu Ka1 1.5405, 1.54056)
LINE_TOLERANCE = 0.002

# Cu Ka as one line, the intensity-weighted mean of Ka1 and Ka2
CU_KA_MEAN = 1.5418


def _decoded(value: Any) -> Any:
    """value, or the JSON it holds if it is a string of JSON"""
    if isinstance(value, str) and value.strip()[:1] in ("{", "["):
        return json.loads(value)
    return value


def _number(value: Any) -> float | None:
    """A float from a number or a string of one; None for null or nan"""
    if value is None:
        return None
    number = float(value)
    return None if math.isnan(number) else number


class OpxrdAtom(XRPDBaseModel):
    """One atom of a phase's basis, in fractional coordinates"""

    x: float
    y: float
    z: float
    occupancy: float = 1.0
    symbol: str  # with its charge, eg. "Ba0+"
    wyckoff_letter: str | None = None


class OpxrdPhase(XRPDBaseModel):
    """A phase in a pattern, as far as its contributor described it: any of
    these may be None"""

    lattice: tuple[float, float, float, float, float, float] | None = None
    basis: list[OpxrdAtom] | None = None
    spacegroup: int | None = None  # its number in the International Tables
    chemical_composition: str | None = None
    wyckoff_symbols: list[str] | None = None
    phase_fraction: float | None = None

    @field_validator("lattice", mode="before")
    @classmethod
    def _parse_lattice(cls, value: Any) -> Any:
        """eg. "(6.0948, 6.0953, 12.937, 90.0, 90.0, 90.0)" """
        if isinstance(value, str):
            return ast.literal_eval(value)
        return value

    @field_validator("basis", mode="before")
    @classmethod
    def _parse_basis(cls, value: Any) -> Any:
        value = _decoded(value)
        if isinstance(value, list):
            return [_decoded(atom) for atom in value]
        return value

    @field_validator("spacegroup", mode="before")
    @classmethod
    def _parse_spacegroup(cls, value: Any) -> Any:
        number = _number(value)
        return None if number is None else int(number)

    @field_validator("chemical_composition", mode="before")
    @classmethod
    def _parse_composition(cls, value: Any) -> Any:
        return None if value in (None, "nan", "") else value


class XrayInfo(XRPDBaseModel):
    """The wavelengths (Angstrom) the pattern was measured with: one, a pair
    (a laboratory tube's Ka1 and Ka2, given in either order) or neither"""

    primary_wavelength: float | None = None
    secondary_wavelength: float | None = None

    @field_validator("primary_wavelength", "secondary_wavelength", mode="before")
    @classmethod
    def _parse_wavelength(cls, value: Any) -> Any:
        return _number(value)

    @property
    def wavelengths(self) -> list[float]:
        return [
            w
            for w in (self.primary_wavelength, self.secondary_wavelength)
            if w is not None
        ]

    @property
    def anode(self) -> Anode | None:
        """The tube's anode, if the wavelengths are its Ka1 and Ka2 (in either
        order); else None"""
        if len(self.wavelengths) != 2:
            return None
        pair = sorted(self.wavelengths)
        for anode, lines in K_ALPHA_WAVELENGTHS.items():
            if all(
                abs(w - line) < LINE_TOLERANCE
                for w, line in zip(pair, lines, strict=True)
            ):
                return anode  # type: ignore[return-value]
        return None

    @property
    def is_laboratory(self) -> bool:
        """A laboratory tube: a Ka pair, or one wavelength that is a tube's
        Ka1, Ka2 or Cu's mean Ka"""
        if self.anode is not None:
            return True
        lines = [w for pair in K_ALPHA_WAVELENGTHS.values() for w in pair]
        return len(self.wavelengths) == 1 and any(
            abs(self.wavelengths[0] - line) < LINE_TOLERANCE
            for line in [*lines, CU_KA_MEAN]
        )

    @property
    def wavelength(self) -> float | None:
        """The wavelength to index with: Ka1 of a Ka pair, else the primary
        one (None if there is none)"""
        if self.anode is not None:
            return K_ALPHA_WAVELENGTHS[self.anode][0]
        return self.wavelengths[0] if self.wavelengths else None


class OpxrdLabel(XRPDBaseModel):
    """What is known about the sample and the measurement"""

    phases: list[OpxrdPhase] = Field(default_factory=list)
    xray_info: XrayInfo | None = None
    is_simulated: bool = False
    crystallite_size_nm: float | None = None
    temp_K: float | None = None  # noqa: N815 (the data set's name)

    @field_validator("phases", mode="before")
    @classmethod
    def _parse_phases(cls, value: Any) -> Any:
        value = _decoded(value)
        return [_decoded(phase) for phase in value or []]

    @field_validator("xray_info", mode="before")
    @classmethod
    def _parse_xray_info(cls, value: Any) -> Any:
        return _decoded(value)

    @field_validator("crystallite_size_nm", "temp_K", mode="before")
    @classmethod
    def _parse_number(cls, value: Any) -> Any:
        return _number(value)

    @property
    def reference_phases(self) -> list[OpxrdPhase]:
        """The phases with a cell or a space group to check a result against"""
        return [p for p in self.phases if p.lattice is not None or p.spacegroup]


class OpxrdMetadata(XRPDBaseModel):
    """Where the pattern came from"""

    filename: str | None = None
    institution: str | None = None
    contributor_name: str | None = None
    original_file_format: str | None = None
    measurement_date: str | None = None
    tags: list[str] = Field(default_factory=list)
    xrdpattern_version: str | None = None


class OpxrdPattern(XRPDBaseModel):
    """One pattern of the opXRD data set, with its label and metadata"""

    two_theta_values: list[float]
    intensities: list[float]
    label: OpxrdLabel
    metadata: OpxrdMetadata

    @field_validator("label", "metadata", mode="before")
    @classmethod
    def _parse_json(cls, value: Any) -> Any:
        return _decoded(value)

    @classmethod
    def load(cls, filepath: str | Path) -> OpxrdPattern:
        with open(filepath, encoding="utf-8") as file:
            return cls.model_validate(json.load(file))

    @property
    def is_xray(self) -> bool:
        """Measured with x-rays of a known wavelength"""
        return self.label.xray_info is not None and bool(
            self.label.xray_info.wavelengths
        )

    @property
    def radiation_type(self) -> DataType:
        """lab-xray for a laboratory tube, else xray (eg. a synchrotron)"""
        xray = self.label.xray_info
        return "lab-xray" if xray is not None and xray.is_laboratory else "xray"

    def radiation(self) -> RadiationType:
        """The tube (Ka1 and Ka2) if the wavelengths are a Ka pair; a tube's
        single line if laboratory; else a synchrotron beam at XrayInfo.wavelength"""
        xray = self.label.xray_info
        if xray is None or xray.wavelength is None:
            raise ValueError("The pattern has no wavelength")
        if xray.anode is not None:
            return LabXray.from_anode(xray.anode)
        if xray.is_laboratory:
            line = EmissionLine(wavelength=Parameter(xray.wavelength, refine=False))
            return LabXray(lines=[line])
        return SynchrotronXray.from_wavelength(xray.wavelength)

    def to_scattering_data(self, title: str = "opXRD pattern") -> ScatteringData:
        """The pattern in 2theta, measured with radiation(), sorted by 2theta"""
        two_theta = np.asarray(self.two_theta_values, dtype=float)
        order = np.argsort(two_theta)
        return ScatteringData(
            title=title,
            x=two_theta[order],
            y=np.asarray(self.intensities, dtype=float)[order],
            x_unit="tth",
            radiation=self.radiation(),
        )
