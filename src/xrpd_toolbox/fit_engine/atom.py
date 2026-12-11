from typing import Annotated, Any

import numpy as np
from pydantic import BeforeValidator

from xrpd_toolbox.core import (
    Parameter,
    ParameterArray,
    SerialisableNDArray,
    XRPDBaseModel,
)


def _as_parameter_array(value: Any) -> Any:
    """Numbers (eg. from a cif) become fixed, non-negative Parameters; a
    ParameterArray or a saved one is left for pydantic to validate"""
    if isinstance(value, ParameterArray | dict):
        return value
    return ParameterArray(
        parameter_array=[
            Parameter(value=float(v), refine=False, bounds=[0, np.inf])
            for v in np.atleast_1d(value)
        ]
    )


# one refinable, non-negative value per atom, eg. B_iso
AtomParameters = Annotated[ParameterArray, BeforeValidator(_as_parameter_array)]


class Atom(XRPDBaseModel):
    """This describes an atom"""

    label: str  # elemnt label ie Si1 Si2
    element: str  # element name eg Si
    xyz: SerialisableNDArray  # fractional coorindates of xyz #type: ignore
    b_iso: float
    occupancy: float = 1.0

    @property
    def x(self) -> float:
        return float(self.xyz[0])

    @property
    def y(self) -> float:
        return float(self.xyz[1])

    @property
    def z(self) -> float:
        return float(self.xyz[2])


class Atoms(XRPDBaseModel):
    """This is the array version of atoms"""

    labels: SerialisableNDArray  # element label ie Si1 Si2
    elements: SerialisableNDArray  # element name eg Si
    xyz: SerialisableNDArray  # fractional coordinates of xyz
    # isotropic displacement (Debye-Waller) parameter per atom, in Angstrom^2.
    # Fixed by default; refine eg. with atoms.b_iso[0].refine = True
    b_iso: AtomParameters
    occupancies: SerialisableNDArray

    def __getitem__(self, label_or_index: str | int) -> Atom:
        if isinstance(label_or_index, int):
            index = label_or_index
        elif isinstance(label_or_index, str):
            index = np.where(self.labels == label_or_index)[0][0]
        else:
            raise ValueError("label_or_index must be a string or an integer")

        label = self.labels[index]
        element = self.elements[index]
        xyz = self.xyz[index]
        b_iso = float(self.b_iso[index])
        occupancy = self.occupancies[index]

        return Atom(
            label=label,
            element=element,
            xyz=xyz,
            b_iso=b_iso,
            occupancy=occupancy,
        )


# if __name__ == "__main__":
#     # Example usage
#     atom = Atom(
#         label="Si1",
#         element="Si",
#         xyz=np.array([0.0, 0.0, 0.0]),
#         b_iso=1.0,
#         occupancy=1.0,
#     )

#     atoms = [atom, atom]

#     positions = np.stack([a.xyz for a in atoms])

#     print(positions)
