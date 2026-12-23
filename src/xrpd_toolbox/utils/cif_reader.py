import warnings
from pathlib import Path

import numpy as np
from CifFile import ReadCif

from xrpd_toolbox.utils.utils import parse_numbers_with_error

# TODO: do the comment below
# Use U_iso for computation / modeling
# Accept B_iso when reading external data

# uiso- = direct measure of atomic displacement (mean-square displacement).
# biso - debye waller factor


# @njit()
def u_iso_to_b_iso(u_iso: np.ndarray) -> np.ndarray:
    return 8 * np.pi**2 * u_iso


# @njit()
def b_iso_to_u_iso(b_iso: np.ndarray) -> np.ndarray:
    return b_iso / (8 * np.pi**2)


###cif reader
def open_cif(cif_filepath: str | Path, block_number: int = 0) -> dict:
    """opens the cif and returns a dict-like representation of the cif"""
    cif = ReadCif(cif_filepath)
    block_name = list(cif.keys())[block_number]
    block = cif[block_name]

    return block


def get_symmetry_operation_from_cif(cif_filepath: str | Path, block_number: int = 0):
    block = open_cif(cif_filepath=cif_filepath, block_number=block_number)
    synmmetry_operations = np.array(block["_space_group_symop_operation_xyz"])

    return synmmetry_operations


U_ANISO_COMPONENTS = ("11", "22", "33", "12", "13", "23")


def read_u_aniso(block) -> dict[str, np.ndarray]:
    """U11, U22, U33, U12, U13, U23 (Angstrom^2) by atom label, from the
    _atom_site_aniso loop (U or B); empty if the cif has none"""
    for kind in ("U", "B"):
        names = [f"_atom_site_aniso_{kind}_{ij}" for ij in U_ANISO_COMPONENTS]
        if all(name in block for name in names):
            break
    else:
        return {}
    to_u = 1.0 if kind == "U" else 1 / (8 * np.pi**2)
    labels = np.atleast_1d(block["_atom_site_aniso_label"])
    values = np.column_stack(
        [parse_numbers_with_error(block[name])[0] for name in names]
    )
    return {str(label): u * to_u for label, u in zip(labels, values, strict=True)}


# a real B is ~0.2-5 A^2 (U ~0.003-0.06 A^2): a "B" column with every value
# below this holds U (eg. some ICSD exports)
MAX_U_LOOKING_B = 0.1


def read_b_iso(block, n: int) -> np.ndarray:
    """Each atom's isotropic B (Angstrom^2), from _atom_site_B_iso_or_equiv or
    _atom_site_U_iso_or_equiv (U, converted to B = 8 pi^2 U); 0.5 if the cif
    has neither. A B column whose values are all U-sized is read as U, with a
    warning."""
    if "_atom_site_U_iso_or_equiv" in block:
        u_iso, _ = parse_numbers_with_error(block["_atom_site_U_iso_or_equiv"])
        return u_iso_to_b_iso(np.asarray(u_iso, dtype=float))

    if "_atom_site_B_iso_or_equiv" not in block:
        return np.full(n, 0.5)

    b_iso, _ = parse_numbers_with_error(block["_atom_site_B_iso_or_equiv"])
    b_iso = np.asarray(b_iso, dtype=float)
    if np.any(b_iso > 0) and np.all(b_iso < MAX_U_LOOKING_B):
        warnings.warn(
            f"_atom_site_B_iso_or_equiv values ({b_iso.min():.3g} to "
            f"{b_iso.max():.3g}) are all below {MAX_U_LOOKING_B} A^2, too small "
            "for B: reading them as U",
            stacklevel=3,
        )
        return u_iso_to_b_iso(b_iso)
    return b_iso


def read_cif(cif_filepath: str | Path, block_number: int = 0) -> tuple:
    """reads data from a cif and returns
    list of Atom classes and a unit cell class"""

    # TODO: make this use the errors

    block = open_cif(cif_filepath=cif_filepath, block_number=block_number)

    x = np.array(block["_atom_site_fract_x"], dtype=str)
    x, x_e = parse_numbers_with_error(x)
    y = np.array(block["_atom_site_fract_y"], dtype=str)
    y, y_e = parse_numbers_with_error(y)

    z = np.array(block["_atom_site_fract_z"], dtype=str)
    z, z_e = parse_numbers_with_error(z)

    atom_labels = np.array(block["_atom_site_label"])

    if "_atom_site_type_symbol" in block:
        elements = np.array(block["_atom_site_type_symbol"])
    else:
        elements = atom_labels.copy()

    elements = np.array([el.capitalize() for el in elements])

    occupancies = (
        np.array(block["_atom_site_occupancy"], dtype=str)
        if "_atom_site_occupancy" in block
        else np.ones(len(x))
    )

    occupancies, occupancies_e = parse_numbers_with_error(occupancies)

    b_iso = read_b_iso(block, len(x))

    u_aniso = read_u_aniso(block)

    if "_symmetry_space_group_name_H-M" in block:
        spacegroup_symbol = block["_symmetry_space_group_name_H-M"]
    elif "_space_group_name_H-M_alt" in block:
        spacegroup_symbol = block["_space_group_name_H-M_alt"]
    else:
        print("_symmetry_space_group_name_H-M not in cif")
        spacegroup_symbol = "P1"

    if "_space_group_symop_operation_xyz" in block:
        symmetry_operations = np.array(block["_space_group_symop_operation_xyz"])
    elif "_symmetry_equiv_pos_as_xyz" in block:
        symmetry_operations = np.array(block["_symmetry_equiv_pos_as_xyz"])
    else:
        print("No symmetry operation in cif")
        symmetry_operations = np.array([])

    if "_chemical_name_mineral" in block:
        name = block["_chemical_name_mineral"]
    else:
        name = None

    atoms = [
        {
            "label": str(label),
            "element": str(element),
            "x": float(x[i]),
            "y": float(y[i]),
            "z": float(z[i]),
            # an atom with U has its displacement there, not in b_iso
            "b_iso": 0.0 if label in u_aniso else float(b_iso[i]),
            "occupancy": float(occupancies[i]),
            "u_aniso": u_aniso.get(str(label)),
        }
        for i, (label, element) in enumerate(zip(atom_labels, elements, strict=True))
    ]

    a, a_e = parse_numbers_with_error(block["_cell_length_a"])
    b, b_e = parse_numbers_with_error(block["_cell_length_b"])
    c, c_e = parse_numbers_with_error(block["_cell_length_c"])
    alpha, alpha_e = parse_numbers_with_error(block["_cell_angle_alpha"])
    beta, beta_e = parse_numbers_with_error(block["_cell_angle_beta"])
    gamma, gamma_e = parse_numbers_with_error(block["_cell_angle_gamma"])

    lattice = {
        "a": float(a),
        "b": float(b),
        "c": float(c),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
    }

    return spacegroup_symbol, lattice, atoms, symmetry_operations, name
