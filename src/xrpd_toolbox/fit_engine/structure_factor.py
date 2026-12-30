"""Scattering from the atoms in the unit cell: atomic form factors,
Debye-Waller (thermal) factors and the structure factor F(hkl)."""

import re
from collections.abc import Collection, Sequence
from functools import lru_cache

import matplotlib.pyplot as plt
import numpy as np

# from numba import njit
from xrpd_toolbox.fit_engine.form_factors import X_RAY_FORM_FACTORS
from xrpd_toolbox.utils.unit_conversion import (
    q_space_to_s,
)


def _form_factor(element: str) -> list[float]:
    """Cromer-Mann coefficients of an element or ion (eg. "O2-"); for an ion
    not in the tables, eg. "C4+", the neutral atom's"""
    if element in X_RAY_FORM_FACTORS:
        return X_RAY_FORM_FACTORS[element]
    match = re.match(r"[A-Z][a-z]?", element)
    if match is None or match.group(0) not in X_RAY_FORM_FACTORS:
        raise KeyError(f"No X-ray form factor for {element!r}")
    return X_RAY_FORM_FACTORS[match.group(0)]


@lru_cache(maxsize=256)
def _form_factor_coefficients(
    elements: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Cromer-Mann a (n_atoms, 5), c (n_atoms,), b (n_atoms, 5): constants of
    the elements, so looked up once (read-only)"""
    params = np.asarray([_form_factor(el) for el in elements], dtype=float)

    if params.shape[0] != len(elements):
        raise ValueError("Element form factor parameters not found for all elements")

    a = params[:, 0:5]
    c = params[:, 5]
    b = params[:, 6:11]
    for array in (a, c, b):
        array.setflags(write=False)
    return a, c, b


def calculate_form_factor(elements: Collection[str], s: np.ndarray) -> np.ndarray:
    """Cromer-Mann form factors f(s), (s, atom): calculated once per element
    (a unit cell holds many copies of each), then given to its atoms"""
    names = [str(el) for el in elements]
    unique, element_of_atom = np.unique(names, return_inverse=True)
    a, c, b = _form_factor_coefficients(tuple(unique))

    s2 = s**2  # (s,)

    exp_term = np.exp(-s2[:, None, None] * b[None, :, :])

    ff = np.sum(a[None, :, :] * exp_term, axis=2) + c[None, :]

    return ff[:, element_of_atom]  # (s, n_atoms)


# @njit()
def calculate_debye_waller_factor(
    b_iso: np.ndarray, s: np.ndarray, hkl: np.ndarray | None = None
) -> np.ndarray:
    """exp(-B s^2) per (reflection, atom), s = sin(theta) / lambda.

    b_iso may instead be a beta tensor per atom, (n_atoms, 3, 3): then the
    factor is exp(-h^T beta h) (needs hkl), see displacement_tensors"""
    b_iso = np.asarray(b_iso, dtype=float)
    if b_iso.ndim == 3:
        if hkl is None:
            raise ValueError("Anisotropic displacement needs the hkl")
        return np.exp(-np.einsum("hi,aij,hj->ha", hkl, b_iso, hkl, optimize=True))
    return np.exp(-np.outer(s**2, b_iso))


def displacement_tensors(
    b_iso: np.ndarray, u_aniso: np.ndarray, reciprocal_lattice_matrix: np.ndarray
) -> np.ndarray:
    """beta (n_atoms, 3, 3) with exp(-h^T beta h) the Debye-Waller factor of
    B_iso and U (U11, U22, U33, U12, U13, U23 per atom, cif convention):

        beta = B G* / 4 + 2 pi^2 N U N

    G* is the reciprocal metric tensor and N = diag(a*, b*, c*).
    reciprocal_lattice_matrix has rows 2 pi a*, 2 pi b*, 2 pi c*."""
    reciprocal = np.asarray(reciprocal_lattice_matrix) / (2 * np.pi)
    metric = reciprocal @ reciprocal.T
    n = np.diag(np.linalg.norm(reciprocal, axis=1))
    u = np.asarray(u_aniso, dtype=float).reshape(-1, 6)
    i, j = SYMMETRIC_INDICES
    u_matrix = np.zeros((len(u), 3, 3))
    u_matrix[:, i, j] = u
    u_matrix[:, j, i] = u
    return np.asarray(b_iso, dtype=float)[:, None, None] * metric / 4 + (
        2 * np.pi**2 * n @ u_matrix @ n
    )


# the (row, column) of U11, U22, U33, U12, U13, U23
SYMMETRIC_INDICES = (np.array([0, 1, 2, 0, 0, 1]), np.array([0, 1, 2, 1, 2, 2]))


def calculate_structure_factor(
    hkl: np.ndarray,
    positions: np.ndarray,
    occupancy: np.ndarray,
    b_iso: np.ndarray,
    elements: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    """F(hkl) of the atoms (see sum_structure_factor)"""
    s = q_space_to_s(q)
    return sum_structure_factor(
        hkl,
        positions,
        occupancy,
        calculate_form_factor(elements, s),  # (n_hkl, n_atoms)
        calculate_debye_waller_factor(b_iso, s, hkl),  # (n_hkl, n_atoms)
    )


def sum_structure_factor(
    hkl: np.ndarray,
    positions: np.ndarray,
    occupancy: np.ndarray,
    form_factors: np.ndarray,
    debye_waller: np.ndarray,
) -> np.ndarray:
    """F(hkl) = sum over atoms of occupancy * f * DW * exp(2 pi i hkl . r),
    from each atom's form factor and Debye-Waller factor per reflection
    (n_hkl, n_atoms): they only change with the elements, B and |Q|, so can
    be kept while the atoms move"""
    phase = 2j * np.pi * (hkl @ positions.T)  # (n_hkl, n_atoms)
    return np.sum(occupancy * form_factors * debye_waller * np.exp(phase), axis=1)


def plot_form_factors(elements: Sequence[str], q_space: np.ndarray | None = None):
    if q_space is None:
        q_space = np.linspace(0.01, 25, 1000)

    scatter_vec = q_space / (4 * np.pi)

    form_factors = calculate_form_factor(elements, scatter_vec).T

    plt.figure(figsize=(16, 10))

    for element, ff in zip(elements, form_factors, strict=True):
        plt.plot(q_space, ff, label=element)
    plt.legend()
    plt.show()
