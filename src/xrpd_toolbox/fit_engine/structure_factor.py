"""Scattering from the atoms in the unit cell: atomic form factors,
Debye-Waller (thermal) factors and the structure factor F(hkl)."""

from collections.abc import Collection, Sequence

import matplotlib.pyplot as plt
import numpy as np

# from numba import njit
from xrpd_toolbox.fit_engine.form_factors import X_RAY_FORM_FACTORS
from xrpd_toolbox.utils.unit_conversion import (
    q_space_to_s,
)


def calculate_form_factor(elements: Collection[str], s: np.ndarray) -> np.ndarray:
    params = np.asarray([X_RAY_FORM_FACTORS[el] for el in elements])

    if params.shape[0] != len(elements):
        raise ValueError("Element form factor parameters not found for all elements")

    a = params[:, 0:5]  # (n_atoms, 5)
    c = params[:, 5]  # (n_atoms,)
    b = params[:, 6:11]  # (n_atoms, 5)

    s2 = s**2  # (s,)

    exp_term = np.exp(-s2[:, None, None] * b[None, :, :])

    ff = np.sum(a[None, :, :] * exp_term, axis=2) + c[None, :]

    return ff  # (n_atoms, s)


# @njit()
def calculate_debye_waller_factor(b_iso: np.ndarray, s: np.ndarray):
    """s is scattering vector in radians"""
    # (n_hkl, n_atoms)
    return np.exp(-np.outer(s**2, b_iso))


def calculate_structure_factor(
    hkl: np.ndarray,
    positions: np.ndarray,
    occupancy: np.ndarray,
    b_iso: np.ndarray,
    elements: np.ndarray,
    q: np.ndarray,
) -> np.ndarray:
    phase = 2j * np.pi * (hkl @ positions.T)  # (n_hkl, n_atoms)

    s = q_space_to_s(q)
    ff = calculate_form_factor(elements, s)  # (n_hkl, n_atoms)
    dw = calculate_debye_waller_factor(b_iso, s)  # (n_hkl, n_atoms)

    f_hkl = np.sum(
        occupancy * ff * dw * np.exp(phase),
        axis=1,
    )

    ###this is an alternate way which may be faster for larger arrays
    # f_hkl = np.einsum(
    #     "a,ha,ha,ha->h",
    #     occupancy,
    #     ff,
    #     dw,
    #     np.exp(phase),
    #     optimize=True,
    # )

    return f_hkl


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
