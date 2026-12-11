"""Real and reciprocal space geometry of the unit cell: volumes, metric
tensors, reciprocal lattice vectors, and q / d-spacing of reflections."""

import numpy as np

# from numba import njit


# @njit
def unit_cell_volume(
    a: float | np.ndarray,
    b: float | np.ndarray,
    c: float | np.ndarray,
    alpha: float | np.ndarray,
    beta: float | np.ndarray,
    gamma: float | np.ndarray,
    degrees: bool = True,
) -> np.ndarray:
    """
    Compute unit cell volume for arbitrary lattice.

    Parameters
    ----------
    a, b, c : float or np.ndarray
        Lattice parameters
    alpha, beta, gamma : float or np.ndarray
        Angles (degrees by default)
    degrees : bool
        If True, convert angles from degrees to radians

    Returns
    -------
    np.ndarray
        Unit cell volume
    """
    a = np.asarray(a)
    b = np.asarray(b)
    c = np.asarray(c)

    if degrees:
        alpha = np.radians(alpha)
        beta = np.radians(beta)
        gamma = np.radians(gamma)

    cos_a = np.cos(alpha)
    cos_b = np.cos(beta)
    cos_g = np.cos(gamma)

    volume = (
        a
        * b
        * c
        * np.sqrt(1 - cos_a**2 - cos_b**2 - cos_g**2 + 2 * cos_a * cos_b * cos_g)
    )

    return volume


def lattice_to_metric(a, b, c, alpha, beta, gamma):
    alpha, beta, gamma = np.radians([alpha, beta, gamma])

    g = np.array(
        [
            [a * a, a * b * np.cos(gamma), a * c * np.cos(beta)],
            [a * b * np.cos(gamma), b * b, b * c * np.cos(alpha)],
            [a * c * np.cos(beta), b * c * np.cos(alpha), c * c],
        ]
    )

    g_star = np.linalg.inv(g)
    return g, g_star


def reciprocal_lattice_matrix(
    a: float, b: float, c: float, alpha: float, beta: float, gamma: float
) -> np.ndarray:
    a_vec = np.array([a, 0.0, 0.0])
    b_vec = np.array([b * np.cos(gamma), b * np.sin(gamma), 0.0])

    cx = c * np.cos(beta)
    cy = c * (np.cos(alpha) - np.cos(beta) * np.cos(gamma)) / np.sin(gamma)
    cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))
    c_vec = np.array([cx, cy, cz])

    volume = np.dot(a_vec, np.cross(b_vec, c_vec))

    a_star = 2 * np.pi * np.cross(b_vec, c_vec) / volume
    b_star = 2 * np.pi * np.cross(c_vec, a_vec) / volume
    c_star = 2 * np.pi * np.cross(a_vec, b_vec) / volume

    return np.vstack([a_star, b_star, c_star])


def q_vectors_from_hkl(
    hkl: np.ndarray,
    reciprocal_lattice_matrix: np.ndarray,
) -> np.ndarray:
    """Also know as G in single crystal"""

    return hkl @ reciprocal_lattice_matrix


def q_magnitude(q_vectors: np.ndarray) -> np.ndarray:
    """also known as G* in single crystal"""

    return np.linalg.norm(q_vectors, axis=1)


def d_spacing(hkl: np.ndarray, g_star: np.ndarray) -> np.ndarray:
    """calculate d spacing from reciprocal metric tensor and hkls"""

    g_hkl = np.einsum("mi,ij,nj->n", hkl, g_star, hkl, optimize=True)
    return 1.0 / np.sqrt(g_hkl)
