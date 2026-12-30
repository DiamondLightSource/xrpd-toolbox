"""the staged GdOHCO3 refinement and how far atoms are from it (see table4)"""

import itertools

import numpy as np
from paths import LOGS, done_record

REF = done_record(LOGS / "refine_gdohco3.least_squares.jsonl")
OPS = [
    lambda p: p,
    lambda p: np.array([0.5 - p[0], -p[1], p[2] + 0.5]),
    lambda p: np.array([-p[0], p[1] + 0.5, 0.5 - p[2]]),
    lambda p: np.array([p[0] + 0.5, 0.5 - p[1], -p[2]]),
]
cell = np.array(REF["cell"][:3])
# the cif's (single crystal, R 1.5%) atoms
CIF = [
    ["Gd1", 0.13696, 0.24456, 0.08608],
    ["C1", 0.2010, 0.2473, 0.4236],
    ["O1", 0.9560, 0.2515, 0.8624],
    ["O2", 0.2009, 0.7428, 0.0487],
    ["O3", 0.8403, 0.5128, 0.1379],
    ["O4", 0.8507, 0.9682, 0.1504],
]


def deviation(atoms, reference=None):
    """distance (A) of each atom from the reference's (the staged refinement's)"""
    out = []
    for (_, *xyz), (_, *ref) in zip(atoms, reference or REF["atoms"], strict=True):
        d = [
            np.linalg.norm(((op(np.array(xyz)) - np.array(ref) + 0.5) % 1 - 0.5) * cell)
            for op in OPS
        ]
        out.append(min(d))
    return np.array(out)


SYMMETRY = [
    (np.diag(d), t)
    for d, t in [
        ((1, 1, 1), (0, 0, 0)),
        ((-1, -1, 1), (0.5, 0, 0.5)),
        ((-1, 1, -1), (0, 0.5, 0.5)),
        ((1, -1, -1), (0.5, 0.5, 0)),
    ]
]


def shortest(atoms, a, b):
    """shortest contact (A) between atoms of elements a and b"""
    xyz = {i: np.array(p) for i, (label, *p) in enumerate(atoms)}
    el = {
        i: "".join(c for c in label if c.isalpha()).rstrip("0123456789")
        for i, (label, *_) in enumerate(atoms)
    }
    best = np.inf
    for i, j in itertools.product(xyz, xyz):
        if el[i] != a or el[j] != b:
            continue
        for (r, t), shift in itertools.product(
            SYMMETRY, itertools.product((-1, 0, 1), repeat=3)
        ):
            d = np.linalg.norm((r @ xyz[j] + t + shift - xyz[i]) * cell)
            if d > 0.05:
                best = min(best, d)
    return best
