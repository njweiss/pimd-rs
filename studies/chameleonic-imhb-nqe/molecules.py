"""Solute definitions, analytical 3D builders, CV specifications, and Lobatto quadrature
for the chameleonic IMHB NQE study (docs/experiments/chameleonic-imhb-nqe.md).

Zero external chemistry dependencies (pure numpy): every starting conformer is constructed
from exact NeRF internal coordinates so atom indices, stereochemistry, and CV values are
deterministic and verifiable on any machine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Exact protium/deuterium and standard heavy-atom masses (amu).
MASS_H = 1.007825032
MASS_D = 2.014101778
LAMBDA_D = math.sqrt(MASS_H / MASS_D)  # 0.7073789...

ELEMENT_MASSES: dict[str, float] = {
    "H": MASS_H,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998403,
    "Cl": 35.45,
}

# 5-point Gauss-Lobatto quadrature on [0, 1], exact up to degree 7 polynomials.
# Node lambda = 0 has exact integrand f(0) = 0 (classical limit), so only the 4 positive
# nodes require simulations (including physical lambda = 1.0).
_SQRT_3_7 = math.sqrt(3.0 / 7.0)
LOBATTO_5_NODES: tuple[float, ...] = (
    0.0,
    0.5 * (1.0 - _SQRT_3_7),
    0.5,
    0.5 * (1.0 + _SQRT_3_7),
    1.0,
)
LOBATTO_5_WEIGHTS: tuple[float, ...] = (
    1.0 / 20.0,
    49.0 / 180.0,
    16.0 / 45.0,
    49.0 / 180.0,
    1.0 / 20.0,
)
LOBATTO_RUN_NODES: tuple[tuple[str, float], ...] = (
    ("l1", LOBATTO_5_NODES[1]),
    ("l2", LOBATTO_5_NODES[2]),
    ("l3", LOBATTO_5_NODES[3]),
    ("l4", LOBATTO_5_NODES[4]),
)

# 3-point Gauss-Legendre quadrature on [LAMBDA_D, 1] for the D -> H path of the exchangeable
# protons: m(lambda) = m_H / lambda^2 runs from deuterium to protium.
_HD_MID = 0.5 * (1.0 + LAMBDA_D)
_HD_HALF = 0.5 * (1.0 - LAMBDA_D)
HD_RUN_NODES: tuple[tuple[str, float], ...] = (
    ("d1", _HD_MID - _HD_HALF * math.sqrt(0.6)),
    ("d2", _HD_MID),
    ("d3", _HD_MID + _HD_HALF * math.sqrt(0.6)),
)
HD_WEIGHTS: tuple[float, ...] = (
    _HD_HALF * 5.0 / 9.0,
    _HD_HALF * 8.0 / 9.0,
    _HD_HALF * 5.0 / 9.0,
)


@dataclass(frozen=True)
class CvSpec:
    """One collective variable matching pimd-cli [[restraints]] schema."""

    name: str
    kind: str  # "distance" | "distance_diff" | "dihedral"
    atoms: tuple[int, ...]


@dataclass(frozen=True)
class BasinSpec:
    """Flat-bottom restraint keeping a mass-TI trajectory inside one conformational basin."""

    name: str
    target: float  # degrees for dihedral, angstrom for distance
    half_width: float  # degrees or angstrom
    k: float  # kcal/(mol*rad^2) or kcal/(mol*angstrom^2)


@dataclass(frozen=True)
class WallSpec:
    """Flat-bottom restraint applied to every run of a molecule."""

    cv: CvSpec
    target: float
    half_width: float
    k: float


@dataclass(frozen=True)
class MoleculeSpec:
    """Complete definition of one study solute."""

    key: str
    label: str
    symbols: tuple[str, ...]
    primary_cv: CvSpec
    monitors: tuple[CvSpec, ...]
    imhb_h_index: int
    h_indices: tuple[int, ...]
    exchangeable_h: tuple[int, ...]
    umbrella_targets: tuple[float, ...]
    umbrella_k: float
    closed_basin: BasinSpec
    open_basin: BasinSpec
    walls: tuple[WallSpec, ...] = ()

    @property
    def n_atoms(self) -> int:
        return len(self.symbols)

    def masses_amu(self, lam: float = 1.0, atoms: tuple[int, ...] | None = None) -> list[float]:
        """Per-atom masses (amu) with m_i(lambda) = m_i / lambda^2 for `atoms` (default: all)."""
        if not (0.0 < lam <= 1.0):
            raise ValueError(f"lambda must be in (0, 1], got {lam}")
        scaled = set(range(self.n_atoms)) if atoms is None else set(atoms)
        return [
            ELEMENT_MASSES[sym] / (lam * lam if i in scaled else 1.0)
            for i, sym in enumerate(self.symbols)
        ]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n <= 0.0:
        raise ValueError("zero-length vector in geometry builder")
    return v / n


def nerf_place(
    a: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    bond: float,
    angle_deg: float,
    dihedral_deg: float,
) -> np.ndarray:
    """Places atom D from (A, B, C) with |C-D|=bond, angle(B-C-D)=angle_deg,
    and IUPAC dihedral(A-B-C-D)=dihedral_deg (matching SPEC R-1).
    """
    bc = _unit(c - b)
    ab = b - a
    n = _unit(np.cross(ab, bc))
    m = np.cross(n, bc)
    theta = math.radians(angle_deg)
    phi = math.radians(dihedral_deg)
    # Direction from C to D: component along (-bc) is cos(theta); perpendicular lies in (m, n).
    # At phi = 0, D is cis to A (along +m); at phi = +90 deg, along +n (IUPAC right-handed).
    d_local = (
        -math.cos(theta) * bc
        + math.sin(theta) * (math.cos(phi) * m + math.sin(phi) * n)
    )
    return c + bond * d_local


def measure_distance(pos: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(pos[b] - pos[a]))


def measure_dihedral_deg(pos: np.ndarray, a: int, b: int, c: int, d: int) -> float:
    """IUPAC proper dihedral a-b-c-d in (-180, 180] degrees (identical to SPEC R-1)."""
    b1 = pos[b] - pos[a]
    b2 = pos[c] - pos[b]
    b3 = pos[d] - pos[c]
    m = np.cross(b1, b2)
    n = np.cross(b2, b3)
    phi = math.atan2(float(np.linalg.norm(b2)) * float(np.dot(b1, n)), float(np.dot(m, n)))
    deg = math.degrees(phi)
    if deg <= -180.0 or deg > 180.0:
        deg = 180.0
    return deg


def measure_cv(pos: np.ndarray, cv: CvSpec) -> float:
    if cv.kind == "distance":
        return measure_distance(pos, cv.atoms[0], cv.atoms[1])
    if cv.kind == "distance_diff":
        return measure_distance(pos, cv.atoms[0], cv.atoms[1]) - measure_distance(
            pos, cv.atoms[2], cv.atoms[3]
        )
    if cv.kind == "dihedral":
        return measure_dihedral_deg(pos, *cv.atoms)
    raise ValueError(f"unknown CV kind {cv.kind!r}")


def _place_methyl_h(
    anchor: np.ndarray,
    parent: np.ndarray,
    carbon: np.ndarray,
    phi0_deg: float = 60.0,
) -> list[np.ndarray]:
    return [
        nerf_place(anchor, parent, carbon, 1.09, 109.5, phi0_deg + 120.0 * k)
        for k in range(3)
    ]


def _benzene_ring() -> np.ndarray:
    """6 ring carbons in xy-plane: C1 (0) at +30 deg, C2 (1) at -30 deg, ..., C6 (5) at +90 deg."""
    r = 1.395
    angles_deg = (30.0, -30.0, -90.0, -150.0, 150.0, 90.0)
    return np.array(
        [[r * math.cos(math.radians(a)), r * math.sin(math.radians(a)), 0.0] for a in angles_deg],
        dtype=np.float64,
    )


def build_hap(phi_deg: float = 0.0) -> np.ndarray:
    """2-hydroxyacetophenone (18 atoms) at phenolic dihedral C1-C2-O-H = phi_deg."""
    ring = _benzene_ring()
    c1, c2, c3, c4, c5, c6 = ring
    o_phen = c2 + 1.36 * _unit(c2)
    h_oh = nerf_place(c1, c2, o_phen, 0.99, 108.0, phi_deg)

    c_carb = c1 + 1.48 * _unit(c1)
    o_carb = nerf_place(c2, c1, c_carb, 1.23, 121.0, 0.0)
    c_me = nerf_place(c2, c1, c_carb, 1.50, 119.0, 180.0)
    h_me = _place_methyl_h(c1, c_carb, c_me, 60.0)

    h_ring = [c + 1.085 * _unit(c) for c in (c3, c4, c5, c6)]
    coords = [c1, c2, c3, c4, c5, c6, o_phen, h_oh, c_carb, o_carb, c_me, *h_me, *h_ring]
    return np.array(coords, dtype=np.float64)


def build_fmb(phi_deg: float = 0.0) -> np.ndarray:
    """2-fluoro-N-methylbenzamide (19 atoms) at dihedral C2(F)-C1-C(=O)-N = phi_deg."""
    ring = _benzene_ring()
    c1, c2, c3, c4, c5, c6 = ring
    f_atom = c2 + 1.35 * _unit(c2)

    c_carb = c1 + 1.49 * _unit(c1)
    n_am = nerf_place(c2, c1, c_carb, 1.35, 117.0, phi_deg)
    o_carb = nerf_place(c2, c1, c_carb, 1.23, 121.0, phi_deg + 180.0)
    # Trans secondary amide: H_N trans to O_carb (points toward F when phi = 0), C_me cis to O_carb.
    h_n = nerf_place(o_carb, c_carb, n_am, 1.01, 118.0, 180.0)
    c_me = nerf_place(o_carb, c_carb, n_am, 1.45, 122.0, 0.0)
    h_me = _place_methyl_h(c_carb, n_am, c_me, 60.0)

    h_ring = [c + 1.085 * _unit(c) for c in (c3, c4, c5, c6)]
    coords = [c1, c2, c3, c4, c5, c6, f_atom, c_carb, n_am, o_carb, h_n, c_me, *h_me, *h_ring]
    return np.array(coords, dtype=np.float64)


def build_ala(phi_deg: float = -82.0, psi_deg: float = 72.0) -> np.ndarray:
    """L-alanine dipeptide Ac-Ala-NHMe (22 atoms) at Ramachandran (phi_deg, psi_deg).

    Default (-82, +72) is the closed C7_eq IMHB conformer (d(O_ac...H_N2) ~ 2.0 A).
    Extended C5 (-155, +155) has d(O_ac...H_N2) ~ 4.5 A.
    """
    c_me1 = np.array([0.0, 0.0, 0.0])
    c_ac = np.array([1.50, 0.0, 0.0])
    o_ac = np.array(
        [1.50 + 1.23 * math.cos(math.radians(59.0)), 1.23 * math.sin(math.radians(59.0)), 0.0]
    )
    n1 = np.array(
        [1.50 + 1.34 * math.cos(math.radians(-63.0)), 1.34 * math.sin(math.radians(-63.0)), 0.0]
    )

    h_n1 = nerf_place(o_ac, c_ac, n1, 1.01, 119.0, 180.0)
    ca = nerf_place(o_ac, c_ac, n1, 1.45, 121.0, 0.0)  # omega1 = 180 deg (trans)
    c_ala = nerf_place(c_ac, n1, ca, 1.52, 111.0, phi_deg)
    n2 = nerf_place(n1, ca, c_ala, 1.34, 116.0, psi_deg)
    o_ala = nerf_place(n1, ca, c_ala, 1.23, 121.0, psi_deg + 180.0)
    h_n2 = nerf_place(o_ala, c_ala, n2, 1.01, 119.0, 180.0)
    c_me2 = nerf_place(o_ala, c_ala, n2, 1.45, 121.0, 0.0)  # omega2 = 180 deg (trans)

    # L-alanine stereochemistry (CORN rule: looking down H_alpha -> CA, C_ala -> CB -> N1 is
    # counter-clockwise, i.e., CO-R-N clockwise).
    cb = nerf_place(c_ac, n1, ca, 1.53, 110.5, phi_deg - 122.0)
    h_alpha = nerf_place(c_ac, n1, ca, 1.09, 108.5, phi_deg + 122.0)

    h_me1 = _place_methyl_h(o_ac, c_ac, c_me1, 60.0)
    h_cb = _place_methyl_h(n1, ca, cb, 60.0)
    h_me2 = _place_methyl_h(c_ala, n2, c_me2, 60.0)

    coords = [
        c_me1, c_ac, o_ac, n1, h_n1, ca, c_ala, o_ala, n2, h_n2, c_me2,
        cb, h_alpha, *h_me1, *h_cb, *h_me2,
    ]
    pos = np.array(coords, dtype=np.float64)
    # Center on geometric center for tidy coordinates.
    pos -= pos.mean(axis=0)
    return pos


def build_ala_at_distance(target_d: float) -> np.ndarray:
    """Interpolates (phi, psi) along the C7_eq (-82, 72) -> C5 (-155, 155) path to match
    target d(O_ac...H_N2) as closely as possible for initial umbrella window seeding.
    """
    best_pos = None
    best_err = float("inf")
    # Smooth 1D path from compact C7_eq (-70, 55) through (-82, 72) to extended (-165, 165).
    for t in np.linspace(0.0, 1.0, 401):
        phi = -68.0 + t * (-165.0 - (-68.0))
        psi = 50.0 + t * (165.0 - 50.0)
        pos = build_ala(phi, psi)
        d = measure_distance(pos, 2, 9)
        err = abs(d - target_d)
        if err < best_err:
            best_err = err
            best_pos = pos
    assert best_pos is not None
    return best_pos


def build_conformer(mol_key: str, target: float) -> np.ndarray:
    if mol_key == "hap":
        return build_hap(target)
    if mol_key == "fmb":
        return build_fmb(target)
    if mol_key == "ala":
        return build_ala_at_distance(target)
    raise ValueError(f"unknown molecule key {mol_key!r}")


MOLECULES: dict[str, MoleculeSpec] = {
    "hap": MoleculeSpec(
        key="hap",
        label="2-hydroxyacetophenone",
        symbols=(
            "C", "C", "C", "C", "C", "C",
            "O", "H", "C", "O", "C",
            "H", "H", "H", "H", "H", "H", "H",
        ),
        primary_cv=CvSpec("oh_dihedral", "dihedral", (0, 1, 6, 7)),
        monitors=(
            CvSpec("proton_transfer", "distance_diff", (6, 7, 9, 7)),
            CvSpec("acetyl_dihedral", "dihedral", (1, 0, 8, 9)),
        ),
        imhb_h_index=7,
        h_indices=(7, 11, 12, 13, 14, 15, 16, 17),
        exchangeable_h=(7,),
        umbrella_targets=tuple(float(a) for a in range(0, 181, 15)),
        umbrella_k=40.0,
        closed_basin=BasinSpec("closed", target=0.0, half_width=40.0, k=50.0),
        open_basin=BasinSpec("open", target=180.0, half_width=40.0, k=50.0),
    ),
    "fmb": MoleculeSpec(
        key="fmb",
        label="2-fluoro-N-methylbenzamide",
        symbols=(
            "C", "C", "C", "C", "C", "C",
            "F", "C", "N", "O", "H", "C",
            "H", "H", "H", "H", "H", "H", "H",
        ),
        primary_cv=CvSpec("amide_dihedral", "dihedral", (1, 0, 7, 8)),
        monitors=(
            CvSpec("f_hn_distance", "distance", (6, 10)),
            CvSpec("amide_omega", "dihedral", (0, 7, 8, 11)),
        ),
        imhb_h_index=10,
        h_indices=(10, 12, 13, 14, 15, 16, 17, 18),
        exchangeable_h=(10,),
        umbrella_targets=tuple(float(a) for a in range(0, 181, 15)),
        umbrella_k=30.0,
        closed_basin=BasinSpec("closed", target=0.0, half_width=40.0, k=40.0),
        open_basin=BasinSpec("open", target=180.0, half_width=40.0, k=40.0),
    ),
    "ala": MoleculeSpec(
        key="ala",
        label="Ac-Ala-NHMe",
        symbols=(
            "C", "C", "O", "N", "H", "C", "C", "O", "N", "H", "C",
            "C", "H",
            "H", "H", "H", "H", "H", "H", "H", "H", "H",
        ),
        primary_cv=CvSpec("c7_distance", "distance", (2, 9)),
        monitors=(CvSpec("psi", "dihedral", (3, 5, 6, 8)),),
        imhb_h_index=9,
        h_indices=(4, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21),
        exchangeable_h=(4, 9),
        umbrella_targets=tuple(round(1.8 + 0.2 * k, 1) for k in range(20)),
        umbrella_k=20.0,
        # closed: d <= 2.5 A (zero force on [0, 2.5]); open: d > 2.5 A (zero force on [2.5, 10]).
        closed_basin=BasinSpec("closed", target=1.25, half_width=1.25, k=30.0),
        open_basin=BasinSpec("open", target=6.25, half_width=3.75, k=30.0),
        # phi in [-200, 0] deg excludes C7ax and alpha-L.
        walls=(
            WallSpec(CvSpec("phi", "dihedral", (1, 3, 5, 6)), target=-100.0, half_width=100.0, k=50.0),
        ),
    ),
}

# Starting (phi, psi) of the two seeds whose open-basin populations must agree (Ac-Ala-NHMe).
ALA_OPEN_SEEDS: dict[str, tuple[float, float]] = {"ppii": (-75.0, 145.0), "alphar": (-65.0, -42.0)}


def write_xyz(path, symbols: tuple[str, ...], pos: np.ndarray, comment: str = "") -> None:
    lines = [str(len(symbols)), comment]
    for s, (x, y, z) in zip(symbols, pos):
        lines.append(f"{s:2s} {x:16.10f} {y:16.10f} {z:16.10f}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
