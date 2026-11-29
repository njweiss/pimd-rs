"""Toy ASE calculators and factories for the `ase_client.py` tests (MILESTONE_13 "M13b: Required
tests" 3; SPEC K-9). Locked with the tests.

Used as `--calculator ase_toy_calcs:HarmonicProbe --kwargs '{...}'` (with this directory on
PYTHONPATH) and as `--factory <this file>:probe_calculator` / `--factory <this file>:probe_batch`.

The probe energy (eV) of an `ase.Atoms` with atomic numbers Z_i, positions x_i (Å), cell C (Å) and
periodic flags pbc is

    E = 1/2 k sum_i |x_i|^2 + a (C_00 + 2 C_11 + 3 C_22) + w (pbc_0 + 2 pbc_1 + 4 pbc_2)
        + s sum_i (i + 1) Z_i,

with forces F_i = -k x_i (eV/Å). Every term is analytic, so the Rust test computes the expectation
itself; the cell, pbc and species terms make a wrong cell conversion, a periodic gas phase, or
species out of atom order visible in the energy.

Factories (called with no arguments): `probe_calculator()` returns a `HarmonicProbe` with the
default parameters below; `probe_batch()` returns the batch callable `batch_probe` (QUESTIONS.md
Q47): a list of b `ase.Atoms` -> (energies `[b]` eV, forces `[b, N, 3]` eV/Å) with the default
parameters; when the environment variable ASE_TOY_LOG names a file it appends the line "b N" per
call.
"""

import os

import numpy as np
from ase.calculators.calculator import Calculator, all_changes

K_SPRING = 0.5  # eV/Å^2
A_CELL = 1e-3  # eV/Å
W_PBC = 0.25  # eV
S_Z = 1e-4  # eV


def probe(numbers, positions, cell, pbc, k=K_SPRING, a=A_CELL, w=W_PBC, s=S_Z):
    x = np.asarray(positions, dtype=np.float64)
    c = np.asarray(cell, dtype=np.float64)
    flags = [bool(v) for v in pbc]
    e = 0.5 * k * float(np.sum(x * x))
    e += a * (float(c[0, 0]) + 2.0 * float(c[1, 1]) + 3.0 * float(c[2, 2]))
    e += w * (flags[0] + 2 * flags[1] + 4 * flags[2])
    e += s * float(sum((i + 1) * int(z) for i, z in enumerate(numbers)))
    return e, -k * x


class HarmonicProbe(Calculator):
    implemented_properties = ["energy", "free_energy", "forces"]
    default_parameters = {"k": K_SPRING, "a": A_CELL, "w": W_PBC, "s": S_Z}

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        p = self.parameters
        e, f = probe(self.atoms.numbers, self.atoms.positions, self.atoms.cell.array,
                     self.atoms.pbc, p["k"], p["a"], p["w"], p["s"])
        self.results = {"energy": e, "free_energy": e, "forces": f}


def probe_calculator():
    return HarmonicProbe()


def batch_probe(atoms_list):
    log = os.environ.get("ASE_TOY_LOG")
    if log:
        with open(log, "a") as f:
            f.write(f"{len(atoms_list)} {len(atoms_list[0])}\n")
    energies, forces = [], []
    for atoms in atoms_list:
        e, f = probe(atoms.numbers, atoms.positions, atoms.cell.array, atoms.pbc)
        energies.append(e)
        forces.append(f)
    return np.array(energies), np.array(forces)


def probe_batch():
    return batch_probe
