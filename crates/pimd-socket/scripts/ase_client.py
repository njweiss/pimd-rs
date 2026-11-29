"""Generic ASE socket client (SPEC K-9): an i-PI (K-2) and batched (K-8, `--batch`) force client
wrapping a user-supplied ASE `Calculator` or batch callable.

    pixi run -e ref python crates/pimd-socket/scripts/ase_client.py \
        --config CONFIG.toml --address unix:/path [--batch] \
        (--calculator module:Class [--kwargs JSON] | --factory path.py:func) [--patience 120]

The species come from the engine config CONFIG.toml as for the MACE client (K-7): its `[system]`
`symbols`, or the symbols of its `positions_xyz` file (a relative path resolved against the
working directory), in atom order. The engine side is `kind = "socket"` with `n_clients = K`
(`protocol = "batch"` for `--batch`); start K clients.

`--calculator module:Class` imports `module` and builds `Class(**kwargs)` from the JSON object of
`--kwargs`. `--factory path.py:func` loads `path.py` and calls `func()`: a result with
`get_potential_energy` is an ASE `Calculator`, any other callable a batch callable
`fn(list of b ase.Atoms) -> (energies [b] eV, forces [b, N, 3] eV/Å)`. A `Calculator` is called
bead by bead (also within a `--batch` chunk); a batch callable gets one list per request (one
`Atoms` in single-bead mode, the whole chunk with `--batch`).

Every bead is a fresh `ase.Atoms` (no state between calls): positions q·BOHR_IN_ANGSTROM (Å); gas
phase (h all zeros) with a zero cell and no periodicity; an orthorhombic h with the cell
diag(L)·BOHR_IN_ANGSTROM (Å), periodic on all axes. Energies and forces are converted with the
U-2 constants below; the virial is zeros (as K-7). A bad command line, config or calculator exits
non-zero before connecting; a non-orthorhombic cell or a wrong atom count exits non-zero on that
request (the engine then reports `Backend`, K-5). The protocol loops are `serve` and
`serve_batch` of ipi_protocol.py next to this file, imported first so that the BLAS/OpenMP thread
counts are pinned to 1 before numpy or ase load.
"""

import argparse
import importlib
import importlib.util
import json
import os
import sys
import tomllib

HERE = os.path.dirname(os.path.abspath(__file__))
IPI = os.path.join(HERE, "ipi_protocol.py")

BOHR_IN_ANGSTROM = 0.529177210903  # SPEC U-2
HARTREE_IN_EV = 27.211386245988  # SPEC U-2


def load_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def config_symbols(path):
    """The atom symbols of the engine config at `path`, in atom order."""
    try:
        with open(path, "rb") as f:
            system = tomllib.load(f).get("system")
    except (OSError, tomllib.TOMLDecodeError) as e:
        sys.exit(f"ase_client: {path}: {e}")
    if not isinstance(system, dict):
        sys.exit(f"ase_client: {path}: no [system] table")
    if "symbols" in system:
        symbols = system["symbols"]
        if not isinstance(symbols, list) or not symbols:
            sys.exit(f"ase_client: {path}: [system].symbols must be a non-empty list")
        return [str(s) for s in symbols]
    if "positions_xyz" not in system:
        sys.exit(f"ase_client: {path}: [system] has neither `symbols` nor `positions_xyz`")
    xyz = system["positions_xyz"]
    try:
        with open(xyz) as f:
            lines = f.read().splitlines()
    except OSError as e:
        sys.exit(f"ase_client: {xyz}: {e}")
    try:
        n = int(lines[0].strip())
        symbols = [lines[2 + i].split()[0] for i in range(n)]
    except (IndexError, ValueError):
        sys.exit(f"ase_client: {xyz}: not an xyz file (count line, comment line, then one atom per line)")
    if n <= 0:
        sys.exit(f"ase_client: {xyz}: no atoms")
    return symbols


def split_spec(spec, flag, form):
    left, sep, right = spec.rpartition(":")
    if not sep or not left or not right:
        sys.exit(f"ase_client: {flag} {spec!r}: expected {form}")
    return left, right


def calculator_from_class(spec, kwargs_json):
    module_name, class_name = split_spec(spec, "--calculator", "module:Class")
    kwargs = {}
    if kwargs_json is not None:
        try:
            kwargs = json.loads(kwargs_json)
        except json.JSONDecodeError as e:
            sys.exit(f"ase_client: --kwargs is not JSON: {e}")
        if not isinstance(kwargs, dict):
            sys.exit("ase_client: --kwargs must be a JSON object")
    try:
        module = importlib.import_module(module_name)
    except Exception as e:
        sys.exit(f"ase_client: cannot import {module_name!r}: {e}")
    cls = getattr(module, class_name, None)
    if cls is None:
        sys.exit(f"ase_client: module {module_name!r} has no {class_name!r}")
    try:
        return cls(**kwargs)
    except Exception as e:
        sys.exit(f"ase_client: {spec}(**{kwargs}) failed: {e}")


def object_from_factory(spec):
    path, func_name = split_spec(spec, "--factory", "path.py:func")
    if not os.path.isfile(path):
        sys.exit(f"ase_client: --factory: no file {path}")
    try:
        module = load_path("ase_client_factory", path)
    except Exception as e:
        sys.exit(f"ase_client: cannot load {path}: {e}")
    func = getattr(module, func_name, None)
    if not callable(func):
        sys.exit(f"ase_client: {path} has no function {func_name!r}")
    try:
        return func()
    except Exception as e:
        sys.exit(f"ase_client: {spec}() failed: {e}")


class AseClient:
    def __init__(self, symbols, obj, source="model"):
        import ase
        import numpy as np

        self.ase, self.np = ase, np
        self.symbols = symbols
        self.n = len(symbols)
        try:
            ase.Atoms(symbols=symbols)
        except Exception as e:
            sys.exit(f"ase_client: the config's symbols are not ASE elements: {e}")
        if hasattr(obj, "get_potential_energy"):
            self.calculator, self.batch_fn = obj, None
        elif callable(obj):
            self.calculator, self.batch_fn = None, obj
        else:
            sys.exit(f"ase_client: {source} produced {type(obj).__name__}, neither an ASE "
                     "Calculator nor a batch callable")

    def cell(self, h):
        """(cell in Å, pbc) for the cell h (bohr): zeros and non-periodic in the gas phase,
        diag(L) and periodic for an orthorhombic h; anything else exits."""
        np = self.np
        if np.all(h == 0.0):
            return np.zeros((3, 3)), False
        if np.all(h - np.diag(np.diag(h)) == 0.0) and np.all(np.diag(h) > 0.0):
            return np.diag(np.diag(h)) * BOHR_IN_ANGSTROM, True
        sys.exit(f"ase_client: an orthorhombic cell (diagonal h) or zeros is required, got {h.tolist()}")

    def atoms(self, q, cell, pbc):
        return self.ase.Atoms(symbols=self.symbols, positions=q * BOHR_IN_ANGSTROM, cell=cell, pbc=pbc)

    def evaluate(self, pos, h):
        """Positions `[b, N, 3]` and h (bohr) -> energies `[b]` (Eh), forces `[b, N, 3]` (Eh/bohr)."""
        np = self.np
        b = pos.shape[0]
        if pos.shape[1] != self.n:
            sys.exit(f"ase_client: {pos.shape[1]} atoms sent, the config has {self.n}")
        cell, pbc = self.cell(h)
        beads = [self.atoms(pos[m], cell, pbc) for m in range(b)]
        if self.calculator is not None:
            e_ev, f_ev = [], []
            for atoms in beads:
                atoms.calc = self.calculator
                e_ev.append(atoms.get_potential_energy())
                f_ev.append(atoms.get_forces())
        else:
            e_ev, f_ev = self.batch_fn(beads)
        e_ev = np.asarray(e_ev, dtype=np.float64)
        f_ev = np.asarray(f_ev, dtype=np.float64)
        if e_ev.shape != (b,) or f_ev.shape != (b, self.n, 3):
            sys.exit(f"ase_client: the calculator returned energies {e_ev.shape} and forces "
                     f"{f_ev.shape} for {b} beads of {self.n} atoms")
        return e_ev / HARTREE_IN_EV, f_ev * BOHR_IN_ANGSTROM / HARTREE_IN_EV

    def compute(self, pos, h):
        """One bead (K-2): positions `[N, 3]` (bohr) -> energy (Eh), forces `[N, 3]` (Eh/bohr),
        virial (zeros)."""
        energies, forces = self.evaluate(pos[None], h)
        return energies[0], forces[0], self.np.zeros((3, 3))

    def compute_batch(self, pos, h):
        """b beads (K-8): positions `[b, N, 3]` (bohr) -> energies `[b]` (Eh), forces `[b, N, 3]`
        (Eh/bohr), virials (zeros `[b, 3, 3]`)."""
        energies, forces = self.evaluate(pos, h)
        return energies, forces, self.np.zeros((pos.shape[0], 3, 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True, help="engine config (TOML) naming the atoms")
    ap.add_argument("--address", required=True, help='"unix:/path" or "host:port"')
    ap.add_argument("--batch", action="store_true", help="batched socket protocol (K-8)")
    route = ap.add_mutually_exclusive_group(required=True)
    route.add_argument("--calculator", help="ASE calculator class, module:Class")
    route.add_argument("--factory", help="factory function, path.py:func (called with no arguments)")
    ap.add_argument("--kwargs", help="JSON object of keyword arguments for --calculator")
    ap.add_argument("--patience", type=float, default=120.0, help="seconds to retry connecting")
    a = ap.parse_args()
    if a.kwargs is not None and a.calculator is None:
        ap.error("--kwargs applies to --calculator only")
    # Importing the protocol module pins OMP/BLAS threads to 1 before numpy and ase load.
    ipi_protocol = load_path("ipi_protocol", IPI)
    symbols = config_symbols(a.config)
    if a.calculator is not None:
        obj = calculator_from_class(a.calculator, a.kwargs)
        source = "--calculator"
    else:
        obj = object_from_factory(a.factory)
        source = "--factory"
    client = AseClient(symbols, obj, source=source)
    sock = ipi_protocol.connect(a.address, a.patience)
    try:
        if a.batch:
            return ipi_protocol.serve_batch(sock, client)
        return ipi_protocol.serve(sock, client)
    finally:
        sock.close()


if __name__ == "__main__":
    sys.exit(main())
