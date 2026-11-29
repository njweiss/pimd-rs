"""Toy-model batched client on `crates/pimd-socket/scripts/ipi_protocol.py` (MILESTONE_13
"M13b: Required tests" 1; SPEC K-8, K-7). Locked with the tests.

    python ipi_protocol_batch_toy.py check PROTOCOL_PY
    python ipi_protocol_batch_toy.py serve PROTOCOL_PY ADDRESS [LOG]

`check` loads the module by path in a fresh interpreter and checks: the single-thread environment
of M12 (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS, OMP_MAX_ACTIVE_LEVELS = "1",
OMP_STACKSIZE = "64M", the caller having unset them), HDRLEN = 12, the nine K-2 headers and the
three K-8 headers (upper case, right-padded with spaces to 12 bytes, written out here) both as
module constants and from `hdr`, and the functions hdr, connect, recvall, serve, serve_batch. It
prints "ok" and exits 0, or names the first failure on stderr and exits 1.

`serve` connects with the module's `connect(address, 60.0)` and runs its `serve_batch(sock,
model)` loop. The model's `compute_batch(pos, h)` (QUESTIONS.md Q47) takes the chunk's positions
as a float64 numpy array `[b, N, 3]` (bohr) and the cell h as a float64 `[3, 3]` array (row-major,
zeros in the gas phase); any other type or shape exits 3. Per bead it evaluates the toy model of
the Rust mock client (`tests/common/mock.rs::toy_energy_forces`, the same floating-point
operations in the same order; Python floats are IEEE binary64) and the virial
W_m = (m + 1) x_0 - 0.5 m + h_m (m = 0 … 8 row-major, x_0 the bead's first coordinate), and returns
(energies `[b]`, forces `[b, N, 3]`, virials `[b, 3, 3]`) as float64 arrays. With LOG, each call
appends the line "b N" to that file. Exits with serve_batch's return value.
"""

import importlib.util
import math
import os
import sys

K = 0.4  # Eh/bohr^2
R0 = 1.8  # bohr
KAPPA = 1e-3  # Eh/bohr^2


def load(path):
    spec = importlib.util.spec_from_file_location("ipi_protocol", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toy(x):
    n = len(x) // 3
    e = 0.0
    f = [0.0] * (3 * n)
    for i in range(n):
        for d in range(3):
            q = x[3 * i + d]
            e += 0.5 * KAPPA * q * q
            f[3 * i + d] -= KAPPA * q
    for i in range(n):
        for j in range(i + 1, n):
            r = [x[3 * i + d] - x[3 * j + d] for d in range(3)]
            rl = math.sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2])
            dr = rl - R0
            e += 0.5 * K * dr * dr
            for d in range(3):
                g = K * dr * r[d] / rl
                f[3 * i + d] -= g
                f[3 * j + d] += g
    return e, f


class ToyBatch:
    def __init__(self, log):
        self.log = log

    def compute_batch(self, pos, h):
        import numpy as np

        if not (isinstance(pos, np.ndarray) and pos.dtype == np.float64 and pos.ndim == 3
                and pos.shape[2] == 3 and pos.shape[0] >= 1):
            print(f"ipi_protocol_batch_toy: positions {type(pos)} {getattr(pos, 'shape', None)}",
                  file=sys.stderr)
            sys.exit(3)
        if not (isinstance(h, np.ndarray) and h.dtype == np.float64 and h.shape == (3, 3)):
            print(f"ipi_protocol_batch_toy: cell {type(h)} {getattr(h, 'shape', None)}",
                  file=sys.stderr)
            sys.exit(3)
        b, n = pos.shape[0], pos.shape[1]
        if self.log:
            with open(self.log, "a") as f:
                f.write(f"{b} {n}\n")
        hf = [float(v) for v in h.reshape(-1)]
        energies, forces, virials = [], [], []
        for j in range(b):
            x = [float(v) for v in pos[j].reshape(-1)]
            e, fx = toy(x)
            energies.append(e)
            forces.append([fx[3 * i : 3 * i + 3] for i in range(n)])
            virials.append([[(3 * r + c + 1) * x[0] - 0.5 * (3 * r + c) + hf[3 * r + c]
                             for c in range(3)] for r in range(3)])
        return (np.array(energies, dtype=np.float64), np.array(forces, dtype=np.float64),
                np.array(virials, dtype=np.float64))


def check(path):
    m = load(path)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_MAX_ACTIVE_LEVELS"):
        if os.environ.get(name) != "1":
            return f"{name} = {os.environ.get(name)!r}, expected '1'"
    if os.environ.get("OMP_STACKSIZE") != "64M":
        return f"OMP_STACKSIZE = {os.environ.get('OMP_STACKSIZE')!r}, expected '64M'"
    if getattr(m, "HDRLEN", None) != 12:
        return f"HDRLEN = {getattr(m, 'HDRLEN', None)!r}"
    want = {
        "STATUS": b"STATUS      ",
        "READY": b"READY       ",
        "NEEDINIT": b"NEEDINIT    ",
        "HAVEDATA": b"HAVEDATA    ",
        "INIT": b"INIT        ",
        "POSDATA": b"POSDATA     ",
        "GETFORCE": b"GETFORCE    ",
        "FORCEREADY": b"FORCEREADY  ",
        "EXIT": b"EXIT        ",
        "BATCHPOS": b"BATCHPOS    ",
        "GETBATCH": b"GETBATCH    ",
        "BATCHREADY": b"BATCHREADY  ",
    }
    for name, value in want.items():
        if getattr(m, name, None) != value:
            return f"{name} = {getattr(m, name, None)!r}, expected {value!r}"
        if m.hdr(name.lower()) != value:
            return f"hdr({name.lower()!r}) = {m.hdr(name.lower())!r}"
    for name in ("hdr", "connect", "recvall", "serve", "serve_batch"):
        if not callable(getattr(m, name, None)):
            return f"no function {name}"
    return None


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "check":
        err = check(path)
        if err:
            print(f"ipi_protocol_batch_toy: {err}", file=sys.stderr)
            return 1
        print("ok")
        return 0
    m = load(path)
    log = sys.argv[4] if len(sys.argv) > 4 else None
    sock = m.connect(sys.argv[3], 60.0)
    return m.serve_batch(sock, ToyBatch(log))


if __name__ == "__main__":
    sys.exit(main())
