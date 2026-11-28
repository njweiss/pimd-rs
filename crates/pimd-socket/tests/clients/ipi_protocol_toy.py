"""Toy-model client on `crates/pimd-socket/scripts/ipi_protocol.py` (MILESTONE_12 required test 5;
SPEC K-2, K-4, K-6, K-7). Locked with the tests.

    python ipi_protocol_toy.py check PROTOCOL_PY
    python ipi_protocol_toy.py serve PROTOCOL_PY ADDRESS

`check` loads the module by path in a fresh interpreter and checks what MILESTONE_12 asks of it:
the single-thread environment (OMP_NUM_THREADS, OPENBLAS_NUM_THREADS, MKL_NUM_THREADS,
OMP_MAX_ACTIVE_LEVELS = "1", OMP_STACKSIZE = "64M", the caller having unset them), HDRLEN = 12 and
the K-2 headers (upper case, right-padded with spaces to 12 bytes, written out here), and the
functions hdr, connect, recvall, serve. It prints "ok" and exits 0, or names the first failure on
stderr and exits 1.

`serve` connects with the module's `connect(address, 20.0)` and runs its `serve(sock, model)` loop
with the toy model of the Rust mock client (`tests/common/mock.rs::toy_energy_forces`): V =
sum_{i<j} 1/2 K (r_ij - R0)^2 + sum_i 1/2 KAPPA |q_i|^2, F = -grad V, the same floating-point
operations in the same order (plain Python floats are IEEE binary64), virial zeros. The cell is
ignored. Exits with serve's return value.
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


class Toy:
    def compute(self, pos, h):
        x = [float(v) for v in pos.reshape(-1)]
        e, f = toy(x)
        n = len(x) // 3
        return e, [f[3 * i : 3 * i + 3] for i in range(n)], [0.0] * 9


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
    }
    for name, value in want.items():
        if getattr(m, name, None) != value:
            return f"{name} = {getattr(m, name, None)!r}, expected {value!r}"
        if m.hdr(name.lower()) != value:
            return f"hdr({name.lower()!r}) = {m.hdr(name.lower())!r}"
    for name in ("connect", "recvall", "serve"):
        if not callable(getattr(m, name, None)):
            return f"no function {name}"
    return None


def main():
    mode, path = sys.argv[1], sys.argv[2]
    if mode == "check":
        err = check(path)
        if err:
            print(f"ipi_protocol_toy: {err}", file=sys.stderr)
            return 1
        print("ok")
        return 0
    m = load(path)
    sock = m.connect(sys.argv[3], 20.0)
    return m.serve(sock, Toy())


if __name__ == "__main__":
    sys.exit(main())
