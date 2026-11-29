"""i-PI protocol loop for force clients of the socket backend (SPEC K-2, K-4, K-6, K-7).

Import this module (by path) and call `serve(connect(address, patience), model)`, where
`model.compute(pos, h)` takes the positions (N x 3, bohr) and the cell h (3 x 3, row-major, all
zeros in the gas phase, K-3) and returns (energy in Eh, forces N x 3 in Eh/bohr, virial 3 x 3 in
Eh). Same protocol behaviour as the M5 validation client: STATUS is answered with NEEDINIT until
INIT has been received, with HAVEDATA while a result is held, READY otherwise; POSDATA is read
and computed at once; GETFORCE is answered with FORCEREADY (energy, N, 3N forces, 9 virial,
extra-string length 0); EXIT or a closed connection ends the loop with 0.

Wire format of i-PI 3.3.1 (ipi/interfaces/sockets.py): 12-byte ASCII headers, upper case,
right-padded with spaces; int32 and float64 little-endian; atomic units, so nothing is converted.

On import the BLAS/OpenMP thread counts are pinned to 1 (and OMP_STACKSIZE defaults to 64M), so
import this module before numpy, torch or any other library that reads them: a single-threaded,
stateless client keeps the engine's results deterministic (SPEC D-3 note).
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_MAX_ACTIVE_LEVELS"):
    os.environ[_v] = "1"
os.environ.setdefault("OMP_STACKSIZE", "64M")

import socket  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HDRLEN = 12


def hdr(name):
    return name.upper().ljust(HDRLEN).encode()


STATUS, READY, NEEDINIT, HAVEDATA = hdr("status"), hdr("ready"), hdr("needinit"), hdr("havedata")
INIT, POSDATA, GETFORCE, FORCEREADY, EXIT = (
    hdr("init"),
    hdr("posdata"),
    hdr("getforce"),
    hdr("forceready"),
    hdr("exit"),
)


def connect(address, patience):
    """Connects to "unix:/path" or "host:port", retrying for `patience` seconds."""
    t0 = time.time()
    while True:
        try:
            if address.startswith("unix:"):
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(address[len("unix:"):])
            else:
                host, port = address.rsplit(":", 1)
                s = socket.create_connection((host, int(port)))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            return s
        except OSError:
            if time.time() - t0 > patience:
                raise
            time.sleep(0.02)


def recvall(s, n):
    """Exactly `n` bytes from `s`; EOFError if the connection closes first."""
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        k = s.recv_into(view[got:], n - got)
        if k == 0:
            raise EOFError
        got += k
    return bytes(buf)


def serve(sock, model):
    """Answers the server on `sock` with `model.compute` until EXIT or EOF; returns 0."""
    need_init, result = True, None
    while True:
        try:
            msg = recvall(sock, HDRLEN)
        except (EOFError, OSError):
            return 0
        if msg == STATUS:
            sock.sendall(HAVEDATA if result is not None else NEEDINIT if need_init else READY)
        elif msg == INIT:
            _bead, length = np.frombuffer(recvall(sock, 8), "<i4")
            recvall(sock, int(length))
            need_init = False
        elif msg == POSDATA:
            cells = np.frombuffer(recvall(sock, 144), "<f8")
            h = cells[:9].reshape(3, 3)
            n = int(np.frombuffer(recvall(sock, 4), "<i4")[0])
            pos = np.frombuffer(recvall(sock, 24 * n), "<f8").reshape(n, 3).copy()
            result = model.compute(pos, h)
        elif msg == GETFORCE:
            if result is None:
                sys.exit("ipi_protocol: GETFORCE without POSDATA")
            energy, forces, virial = result
            n = len(forces)
            sock.sendall(
                FORCEREADY
                + np.float64(energy).astype("<f8").tobytes()
                + np.int32(n).astype("<i4").tobytes()
                + np.ascontiguousarray(forces, dtype="<f8").tobytes()
                + np.ascontiguousarray(virial, dtype="<f8").tobytes()
                + np.int32(0).astype("<i4").tobytes()
            )
            result = None
        elif msg == EXIT:
            return 0
        else:
            sys.exit(f"ipi_protocol: unexpected header {msg!r}")


def serve_batch(sock, model):
    """Answers a batched (K-8) server on `sock` with `model.compute_batch` until EXIT or EOF."""
    raise NotImplementedError("serve_batch")
