//! A one-client socket server written in the test from SPEC K-2 (i-PI) and K-8 (batched),
//! independent of `SocketPotential`, for requests the engine never sends (a non-diagonal h, an
//! atom count other than N, single-bead headers to a batched client) and for byte-level checks
//! of a client's replies (MILESTONE_13 "M13b: Required tests"). Shared by the `pimd-socket` and
//! `pimd-cli` M13b tests (`#[path]` include); std only.
//!
//! Wire format: 12-byte ASCII headers, upper case, right-padded with spaces; int32 and float64
//! little-endian; atomic units.
//! - K-2: `STATUS` → `READY` | `NEEDINIT` | `HAVEDATA`; `INIT` + i32 bead + i32 len + bytes;
//!   `POSDATA` + h (9 f64, row-major) + h⁻¹ (9) + i32 N + 3N f64; `GETFORCE` → `FORCEREADY` + f64
//!   energy + i32 N + 3N f64 forces + 9 f64 virial + i32 len + bytes.
//! - K-8: `BATCHPOS` + h (9) + h⁻¹ (9) + i32 b + i32 N + b·N·3 f64 (bead-major); `GETBATCH` →
//!   `BATCHREADY` + i32 b + i32 N + b f64 energies + b·N·3 f64 forces + b·9 f64 virials + i32 len
//!   + bytes.
#![allow(dead_code)]

use std::io::{ErrorKind, Read, Write};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::Path;
use std::process::Child;
use std::time::{Duration, Instant};

/// The 12-byte padded header, built here by hand.
pub fn header(name: &str) -> [u8; 12] {
    let mut h = [b' '; 12];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h
}

/// Little-endian bytes of `v`, concatenated.
pub fn f64_bytes(v: &[f64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Largest b or N accepted from a client before allocating (a wrong count is an error, not an
/// allocation).
const MAX_COUNT: i32 = 1 << 20;

/// A `FORCEREADY` reply (K-2).
#[derive(Debug, Clone, PartialEq)]
pub struct IpiReply {
    pub energy: f64,
    pub n: usize,
    pub forces: Vec<f64>,
    pub virial: Vec<f64>,
    pub extra: Vec<u8>,
}

/// A `BATCHREADY` reply (K-8), arrays flat and bead-major.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchReply {
    pub b: usize,
    pub n: usize,
    pub energies: Vec<f64>,
    pub forces: Vec<f64>,
    pub virials: Vec<f64>,
    pub extra: Vec<u8>,
}

/// The server end of one client connection, read and write timeouts set.
pub struct RawServer {
    pub stream: UnixStream,
}

impl RawServer {
    /// Binds `sock`, then waits up to `timeout` for one client; panics (with the client's stderr
    /// from `log`) if `child` exits first or nothing connects.
    pub fn accept(sock: &Path, child: &mut Child, log: &Path, timeout: Duration) -> RawServer {
        let listener = UnixListener::bind(sock).unwrap();
        listener.set_nonblocking(true).unwrap();
        let end = Instant::now() + timeout;
        let stderr = || std::fs::read_to_string(log).unwrap_or_default();
        loop {
            match listener.accept() {
                Ok((stream, _)) => {
                    stream.set_nonblocking(false).unwrap();
                    stream.set_read_timeout(Some(timeout)).unwrap();
                    stream.set_write_timeout(Some(timeout)).unwrap();
                    return RawServer { stream };
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    if let Ok(Some(st)) = child.try_wait() {
                        panic!("client exited ({st}) before connecting:\n{}", stderr());
                    }
                    assert!(
                        Instant::now() < end,
                        "client did not connect; stderr:\n{}",
                        stderr()
                    );
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("accept: {e}"),
            }
        }
    }

    pub fn write(&mut self, b: &[u8]) -> Result<(), String> {
        self.stream
            .write_all(b)
            .map_err(|e| format!("write: {:?}: {e}", e.kind()))
    }

    pub fn read_exact(&mut self, n: usize) -> Result<Vec<u8>, String> {
        let mut b = vec![0u8; n];
        self.stream
            .read_exact(&mut b)
            .map_err(|e| format!("read: {:?}: {e}", e.kind()))?;
        Ok(b)
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        Ok(i32::from_le_bytes(self.read_exact(4)?.try_into().unwrap()))
    }

    fn read_count(&mut self, what: &str) -> Result<usize, String> {
        let v = self.read_i32()?;
        if !(0..=MAX_COUNT).contains(&v) {
            return Err(format!("{what} = {v} in the reply"));
        }
        Ok(v as usize)
    }

    fn read_f64s(&mut self, n: usize) -> Result<Vec<f64>, String> {
        Ok(f64s(&self.read_exact(8 * n)?))
    }

    /// Sends `STATUS` and returns the 12-byte answer.
    pub fn status(&mut self) -> Result<[u8; 12], String> {
        self.write(&header("STATUS"))?;
        Ok(self.read_exact(12)?.try_into().unwrap())
    }

    /// Sends `INIT` with `bead` and an empty string (K-4, K-8).
    pub fn send_init(&mut self, bead: i32) -> Result<(), String> {
        let mut w = header("INIT").to_vec();
        w.extend_from_slice(&bead.to_le_bytes());
        w.extend_from_slice(&0i32.to_le_bytes());
        self.write(&w)
    }

    /// `STATUS` until `READY`, answering one `NEEDINIT` with `INIT(0, "")`.
    pub fn ready(&mut self) -> Result<(), String> {
        let mut sent_init = false;
        loop {
            let r = self.status()?;
            if r == header("READY") {
                return Ok(());
            } else if r == header("NEEDINIT") && !sent_init {
                self.send_init(0)?;
                sent_init = true;
            } else {
                return Err(format!("reply {:?} to STATUS", String::from_utf8_lossy(&r)));
            }
        }
    }

    /// `POSDATA` with `h`, `hinv` (row-major, bohr) and `pos` (`[n, 3]` flat, bohr).
    pub fn posdata_bytes(h: &[f64; 9], hinv: &[f64; 9], pos: &[f64]) -> Vec<u8> {
        let mut w = header("POSDATA").to_vec();
        w.extend(f64_bytes(h));
        w.extend(f64_bytes(hinv));
        w.extend_from_slice(&((pos.len() / 3) as i32).to_le_bytes());
        w.extend(f64_bytes(pos));
        w
    }

    /// `BATCHPOS` with `h`, `hinv`, the stated `b` and `n`, and `pos` (`[b, n, 3]` flat, bohr).
    pub fn batchpos_bytes(h: &[f64; 9], hinv: &[f64; 9], b: i32, n: i32, pos: &[f64]) -> Vec<u8> {
        let mut w = header("BATCHPOS").to_vec();
        w.extend(f64_bytes(h));
        w.extend(f64_bytes(hinv));
        w.extend_from_slice(&b.to_le_bytes());
        w.extend_from_slice(&n.to_le_bytes());
        w.extend(f64_bytes(pos));
        w
    }

    /// Reads `FORCEREADY` and its body.
    pub fn read_forceready(&mut self) -> Result<IpiReply, String> {
        let r = self.read_exact(12)?;
        if r != header("FORCEREADY") {
            return Err(format!(
                "reply {:?} to GETFORCE",
                String::from_utf8_lossy(&r)
            ));
        }
        let energy = self.read_f64s(1)?[0];
        let n = self.read_count("N")?;
        let forces = self.read_f64s(3 * n)?;
        let virial = self.read_f64s(9)?;
        let len = self.read_count("extra length")?;
        let extra = self.read_exact(len)?;
        Ok(IpiReply {
            energy,
            n,
            forces,
            virial,
            extra,
        })
    }

    /// Reads `BATCHREADY` and its body.
    pub fn read_batchready(&mut self) -> Result<BatchReply, String> {
        let r = self.read_exact(12)?;
        if r != header("BATCHREADY") {
            return Err(format!(
                "reply {:?} to GETBATCH",
                String::from_utf8_lossy(&r)
            ));
        }
        let b = self.read_count("b")?;
        let n = self.read_count("N")?;
        let energies = self.read_f64s(b)?;
        let forces = self.read_f64s(3 * b * n)?;
        let virials = self.read_f64s(9 * b)?;
        let len = self.read_count("extra length")?;
        let extra = self.read_exact(len)?;
        Ok(BatchReply {
            b,
            n,
            energies,
            forces,
            virials,
            extra,
        })
    }

    /// One K-2 request: `ready`, `POSDATA` + `GETFORCE` (sent together, as i-PI), the reply. A
    /// client that already closed the connection is an `Err` (write or read).
    pub fn ipi_request(
        &mut self,
        h: &[f64; 9],
        hinv: &[f64; 9],
        pos: &[f64],
    ) -> Result<IpiReply, String> {
        self.ready()?;
        let mut w = Self::posdata_bytes(h, hinv, pos);
        w.extend_from_slice(&header("GETFORCE"));
        self.write(&w)?;
        self.read_forceready()
    }

    /// One K-8 request: `ready`, `BATCHPOS` (stated `b`, `n`) + `GETBATCH`, the reply.
    pub fn batch_request(
        &mut self,
        h: &[f64; 9],
        hinv: &[f64; 9],
        b: i32,
        n: i32,
        pos: &[f64],
    ) -> Result<BatchReply, String> {
        self.ready()?;
        let mut w = Self::batchpos_bytes(h, hinv, b, n, pos);
        w.extend_from_slice(&header("GETBATCH"));
        self.write(&w)?;
        self.read_batchready()
    }
}

/// h = diag(l) and h⁻¹ = diag(1/l), row-major (K-3).
pub fn diag_cell(l: [f64; 3]) -> ([f64; 9], [f64; 9]) {
    let mut h = [0.0; 9];
    let mut hinv = [0.0; 9];
    for a in 0..3 {
        h[4 * a] = l[a];
        hinv[4 * a] = 1.0 / l[a];
    }
    (h, hinv)
}

/// An upper-triangular h with h_xy = `xy` (otherwise diag(l)) and its inverse, row-major: a
/// non-orthorhombic cell (K-7, K-9 refuse it).
pub fn skewed_cell(l: [f64; 3], xy: f64) -> ([f64; 9], [f64; 9]) {
    let h = [l[0], xy, 0.0, 0.0, l[1], 0.0, 0.0, 0.0, l[2]];
    let hinv = [
        1.0 / l[0],
        -xy / (l[0] * l[1]),
        0.0,
        0.0,
        1.0 / l[1],
        0.0,
        0.0,
        0.0,
        1.0 / l[2],
    ];
    (h, hinv)
}
