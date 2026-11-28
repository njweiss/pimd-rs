//! A mock *batched* socket client written in the test from SPEC K-8 (and K-2 for the handshake),
//! independent of the server under test. Shared by the `pimd-socket` and `pimd-cli` M13a tests
//! (`#[path]` include); it has no dependency on the M5 mock.
//!
//! Wire format (K-8): 12-byte ASCII headers, upper case, right-padded with spaces; int32 and
//! float64 little-endian, atomic units.
//! - server → client: `STATUS`; `INIT` + i32 bead + i32 len + bytes; `BATCHPOS` + h (9 f64,
//!   row-major) + h⁻¹ (9 f64) + i32 b + i32 N + b·N·3 f64 (bead-major); `GETBATCH`; `EXIT`.
//! - client → server: `READY`, `NEEDINIT`, `HAVEDATA` (answers to `STATUS`); after `GETBATCH`:
//!   `BATCHREADY` + i32 b + i32 N + b f64 energies + b·N·3 f64 forces + b·9 f64 virials + i32 len
//!   + extra bytes.
//!
//! The client answers `STATUS` with `NEEDINIT` while it wants an `INIT`, `HAVEDATA` after
//! `BATCHPOS` until `GETBATCH`, `READY` otherwise, and accepts `GETBATCH` right after `BATCHPOS`.
//! Anything else (including the K-2 single-bead `POSDATA`/`GETFORCE`) is recorded as a protocol
//! violation and the client hangs up.
#![allow(dead_code)]

use std::io::{Read, Write};
use std::net::TcpStream;
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

/// The 12-byte padded header (K-2, K-8), built here by hand.
pub fn hdr(name: &str) -> [u8; 12] {
    let mut h = [b' '; 12];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h
}

/// Where the mock connects.
#[derive(Debug, Clone)]
pub enum Endpoint {
    Unix(PathBuf),
    Tcp(String),
}

enum Conn {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Read for Conn {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Conn::Unix(s) => s.read(b),
            Conn::Tcp(s) => s.read(b),
        }
    }
}

impl Write for Conn {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        match self {
            Conn::Unix(s) => s.write(b),
            Conn::Tcp(s) => s.write(b),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Conn::Unix(s) => s.flush(),
            Conn::Tcp(s) => s.flush(),
        }
    }
}

impl Conn {
    /// Connects, retrying until the server has bound; gives up after `patience`.
    fn connect(ep: &Endpoint, patience: Duration) -> Option<Conn> {
        let t0 = Instant::now();
        loop {
            let c = match ep {
                Endpoint::Unix(p) => UnixStream::connect(p).map(Conn::Unix),
                Endpoint::Tcp(a) => TcpStream::connect(a).map(|s| {
                    s.set_nodelay(true).ok();
                    Conn::Tcp(s)
                }),
            };
            match c {
                Ok(c) => return Some(c),
                Err(_) if t0.elapsed() < patience => thread::sleep(Duration::from_millis(5)),
                Err(_) => return None,
            }
        }
    }

    fn shutdown(&self) {
        match self {
            Conn::Unix(s) => {
                s.shutdown(std::net::Shutdown::Both).ok();
            }
            Conn::Tcp(s) => {
                s.shutdown(std::net::Shutdown::Both).ok();
            }
        }
    }
}

/// One `BATCHPOS` message as received.
#[derive(Debug, Clone)]
pub struct BatchRequest {
    /// h, 9 values row-major (K-3).
    pub cell: [f64; 9],
    /// h⁻¹, 9 values row-major.
    pub inv: [f64; 9],
    /// The chunk bead count b sent.
    pub n_beads: usize,
    /// The atom count N sent.
    pub n_atoms: usize,
    /// b·N·3 positions, bead-major, bohr.
    pub positions: Vec<f64>,
    /// The bytes after the 12-byte header, exactly as received.
    pub payload: Vec<u8>,
}

impl BatchRequest {
    /// The 3N positions of local bead `b` of the chunk.
    pub fn bead(&self, b: usize) -> &[f64] {
        let n3 = 3 * self.n_atoms;
        &self.positions[b * n3..(b + 1) * n3]
    }
}

/// What the mock returns for a well-formed reply.
#[derive(Debug, Clone)]
pub struct BatchReply {
    /// b energies, Eh.
    pub energies: Vec<f64>,
    /// b·N·3 forces, bead-major, Eh/bohr.
    pub forces: Vec<f64>,
    /// b virials, 9 values row-major each, Eh.
    pub virials: Vec<[f64; 9]>,
    pub extra: Vec<u8>,
}

/// The mock's reaction to a request.
#[derive(Debug, Clone)]
pub enum BatchAction {
    /// Answer `GETBATCH` with the `BATCHREADY` of this reply (b = energies.len(),
    /// N = forces.len() / (3b)).
    Reply(BatchReply),
    /// Answer `GETBATCH` with exactly these bytes (header included), then keep serving.
    Raw(Vec<u8>),
    /// Answer `GETBATCH` with exactly these bytes, then hang up.
    RawThenClose(Vec<u8>),
    /// Stall for this long after `BATCHPOS` (no answer), then hang up.
    Hang(Duration),
}

/// When the mock asks for `INIT`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NeedInit {
    Never,
    /// Before its first `BATCHPOS`.
    Once,
    /// Before every `BATCHPOS`.
    Always,
}

/// Something the mock saw.
#[derive(Debug, Clone)]
pub enum Event {
    Status,
    Init { bead: i32, text: Vec<u8> },
    BatchPos(BatchRequest),
    GetBatch,
    Exit,
}

/// Everything one mock client saw.
#[derive(Debug, Clone, Default)]
pub struct Log {
    pub events: Vec<Event>,
    pub violations: Vec<String>,
    pub never_connected: bool,
}

impl Log {
    /// The `BATCHPOS` requests in order.
    pub fn requests(&self) -> Vec<&BatchRequest> {
        self.events
            .iter()
            .filter_map(|e| match e {
                Event::BatchPos(r) => Some(r),
                _ => None,
            })
            .collect()
    }

    pub fn got_exit(&self) -> bool {
        self.events.iter().any(|e| matches!(e, Event::Exit))
    }

    pub fn n_status(&self) -> usize {
        self.events
            .iter()
            .filter(|e| matches!(e, Event::Status))
            .count()
    }
}

pub type BatchModel = Arc<dyn Fn(&BatchRequest) -> BatchAction + Send + Sync>;

/// One mock client's behaviour.
#[derive(Clone)]
pub struct BatchSpec {
    pub model: BatchModel,
    pub needinit: NeedInit,
    /// Pseudo-random compute delay of up to this many µs after each `BATCHPOS` (seeded LCG).
    pub max_delay_us: u64,
    pub seed: u64,
}

impl BatchSpec {
    pub fn new(model: BatchModel) -> BatchSpec {
        BatchSpec {
            model,
            needinit: NeedInit::Never,
            max_delay_us: 0,
            seed: 1,
        }
    }
}

fn read_exact(c: &mut Conn, n: usize) -> Option<Vec<u8>> {
    let mut b = vec![0u8; n];
    c.read_exact(&mut b).ok().map(|()| b)
}

fn f64s(b: &[u8]) -> Vec<f64> {
    b.chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn i32_at(b: &[u8]) -> i32 {
    i32::from_le_bytes(b[..4].try_into().unwrap())
}

/// The bytes of a `BATCHREADY` message (K-8) announcing `b` beads and `n` atoms: the reply's
/// values padded with zeros or truncated to b energies, b·n·3 forces and b virials.
pub fn batchready(r: &BatchReply, b: usize, n: usize) -> Vec<u8> {
    let mut w = Vec::new();
    w.extend_from_slice(&hdr("BATCHREADY"));
    w.extend_from_slice(&(b as i32).to_le_bytes());
    w.extend_from_slice(&(n as i32).to_le_bytes());
    for k in 0..b {
        let e = r.energies.get(k).copied().unwrap_or(0.0);
        w.extend_from_slice(&e.to_le_bytes());
    }
    for k in 0..b * n * 3 {
        let f = r.forces.get(k).copied().unwrap_or(0.0);
        w.extend_from_slice(&f.to_le_bytes());
    }
    for k in 0..b {
        let v = r.virials.get(k).copied().unwrap_or([0.0; 9]);
        for x in v {
            w.extend_from_slice(&x.to_le_bytes());
        }
    }
    w.extend_from_slice(&(r.extra.len() as i32).to_le_bytes());
    w.extend_from_slice(&r.extra);
    w
}

/// The well-formed `BATCHREADY` bytes of `r`.
pub fn reply_bytes(r: &BatchReply) -> Vec<u8> {
    let b = r.energies.len();
    let n = if b == 0 { 0 } else { r.forces.len() / (3 * b) };
    batchready(r, b, n)
}

/// Serves one connection until `EXIT`, end of stream or a violation.
fn serve(mut c: Conn, spec: BatchSpec) -> Log {
    let mut log = Log::default();
    let mut want_init = spec.needinit != NeedInit::Never;
    let mut pending: Option<BatchAction> = None;
    let mut lcg = spec.seed.wrapping_mul(6364136223846793005).wrapping_add(1);
    while let Some(h) = read_exact(&mut c, 12) {
        if h == hdr("STATUS") {
            log.events.push(Event::Status);
            let reply = if pending.is_some() {
                hdr("HAVEDATA")
            } else if want_init {
                hdr("NEEDINIT")
            } else {
                hdr("READY")
            };
            if c.write_all(&reply).is_err() {
                break;
            }
        } else if h == hdr("INIT") {
            let Some(b) = read_exact(&mut c, 8) else {
                log.violations.push("INIT truncated".into());
                break;
            };
            let (bead, len) = (i32_at(&b[..4]), i32_at(&b[4..]));
            if len < 0 {
                log.violations.push(format!("INIT length {len}"));
                break;
            }
            let Some(text) = read_exact(&mut c, len as usize) else {
                log.violations.push("INIT string truncated".into());
                break;
            };
            log.events.push(Event::Init { bead, text });
            want_init = false;
        } else if h == hdr("BATCHPOS") {
            if want_init {
                log.violations
                    .push("BATCHPOS before the requested INIT".into());
                break;
            }
            if pending.is_some() {
                log.violations.push("BATCHPOS while holding data".into());
                break;
            }
            let Some(head) = read_exact(&mut c, 18 * 8 + 8) else {
                log.violations.push("BATCHPOS truncated".into());
                break;
            };
            let (b, n) = (i32_at(&head[144..]), i32_at(&head[148..]));
            if b < 1 || n < 0 {
                log.violations
                    .push(format!("BATCHPOS bead count {b}, atom count {n}"));
                break;
            }
            let (b, n) = (b as usize, n as usize);
            let Some(x) = read_exact(&mut c, b * n * 3 * 8) else {
                log.violations.push("BATCHPOS positions truncated".into());
                break;
            };
            let v = f64s(&head[..144]);
            let mut payload = head.clone();
            payload.extend_from_slice(&x);
            let req = BatchRequest {
                cell: v[..9].try_into().unwrap(),
                inv: v[9..18].try_into().unwrap(),
                n_beads: b,
                n_atoms: n,
                positions: f64s(&x),
                payload,
            };
            let action = (spec.model)(&req);
            log.events.push(Event::BatchPos(req));
            if spec.max_delay_us > 0 {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                thread::sleep(Duration::from_micros((lcg >> 33) % spec.max_delay_us));
            }
            if let BatchAction::Hang(d) = action {
                thread::sleep(d);
                c.shutdown();
                break;
            }
            pending = Some(action);
        } else if h == hdr("GETBATCH") {
            log.events.push(Event::GetBatch);
            let Some(action) = pending.take() else {
                log.violations.push("GETBATCH without data".into());
                break;
            };
            match action {
                BatchAction::Reply(r) => {
                    if c.write_all(&reply_bytes(&r)).is_err() {
                        break;
                    }
                }
                BatchAction::Raw(bytes) => {
                    if c.write_all(&bytes).is_err() {
                        break;
                    }
                }
                BatchAction::RawThenClose(bytes) => {
                    c.write_all(&bytes).ok();
                    c.flush().ok();
                    c.shutdown();
                    break;
                }
                BatchAction::Hang(_) => unreachable!(),
            }
            if spec.needinit == NeedInit::Always {
                want_init = true;
            }
        } else if h == hdr("EXIT") {
            log.events.push(Event::Exit);
            break;
        } else {
            log.violations.push(format!(
                "unexpected header {:?}",
                String::from_utf8_lossy(&h)
            ));
            break;
        }
    }
    log
}

/// Connects one client per spec to `ep`, one after the other (accept order = spec order, K-4),
/// then serves them concurrently. Returns the logs in spec order when every client has finished.
pub fn spawn_batch_clients(ep: Endpoint, specs: Vec<BatchSpec>) -> JoinHandle<Vec<Log>> {
    thread::spawn(move || {
        let mut handles = Vec::new();
        for spec in specs {
            match Conn::connect(&ep, Duration::from_secs(20)) {
                Some(c) => handles.push(Some(thread::spawn(move || serve(c, spec)))),
                None => handles.push(None),
            }
        }
        handles
            .into_iter()
            .map(|h| match h {
                Some(h) => h.join().expect("mock batch client panicked"),
                None => Log {
                    never_connected: true,
                    ..Log::default()
                },
            })
            .collect()
    })
}

/// A per-bead model `f(x) -> (energy, forces, virial)` applied to every bead of the chunk, as a
/// well-formed batched reply.
pub fn per_bead_reply(
    r: &BatchRequest,
    f: impl Fn(&[f64]) -> (f64, Vec<f64>, [f64; 9]),
) -> BatchReply {
    let mut energies = Vec::with_capacity(r.n_beads);
    let mut forces = Vec::with_capacity(r.positions.len());
    let mut virials = Vec::with_capacity(r.n_beads);
    for b in 0..r.n_beads {
        let (e, fo, w) = f(r.bead(b));
        energies.push(e);
        forces.extend(fo);
        virials.push(w);
    }
    BatchReply {
        energies,
        forces,
        virials,
        extra: Vec::new(),
    }
}

/// `per_bead_reply` as a mock model.
pub fn per_bead_model(
    f: impl Fn(&[f64]) -> (f64, Vec<f64>, [f64; 9]) + Send + Sync + 'static,
) -> BatchModel {
    Arc::new(move |r: &BatchRequest| BatchAction::Reply(per_bead_reply(r, &f)))
}
