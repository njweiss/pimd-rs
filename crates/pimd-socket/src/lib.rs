//! i-PI protocol socket backend (SPEC §9a, K-1 … K-6): `SocketPotential` acts as the i-PI
//! *server*, sends bead positions to external force-provider clients and receives their energies,
//! forces and virials. All quantities on the wire are Hartree atomic units (U-1), so the engine
//! converts nothing. The engine never starts a client or knows its model (P-1, K-1). Each client is
//! served by a persistent worker thread; `with_batch_protocol` switches to the batched protocol
//! (K-8), which sends chunks of beads per message.

use std::io::{ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::{Arc, mpsc};
use std::thread;
use std::time::{Duration, Instant};

use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, Potential, PotentialError};

/// Where the server listens: a Unix-domain socket path or a TCP `host:port`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Address {
    /// Unix-domain socket at this path (`"unix:/path"`).
    Unix(PathBuf),
    /// TCP socket, `"host:port"` as written.
    Tcp(String),
}

impl FromStr for Address {
    type Err = PotentialError;

    /// Parses `"unix:/path"` into `Address::Unix` and `"host:port"` into `Address::Tcp`.
    ///
    /// Errors: a `PotentialError` for malformed strings (empty path, missing or invalid port).
    fn from_str(s: &str) -> Result<Address, PotentialError> {
        let bad = |why: &str| PotentialError::Backend(format!("invalid address {s:?}: {why}"));
        if let Some(path) = s.strip_prefix("unix:") {
            if path.is_empty() {
                return Err(bad("empty socket path"));
            }
            return Ok(Address::Unix(PathBuf::from(path)));
        }
        let (host, port) = s
            .rsplit_once(':')
            .ok_or_else(|| bad("expected \"unix:/path\" or \"host:port\""))?;
        if host.is_empty() {
            return Err(bad("empty host"));
        }
        if !port.bytes().all(|b| b.is_ascii_digit()) || port.parse::<u16>().is_err() {
            return Err(bad("port must be an integer in 0 ..= 65535"));
        }
        Ok(Address::Tcp(s.to_string()))
    }
}

/// The i-PI message headers (K-2): 12 bytes, upper case, right-padded with spaces.
fn header(name: &str) -> [u8; 12] {
    let mut h = [b' '; 12];
    h[..name.len()].copy_from_slice(name.as_bytes());
    h
}

/// One connected client stream.
enum Stream {
    Unix(UnixStream),
    Tcp(TcpStream),
}

impl Read for Stream {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Stream::Unix(s) => s.read(b),
            Stream::Tcp(s) => s.read(b),
        }
    }
}

impl Write for Stream {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        match self {
            Stream::Unix(s) => s.write(b),
            Stream::Tcp(s) => s.write(b),
        }
    }
    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Stream::Unix(s) => s.flush(),
            Stream::Tcp(s) => s.flush(),
        }
    }
}

impl Stream {
    /// Blocking mode with `timeout` on every read and write.
    fn configure(&self, timeout: Duration) -> std::io::Result<()> {
        match self {
            Stream::Unix(s) => {
                s.set_nonblocking(false)?;
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
            Stream::Tcp(s) => {
                s.set_nonblocking(false)?;
                s.set_nodelay(true)?;
                s.set_read_timeout(Some(timeout))?;
                s.set_write_timeout(Some(timeout))
            }
        }
    }
}

/// A connected client and whether an earlier failure left its stream out of sync.
struct Client {
    stream: Stream,
    broken: bool,
}

/// Which wire protocol the server speaks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Protocol {
    /// K-2: one bead per `POSDATA`.
    Ipi,
    /// K-8: consecutive chunks of `beads_per_batch` beads (`None` = all P) per `BATCHPOS`.
    Batch(Option<usize>),
}

/// One call, shared by all workers: h and h⁻¹ (K-3), the positions `[P, N, 3]` (bohr), N, the
/// work units `(first bead, bead count)` in ascending order, the number of clients (unit m goes
/// to client m mod `stride`) and whether the units are K-8 chunks.
struct Job {
    cell_bytes: Vec<u8>,
    positions: Vec<f64>,
    n_atoms: usize,
    units: Vec<(usize, usize)>,
    stride: usize,
    batch: bool,
}

/// One unit's outcome: its beads' results, or the failing bead index and the message.
type UnitOutcome = Result<Vec<BeadResult>, (usize, String)>;

/// What a worker reports for one call: `(unit index, outcome)` in ascending unit order.
type WorkerReply = Vec<(usize, UnitOutcome)>;

enum Command {
    Evaluate(Arc<Job>, mpsc::Sender<WorkerReply>),
    Exit,
}

/// A persistent thread that owns one client's stream (K-4).
struct Worker {
    commands: mpsc::Sender<Command>,
    handle: thread::JoinHandle<()>,
}

/// An i-PI protocol server serving `n_clients` connected force clients (K-1).
pub struct SocketPotential {
    workers: Vec<Worker>,
    n_atoms: usize,
    protocol: Protocol,
    /// The Unix socket file this potential created, removed on drop (K-6).
    socket_file: Option<PathBuf>,
}

/// Describes an I/O error on the wire (timeouts and closed connections named as such).
fn io_message(e: &std::io::Error, timeout: Duration) -> String {
    match e.kind() {
        ErrorKind::WouldBlock | ErrorKind::TimedOut => format!("timed out after {timeout:?}"),
        ErrorKind::UnexpectedEof => "connection closed by the client".to_string(),
        _ => format!("I/O error: {e}"),
    }
}

/// Accepts `n_clients` connections from `accept` (non-blocking, `Ok(None)` when none is waiting)
/// until `deadline`.
fn accept_all(
    n_clients: usize,
    deadline: Instant,
    timeout: Duration,
    mut accept: impl FnMut() -> std::io::Result<Option<Stream>>,
) -> Result<Vec<Client>, PotentialError> {
    let mut clients = Vec::with_capacity(n_clients);
    while clients.len() < n_clients {
        match accept() {
            Ok(Some(stream)) => {
                stream.configure(timeout).map_err(|e| {
                    PotentialError::Backend(format!("configuring a client connection: {e}"))
                })?;
                clients.push(Client {
                    stream,
                    broken: false,
                });
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    return Err(PotentialError::Backend(format!(
                        "{} of {n_clients} clients connected within {timeout:?}",
                        clients.len()
                    )));
                }
                thread::sleep(Duration::from_millis(1));
            }
            Err(e) => {
                return Err(PotentialError::Backend(format!("accepting a client: {e}")));
            }
        }
    }
    Ok(clients)
}

/// `Ok(None)` for a would-block accept.
fn nonblocking<T>(r: std::io::Result<T>) -> std::io::Result<Option<T>> {
    match r {
        Ok(v) => Ok(Some(v)),
        Err(e) if e.kind() == ErrorKind::WouldBlock => Ok(None),
        Err(e) => Err(e),
    }
}

impl SocketPotential {
    /// Binds `address`, then waits up to `timeout` for `n_clients` clients (K-1), numbered in
    /// accept order (K-4), and starts one persistent worker thread per client. `n_atoms` is the
    /// atom count N every client must return (K-5). `timeout` also bounds every later read and
    /// write. The server speaks the i-PI protocol (K-2) until `with_batch_protocol`.
    ///
    /// Errors: `PotentialError::InvalidParameter { what: "n_clients", value: 0.0 }` if
    /// `n_clients == 0`, before anything is bound; `PotentialError::Backend` if binding fails or
    /// fewer than `n_clients` clients connect within `timeout`.
    pub fn bind_and_accept(
        address: &Address,
        n_atoms: usize,
        n_clients: usize,
        timeout: Duration,
    ) -> Result<SocketPotential, PotentialError> {
        if n_clients == 0 {
            return Err(PotentialError::InvalidParameter {
                what: "n_clients",
                value: 0.0,
            });
        }
        let deadline = Instant::now() + timeout;
        let bind_err =
            |e: std::io::Error| PotentialError::Backend(format!("binding {address:?}: {e}"));
        let (accepted, socket_file) = match address {
            Address::Unix(path) => {
                let listener = UnixListener::bind(path).map_err(bind_err)?;
                let accepted = listener
                    .set_nonblocking(true)
                    .map_err(bind_err)
                    .and_then(|()| {
                        accept_all(n_clients, deadline, timeout, || {
                            nonblocking(listener.accept()).map(|o| o.map(|(s, _)| Stream::Unix(s)))
                        })
                    });
                (accepted, Some(path.clone()))
            }
            Address::Tcp(addr) => {
                let listener = TcpListener::bind(addr.as_str()).map_err(bind_err)?;
                let accepted = listener
                    .set_nonblocking(true)
                    .map_err(bind_err)
                    .and_then(|()| {
                        accept_all(n_clients, deadline, timeout, || {
                            nonblocking(listener.accept()).map(|o| o.map(|(s, _)| Stream::Tcp(s)))
                        })
                    });
                (accepted, None)
            }
        };
        let clients = match accepted {
            Ok(clients) => clients,
            Err(e) => {
                // Our own Unix socket file, which nothing else will remove.
                if let Some(path) = &socket_file {
                    std::fs::remove_file(path).ok();
                }
                return Err(e);
            }
        };
        // From here on `Drop` stops the workers started so far and removes the socket file.
        let mut pot = SocketPotential {
            workers: Vec::with_capacity(n_clients),
            n_atoms,
            protocol: Protocol::Ipi,
            socket_file,
        };
        for (k, client) in clients.into_iter().enumerate() {
            let (commands, inbox) = mpsc::channel();
            let handle = thread::Builder::new()
                .name(format!("pimd-socket-client-{k}"))
                .spawn(move || serve(k, client, timeout, &inbox))
                .map_err(|e| {
                    PotentialError::Backend(format!("starting the worker for client {k}: {e}"))
                })?;
            pot.workers.push(Worker { commands, handle });
        }
        Ok(pot)
    }

    /// Switches this server to the batched wire protocol (K-8), sending consecutive chunks of
    /// `beads_per_batch` beads (default `None` = all P beads in one chunk).
    ///
    /// Errors: `PotentialError::InvalidParameter { what: "beads per batch", value: 0.0 }` if
    /// `beads_per_batch == Some(0)`.
    pub fn with_batch_protocol(
        mut self,
        beads_per_batch: Option<usize>,
    ) -> Result<SocketPotential, PotentialError> {
        if beads_per_batch == Some(0) {
            return Err(PotentialError::InvalidParameter {
                what: "beads per batch",
                value: 0.0,
            });
        }
        self.protocol = Protocol::Batch(beads_per_batch);
        Ok(self)
    }

    /// Configured chunk size for the batched protocol, or `None` if unchunked or in i-PI mode.
    pub fn beads_per_batch(&self) -> Option<usize> {
        match self.protocol {
            Protocol::Ipi => None,
            Protocol::Batch(c) => c,
        }
    }
}

/// One bead's reply: energy (Eh), 3N forces (Eh/bohr), virial (9, row-major, Eh).
type BeadResult = (f64, Vec<f64>, [f64; 9]);

/// Worker `k`: serves each `Evaluate` on its client, then sends `EXIT` when told to stop or
/// when the server is gone (K-6).
fn serve(k: usize, mut client: Client, timeout: Duration, inbox: &mpsc::Receiver<Command>) {
    while let Ok(Command::Evaluate(job, reply)) = inbox.recv() {
        reply.send(run_units(k, &mut client, &job, timeout)).ok();
    }
    client.stream.write_all(&header("EXIT")).ok();
}

/// Client `k` serves units k, k + stride, … in ascending order (K-4, K-8) and stops at its first
/// failure, which names the failing bead.
fn run_units(k: usize, client: &mut Client, job: &Job, timeout: Duration) -> WorkerReply {
    let mut out = Vec::new();
    for m in (k..job.units.len()).step_by(job.stride) {
        let (first, b) = job.units[m];
        if client.broken {
            out.push((
                m,
                Err((
                    first,
                    format!("client {k} is unusable after an earlier failure"),
                )),
            ));
            break;
        }
        let r = if job.batch {
            exchange_batch(&mut client.stream, job, first, b)
        } else {
            exchange(&mut client.stream, job, first)
                .map(|r| vec![r])
                .map_err(|f| (0, f))
        };
        match r {
            Ok(v) => out.push((m, Ok(v))),
            Err((local, f)) => {
                client.broken = true;
                let msg = match f {
                    Fault::Io(e) => io_message(&e, timeout),
                    Fault::Protocol(m) => m,
                };
                out.push((m, Err((first + local, format!("client {k}: {msg}")))));
                break;
            }
        }
    }
    out
}

fn read_bytes(s: &mut Stream, n: usize) -> std::io::Result<Vec<u8>> {
    let mut b = vec![0u8; n];
    s.read_exact(&mut b)?;
    Ok(b)
}

fn read_i32(s: &mut Stream) -> std::io::Result<i32> {
    let mut b = [0u8; 4];
    s.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn wire_i32(what: &str, v: usize) -> Result<i32, Fault> {
    i32::try_from(v).map_err(|_| Fault::Protocol(format!("{what} {v} exceeds wire i32")))
}

fn wire_mul(what: &str, a: usize, b: usize) -> Result<usize, Fault> {
    a.checked_mul(b)
        .ok_or_else(|| Fault::Protocol(format!("{what} size overflow")))
}

fn read_f64s(s: &mut Stream, n: usize) -> Result<Vec<f64>, Fault> {
    let nbytes = wire_mul("f64 payload", 8, n)?;
    Ok(read_bytes(s, nbytes)?
        .chunks_exact(8)
        .map(|c| {
            let mut a = [0u8; 8];
            a.copy_from_slice(c);
            f64::from_le_bytes(a)
        })
        .collect())
}

/// Wire errors of one exchange: I/O (with the timeout for the message) or protocol.
enum Fault {
    Io(std::io::Error),
    Protocol(String),
}

impl From<std::io::Error> for Fault {
    fn from(e: std::io::Error) -> Fault {
        Fault::Io(e)
    }
}

/// The 12-byte header as text, for error messages.
fn show(h: &[u8]) -> String {
    format!("{:?}", String::from_utf8_lossy(h))
}

/// `STATUS` until `READY`, answering `NEEDINIT` with `INIT` for bead `j` and an empty string,
/// once (K-2, K-4, K-8).
fn handshake(s: &mut Stream, j: usize) -> Result<(), Fault> {
    let mut sent_init = false;
    loop {
        s.write_all(&header("STATUS"))?;
        let h = read_bytes(s, 12)?;
        if h == header("READY") {
            return Ok(());
        } else if h == header("NEEDINIT") && !sent_init {
            let j_wire = wire_i32("bead index", j)?;
            let mut w = header("INIT").to_vec();
            w.extend_from_slice(&j_wire.to_le_bytes());
            w.extend_from_slice(&0i32.to_le_bytes());
            s.write_all(&w)?;
            sent_init = true;
        } else {
            return Err(Fault::Protocol(format!(
                "unexpected reply {} to STATUS",
                show(&h)
            )));
        }
    }
}

/// Reads the extra-string length and discards that many bytes (K-2, K-8).
fn discard_extra(s: &mut Stream) -> Result<(), Fault> {
    let len = read_i32(s)?;
    if len < 0 {
        return Err(Fault::Protocol(format!(
            "negative extra-string length {len}"
        )));
    }
    // Q21: discard the extra string in bounded chunks instead of allocating `len` bytes.
    let len = len as u64;
    if std::io::copy(&mut (&mut *s).take(len), &mut std::io::sink())? != len {
        return Err(Fault::Io(ErrorKind::UnexpectedEof.into()));
    }
    Ok(())
}

/// `Protocol` fault for the first non-finite value of one bead (energy, forces, virial).
fn check_finite(energy: f64, forces: &[f64], virial: &[f64]) -> Result<(), Fault> {
    if !energy.is_finite() {
        return Err(Fault::Protocol(format!("non-finite energy {energy}")));
    }
    if forces.iter().any(|f| !f.is_finite()) {
        return Err(Fault::Protocol("non-finite force".to_string()));
    }
    if virial.iter().any(|v| !v.is_finite()) {
        return Err(Fault::Protocol("non-finite virial".to_string()));
    }
    Ok(())
}

fn virial_array(v: &[f64]) -> [f64; 9] {
    let mut vir = [0.0; 9];
    vir.copy_from_slice(v);
    vir
}

/// One bead on one client (K-2, K-4): handshake, then `POSDATA` + `GETFORCE`, then the
/// `FORCEREADY` reply.
fn exchange(s: &mut Stream, job: &Job, j: usize) -> Result<BeadResult, Fault> {
    let n = job.n_atoms;
    let n_wire = wire_i32("atom count", n)?;
    let n3 = wire_mul("atom coordinates", 3, n)?;
    let pos_bytes = wire_mul("POSDATA payload", 8, n3)?;
    let cap = pos_bytes
        .checked_add(12 + job.cell_bytes.len() + 4 + 12)
        .ok_or_else(|| Fault::Protocol("POSDATA size overflow".to_string()))?;
    handshake(s, j)?;
    let mut w = Vec::with_capacity(cap);
    w.extend_from_slice(&header("POSDATA"));
    w.extend_from_slice(&job.cell_bytes);
    w.extend_from_slice(&n_wire.to_le_bytes());
    for x in &job.positions[j * n3..(j + 1) * n3] {
        w.extend_from_slice(&x.to_le_bytes());
    }
    w.extend_from_slice(&header("GETFORCE"));
    s.write_all(&w)?;
    let h = read_bytes(s, 12)?;
    if h != header("FORCEREADY") {
        return Err(Fault::Protocol(format!(
            "unexpected reply {} to GETFORCE",
            show(&h)
        )));
    }
    let energy = read_f64s(s, 1)?[0];
    let got = read_i32(s)?;
    if got < 0 || got as usize != n {
        return Err(Fault::Protocol(format!(
            "client returned {got} atoms, expected {n}"
        )));
    }
    let forces = read_f64s(s, n3)?;
    let virial = read_f64s(s, 9)?;
    discard_extra(s)?;
    check_finite(energy, &forces, &virial)?;
    Ok((energy, forces, virial_array(&virial)))
}

/// The `BATCHREADY` reply to a chunk of `b` beads: energies, forces and virials (K-8).
type BatchReply = (Vec<f64>, Vec<f64>, Vec<f64>);

/// The framing part of one chunk (K-8): handshake with the chunk's first bead, `BATCHPOS` +
/// `GETBATCH`, then the `BATCHREADY` reply with b and N checked and the extra string discarded.
fn batch_round_trip(
    s: &mut Stream,
    job: &Job,
    first: usize,
    b: usize,
) -> Result<BatchReply, Fault> {
    let n = job.n_atoms;
    let b_wire = wire_i32("bead count", b)?;
    let n_wire = wire_i32("atom count", n)?;
    let n3 = wire_mul("atom coordinates", 3, n)?;
    let bn3 = wire_mul("batch coordinates", b, n3)?;
    let b9 = wire_mul("batch virials", b, 9)?;
    let pos_bytes = wire_mul("BATCHPOS payload", 8, bn3)?;
    let cap = pos_bytes
        .checked_add(12 + job.cell_bytes.len() + 8 + 12)
        .ok_or_else(|| Fault::Protocol("BATCHPOS size overflow".to_string()))?;
    handshake(s, first)?;
    let mut w = Vec::with_capacity(cap);
    w.extend_from_slice(&header("BATCHPOS"));
    w.extend_from_slice(&job.cell_bytes);
    w.extend_from_slice(&b_wire.to_le_bytes());
    w.extend_from_slice(&n_wire.to_le_bytes());
    for x in &job.positions[first * n3..(first + b) * n3] {
        w.extend_from_slice(&x.to_le_bytes());
    }
    w.extend_from_slice(&header("GETBATCH"));
    s.write_all(&w)?;
    let h = read_bytes(s, 12)?;
    if h != header("BATCHREADY") {
        return Err(Fault::Protocol(format!(
            "unexpected reply {} to GETBATCH",
            show(&h)
        )));
    }
    let got_b = read_i32(s)?;
    if got_b < 0 || got_b as usize != b {
        return Err(Fault::Protocol(format!(
            "client returned {got_b} beads, expected {b}"
        )));
    }
    let got_n = read_i32(s)?;
    if got_n < 0 || got_n as usize != n {
        return Err(Fault::Protocol(format!(
            "client returned {got_n} atoms, expected {n}"
        )));
    }
    let energies = read_f64s(s, b)?;
    let forces = read_f64s(s, bn3)?;
    let virials = read_f64s(s, b9)?;
    discard_extra(s)?;
    Ok((energies, forces, virials))
}

/// One chunk `(first, b)` on one client (K-8). Framing and I/O faults are at local bead 0;
/// non-finite values at the lowest bad local bead, checked bead by bead.
fn exchange_batch(
    s: &mut Stream,
    job: &Job,
    first: usize,
    b: usize,
) -> Result<Vec<BeadResult>, (usize, Fault)> {
    let (energies, forces, virials) = batch_round_trip(s, job, first, b).map_err(|f| (0, f))?;
    let n3 = 3 * job.n_atoms;
    (0..b)
        .map(|local| {
            let f = &forces[local * n3..(local + 1) * n3];
            let v = &virials[local * 9..(local + 1) * 9];
            check_finite(energies[local], f, v).map_err(|e| (local, e))?;
            Ok((energies[local], f.to_vec(), virial_array(v)))
        })
        .collect()
}

impl Potential for SocketPotential {
    /// Sends the beads (positions `[P, N, 3]`, bohr) in work units: one bead per unit with the
    /// i-PI protocol (K-4), consecutive chunks of `beads_per_batch` beads with the batched one
    /// (K-8). Unit m goes to client m mod n_clients, units in ascending order per client, clients
    /// concurrently; cell as in K-3. Returns energies (Eh) and forces (Eh/bohr) stored by bead
    /// index; `virial` is the client's for P = 1, else `None` (K-6). P = 0 contacts no client.
    ///
    /// Errors: `ShapeMismatch` if `positions.n_atoms()` differs from N (P-1); `Unsupported` for
    /// `subset = Some` (P-4); `Backend` for protocol failures, the lowest failing bead's (K-5,
    /// K-8).
    fn evaluate(
        &mut self,
        positions: &Beads,
        cell: Option<&Cell>,
        subset: Option<&[usize]>,
    ) -> Result<Evaluation, PotentialError> {
        if subset.is_some() {
            return Err(PotentialError::Unsupported);
        }
        if positions.n_atoms() != self.n_atoms {
            return Err(PotentialError::ShapeMismatch {
                expected: self.n_atoms,
                actual: positions.n_atoms(),
            });
        }
        let (p, n) = (positions.n_beads(), self.n_atoms);
        // K-3: h = diag(L), h⁻¹ = diag(1/L), row-major; all zeros in the gas phase.
        let mut h = [0.0f64; 9];
        let mut hi = [0.0f64; 9];
        if let Some(c) = cell {
            for (d, l) in c.lengths().into_iter().enumerate() {
                h[4 * d] = l;
                hi[4 * d] = 1.0 / l;
            }
        }
        let cell_bytes: Vec<u8> = h.iter().chain(&hi).flat_map(|v| v.to_le_bytes()).collect();
        let (units, batch): (Vec<(usize, usize)>, bool) = match self.protocol {
            Protocol::Ipi => ((0..p).map(|j| (j, 1)).collect(), false),
            Protocol::Batch(c) => {
                let c = c.unwrap_or(p).min(p).max(1);
                (
                    (0..p)
                        .step_by(c)
                        .map(|first| (first, c.min(p - first)))
                        .collect(),
                    true,
                )
            }
        };
        let stride = self.workers.len();
        let job = Arc::new(Job {
            cell_bytes,
            positions: positions.as_slice().to_vec(),
            n_atoms: n,
            units,
            stride,
            batch,
        });
        let (reply, replies) = mpsc::channel();
        for w in self.workers.iter().take(job.units.len()) {
            // A stopped worker drops the command; its units are then reported below.
            w.commands
                .send(Command::Evaluate(Arc::clone(&job), reply.clone()))
                .ok();
        }
        drop(reply);
        let mut outcomes: Vec<Option<UnitOutcome>> = job.units.iter().map(|_| None).collect();
        for (m, o) in replies.into_iter().flatten() {
            outcomes[m] = Some(o);
        }
        let mut energies = Vec::with_capacity(p);
        let mut forces = Vec::with_capacity(p * n * 3);
        let mut virial = None;
        // K-5, K-8: units cover consecutive beads in ascending order, so the first failing unit
        // holds the lowest failing bead.
        for (m, o) in outcomes.into_iter().enumerate() {
            match o {
                Some(Ok(beads)) => {
                    for (e, f, w) in beads {
                        energies.push(e);
                        forces.extend_from_slice(&f);
                        if p == 1 {
                            virial =
                                Some([[w[0], w[1], w[2]], [w[3], w[4], w[5]], [w[6], w[7], w[8]]]);
                        }
                    }
                }
                Some(Err((j, msg))) => {
                    return Err(PotentialError::Backend(format!("bead {j}: {msg}")));
                }
                // Every unit is either served or after a failed one on its client (whose lower
                // failure has already returned), unless the client's worker thread stopped.
                None => {
                    let (first, _) = job.units[m];
                    return Err(PotentialError::Backend(format!(
                        "bead {first}: client {} did not answer (worker stopped)",
                        m % stride
                    )));
                }
            }
        }
        let forces = Beads::from_vec(p, n, forces)
            .map_err(|e| PotentialError::Backend(format!("assembling forces: {e}")))?;
        Ok(Evaluation {
            energies,
            forces,
            virial,
        })
    }
}

impl Drop for SocketPotential {
    /// Stops every worker, which sends `EXIT` to its client, idle or not; joins them; removes
    /// the Unix socket file this potential created (K-6).
    fn drop(&mut self) {
        for w in &self.workers {
            w.commands.send(Command::Exit).ok();
        }
        for w in self.workers.drain(..) {
            w.handle.join().ok();
        }
        if let Some(path) = &self.socket_file {
            std::fs::remove_file(path).ok();
        }
    }
}
