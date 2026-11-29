//! The generic ASE socket client `crates/pimd-socket/scripts/ase_client.py` (MILESTONE_13 "M13b:
//! Required tests" 3, integration part; SPEC K-9, K-8, K-2, K-3, K-6, K-7, U-2, D-3). Feature
//! `long-validation`; needs a Python with numpy and ase (`script_common`: `PIMD_REF_PYTHON`, else
//! the pixi `ref` environment).
//!
//! Calculators: ase's own `ase.calculators.lj:LennardJones` (shifted at r_c, as P-3 with
//! `shift = true`) through `--calculator … --kwargs`, against the in-process `LennardJones`; and
//! the analytic probe of `tests/clients/ase_toy_calcs.py` (harmonic + cell, pbc and species terms,
//! formula there) through `--calculator ase_toy_calcs:HarmonicProbe --kwargs`, `--factory
//! ase_toy_calcs.py:probe_calculator` (returns an ASE `Calculator`) and `--factory
//! ase_toy_calcs.py:probe_batch` (returns a batch callable, QUESTIONS.md Q47), against its formula
//! evaluated here. Each in single-bead mode (K-2, `serve`) and `--batch` (K-8, `serve_batch`,
//! P = 5, c = 2, K = 2: chunks (0, 2) and (4, 1) on client 0, (2, 2) on client 1).
//!
//! Tolerance 1e-12 relative (brief): per bead |ΔE| ≤ 1e-12 |E| and max|ΔF| ≤ 1e-12 max|F|. The
//! client converts bohr → Å, eV → Eh and eV/Å → Eh/bohr with the U-2 constants; the LJ
//! parameters are converted here with the same constants, so both sides differ by the rounding of
//! a few multiplications and the pair summation order (≈ 1e-15 relative). A CODATA 2014 constant
//! (ase.units: Hartree −8.3e-9, bohr −4.4e-10 relative), forces left in eV/Å (factor 1/B ≈ 1.9),
//! a periodic gas phase (probe term 7w) or a wrong cell (probe term a·(L_x + 2L_y + 3L_z) in Å)
//! are far outside.
//!
//! System (written here): 8 atoms of five elements (He … Xe; the probe's species term sees their
//! order) on the corners of a cube of edge 7 bohr; gas phase: centred on the origin; box
//! 34 × 36 × 38 bohr (r_c = 16 bohr < L_min/2 = 17 bohr, C-4): the cube straddles the box corner,
//! so every pair interacts only through a periodic image along each axis it crosses, and two atoms
//! are shifted by whole box lengths (unwrapped positions). Beads: a uniform ±0.3 bohr displacement
//! per component (SplitMix64, seeded).
#![cfg(feature = "long-validation")]

mod script_common;

use std::ffi::OsString;
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use pimd_core::units::{BOHR_IN_ANGSTROM, HARTREE_IN_EV};
use pimd_core::{Beads, Cell};
use pimd_potentials::{Evaluation, LennardJones, LjParams, Potential};
use pimd_socket::{Address, SocketPotential};
use script_common::raw_server::{RawServer, diag_cell, skewed_cell};
use script_common::{ClientProc, START, bits_eq, script, spawn, test_client};

const SYMBOLS: [&str; 8] = ["Ar", "Ne", "Ar", "Kr", "Ar", "Xe", "He", "Ar"];
const N: usize = SYMBOLS.len();
/// Box lengths, bohr.
const BOX: [f64; 3] = [34.0, 36.0, 38.0];
/// Cube edge, bohr.
const EDGE: f64 = 7.0;
/// Per-component bead displacement amplitude, bohr.
const SPREAD: f64 = 0.3;
const P: usize = 5;
const C: usize = 2;
const RTOL: f64 = 1e-12;

fn atomic_number(s: &str) -> u32 {
    match s {
        "He" => 2,
        "Ne" => 10,
        "Ar" => 18,
        "Kr" => 36,
        "Xe" => 54,
        other => panic!("no Z for {other}"),
    }
}

/// LJ parameters (argon-like, atomic units), shifted at r_c as ase's `LennardJones` (P-3).
fn lj_params() -> LjParams {
    LjParams {
        epsilon: 3.8e-4,
        sigma: 6.4,
        cutoff: 16.0,
        skin: 0.0,
        shift: true,
    }
}

/// `--kwargs` for ase's `LennardJones`: ε in eV, σ and r_c in Å (U-2 constants), no smoothing.
fn lj_kwargs() -> String {
    let p = lj_params();
    format!(
        r#"{{"epsilon": {:?}, "sigma": {:?}, "rc": {:?}, "smooth": false}}"#,
        p.epsilon * HARTREE_IN_EV,
        p.sigma * BOHR_IN_ANGSTROM,
        p.cutoff * BOHR_IN_ANGSTROM
    )
}

/// Parameters of the probe of `ase_toy_calcs.py` (k eV/Å², a eV/Å, w eV, s eV).
#[derive(Clone, Copy, Debug)]
struct Probe {
    k: f64,
    a: f64,
    w: f64,
    s: f64,
}

/// `ase_toy_calcs.py` defaults (K_SPRING, A_CELL, W_PBC, S_Z): used by both factories.
const PROBE_DEFAULT: Probe = Probe {
    k: 0.5,
    a: 1e-3,
    w: 0.25,
    s: 1e-4,
};

/// Given through `--kwargs` (all different from the defaults, so dropped kwargs show).
const PROBE_KWARGS: Probe = Probe {
    k: 0.75,
    a: 2e-3,
    w: 0.5,
    s: 3e-4,
};

impl Probe {
    fn json(&self) -> String {
        format!(
            r#"{{"k": {:?}, "a": {:?}, "w": {:?}, "s": {:?}}}"#,
            self.k, self.a, self.w, self.s
        )
    }

    /// The probe formula of `ase_toy_calcs.py` with x = q·B (Å), C = diag(L)·B or zeros (Å),
    /// pbc all true with a cell and all false without; energies in Eh, forces −k x (eV/Å) ·
    /// B / H in Eh/bohr, `[P, N, 3]` flat.
    fn expected(&self, q: &Beads, cell: Option<&Cell>) -> (Vec<f64>, Vec<f64>) {
        let b = BOHR_IN_ANGSTROM;
        let l = cell.map_or([0.0; 3], |c| c.lengths());
        let cell_term = self.a * (l[0] * b + 2.0 * l[1] * b + 3.0 * l[2] * b);
        let pbc_term = if cell.is_some() { 7.0 * self.w } else { 0.0 };
        let z_term = self.s
            * SYMBOLS
                .iter()
                .enumerate()
                .map(|(i, s)| ((i + 1) as u32 * atomic_number(s)) as f64)
                .sum::<f64>();
        let mut energies = Vec::new();
        let mut forces = Vec::new();
        for j in 0..q.n_beads() {
            let mut sx = 0.0;
            for i in 0..q.n_atoms() {
                for v in q.get(j, i) {
                    let x = v * b;
                    sx += x * x;
                    forces.push(-self.k * x * b / HARTREE_IN_EV);
                }
            }
            energies.push((0.5 * self.k * sx + cell_term + pbc_term + z_term) / HARTREE_IN_EV);
        }
        (energies, forces)
    }
}

/// Cube corner i: sign −1 or +1 per axis from the bits of i.
fn corner(i: usize) -> [f64; 3] {
    std::array::from_fn(|a| {
        if (i >> a) & 1 == 1 {
            0.5 * EDGE
        } else {
            -0.5 * EDGE
        }
    })
}

/// Gas-phase cluster, bohr.
fn cluster() -> Vec<[f64; 3]> {
    (0..N).map(corner).collect()
}

/// Box geometry, bohr: corners wrapped into [0, L), then atom 2 shifted by +L_x and atom 5 by
/// −L_z (whole box lengths: the same periodic system, unwrapped).
fn boxed() -> Vec<[f64; 3]> {
    let mut x: Vec<[f64; 3]> = (0..N)
        .map(|i| std::array::from_fn(|a| corner(i)[a].rem_euclid(BOX[a])))
        .collect();
    x[2][0] += BOX[0];
    x[5][2] -= BOX[2];
    x
}

fn cell() -> Cell {
    Cell::new(BOX).unwrap()
}

/// SplitMix64 (the test's own generator).
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_f64(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// P beads: `base` plus a uniform displacement in [−SPREAD, SPREAD) per component.
fn beads(base: &[[f64; 3]], p: usize, seed: u64) -> Beads {
    let mut rng = SplitMix64(seed);
    let mut q = Beads::zeros(p, base.len());
    for j in 0..p {
        for (i, x) in base.iter().enumerate() {
            q.set(j, i, x.map(|v| v + SPREAD * (2.0 * rng.next_f64() - 1.0)));
        }
    }
    q
}

/// Minimum-image displacement (C-2, written here): each component in [−L/2, L/2).
fn min_image(d: f64, l: f64) -> f64 {
    d - l * (d / l + 0.5).floor()
}

/// Premise of the geometry: with the cell, for each axis some pair is within r_c only through
/// an image along that axis; no pair distance (minimum image with the cell, direct without) lies
/// within 0.1 bohr of r_c, in any bead.
fn assert_geometry(q: &Beads, cell: Option<&Cell>) {
    let rc = lj_params().cutoff;
    let mut crosses = [false; 3];
    for j in 0..q.n_beads() {
        for i in 0..N {
            for k in i + 1..N {
                let (x, y) = (q.get(j, i), q.get(j, k));
                let d: [f64; 3] = std::array::from_fn(|a| y[a] - x[a]);
                let v: [f64; 3] = match cell {
                    Some(c) => std::array::from_fn(|a| min_image(d[a], c.lengths()[a])),
                    None => d,
                };
                let r = v.iter().map(|t| t * t).sum::<f64>().sqrt();
                assert!(
                    (r - rc).abs() > 0.1,
                    "premise: pair ({i}, {k}) at r = {r} near r_c"
                );
                for a in 0..3 {
                    if cell.is_some() && r < rc && d[a] != v[a] {
                        crosses[a] = true;
                    }
                }
            }
        }
    }
    if cell.is_some() {
        assert_eq!(
            crosses, [true; 3],
            "premise: image contacts along every axis"
        );
    }
}

/// Per bead |ΔE| ≤ RTOL |E| and max|ΔF| ≤ RTOL max|F|.
fn assert_close(got: &Evaluation, want_e: &[f64], want_f: &[f64], what: &str) {
    assert_eq!(got.energies.len(), want_e.len(), "{what}: bead count");
    assert_eq!(
        got.forces.as_slice().len(),
        want_f.len(),
        "{what}: force count"
    );
    for (j, (g, w)) in got.energies.iter().zip(want_e).enumerate() {
        assert!(
            (g - w).abs() <= RTOL * w.abs(),
            "{what}: bead {j} energy {g:e} vs {w:e} Eh (rel {:.2e})",
            ((g - w) / w).abs()
        );
    }
    let fmax = want_f.iter().fold(0.0f64, |m, f| m.max(f.abs()));
    let df = got
        .forces
        .as_slice()
        .iter()
        .zip(want_f)
        .map(|(g, w)| (g - w).abs())
        .fold(0.0f64, f64::max);
    assert!(
        df <= RTOL * fmax,
        "{what}: max|dF| {df:e} Eh/bohr > {:e} (max|F| {fmax:e})",
        RTOL * fmax
    );
}

fn bits_equal(a: &Evaluation, b: &Evaluation) -> bool {
    bits_eq(&a.energies, &b.energies) && bits_eq(a.forces.as_slice(), b.forces.as_slice())
}

/// Wire protocol of a session: single-bead i-PI (K-2) or batched (K-8) with chunk size c.
#[derive(Clone, Copy, Debug)]
enum Protocol {
    Ipi,
    Batch(Option<usize>),
}

/// How the client gets its calculator (K-9).
#[derive(Clone, Debug)]
enum Route {
    /// `--calculator module:Class [--kwargs JSON]`.
    Calculator(&'static str, Option<String>),
    /// `--factory path.py:func`.
    Factory(String),
}

fn probe_calculator_route() -> Route {
    Route::Calculator("ase_toy_calcs:HarmonicProbe", Some(PROBE_KWARGS.json()))
}

fn factory(func: &str) -> Route {
    Route::Factory(format!(
        "{}:{func}",
        test_client("ase_toy_calcs.py").display()
    ))
}

/// A complete engine config (kind = "socket", K clients at `sock`, `protocol`) whose `[system]`
/// holds `system` (the client reads only its species, K-7).
fn config_text(system: &str, sock: &Path, k: usize, protocol: Protocol) -> String {
    let proto = match protocol {
        Protocol::Ipi => String::new(),
        Protocol::Batch(None) => "protocol = \"batch\"\n".to_string(),
        Protocol::Batch(Some(c)) => format!("protocol = \"batch\"\nbeads_per_batch = {c}\n"),
    };
    format!(
        r#"# MILESTONE_13 M13b test config: ase_client.py reads the [system] species (K-9, K-7)
[system]
n_atoms = {N}
mass_amu = 39.948
{system}
[potential]
kind = "socket"
address = "unix:{addr}"
n_clients = {k}
timeout_s = 300.0
{proto}
[sampling]
temperature_kelvin = 100.0
n_beads = {P}
dt_fs = 1.0
tau0_fs = 100.0
n_equil = 0
n_steps = 1
stride = 1
seed = 1

[output]
checkpoint_every = 1
trajectory_every = 1
"#,
        addr = sock.display(),
    )
}

/// Config with inline `symbols` (positions are placeholders), written to `dir/config.toml`.
fn write_config(dir: &Path, sock: &Path, k: usize, protocol: Protocol) -> PathBuf {
    let sym: Vec<String> = SYMBOLS.iter().map(|s| format!("\"{s}\"")).collect();
    let pos: Vec<String> = (0..N).map(|i| format!("[{}.0, 0.0, 0.0]", 4 * i)).collect();
    let system = format!(
        "symbols = [{}]\npositions_angstrom = [{}]\n",
        sym.join(", "),
        pos.join(", ")
    );
    let path = dir.join("config.toml");
    std::fs::write(&path, config_text(&system, sock, k, protocol)).unwrap();
    path
}

/// Config whose atoms come from `dir/atoms.xyz` (symbols and positions in Å, absolute path as
/// `positions_xyz`), written to `dir/config_xyz.toml`.
fn write_config_xyz(dir: &Path, sock: &Path, k: usize, protocol: Protocol) -> PathBuf {
    let xyz = dir.join("atoms.xyz");
    let mut t = format!("{N}\nMILESTONE_13 M13b test atoms\n");
    for (s, x) in SYMBOLS.iter().zip(boxed()) {
        let a = x.map(|v| v * BOHR_IN_ANGSTROM);
        t.push_str(&format!("{s} {} {} {}\n", a[0], a[1], a[2]));
    }
    std::fs::write(&xyz, t).unwrap();
    let system = format!("positions_xyz = \"{}\"\n", xyz.display());
    let path = dir.join("config_xyz.toml");
    std::fs::write(&path, config_text(&system, sock, k, protocol)).unwrap();
    path
}

/// The brief's command line: `ase_client.py --config C --address unix:S [--batch] (route)`.
fn client_args(route: &Route, protocol: Protocol, config: &Path, sock: &Path) -> Vec<OsString> {
    let mut a: Vec<OsString> = vec![
        script("ase_client.py").into(),
        "--config".into(),
        config.into(),
        "--address".into(),
        format!("unix:{}", sock.display()).into(),
    ];
    if let Protocol::Batch(_) = protocol {
        a.push("--batch".into());
    }
    match route {
        Route::Calculator(spec, kwargs) => {
            a.push("--calculator".into());
            a.push(spec.into());
            if let Some(k) = kwargs {
                a.push("--kwargs".into());
                a.push(k.into());
            }
        }
        Route::Factory(spec) => {
            a.push("--factory".into());
            a.push(spec.into());
        }
    }
    a
}

/// Starts a client with `args`, the test clients directory on PYTHONPATH (for
/// `ase_toy_calcs:HarmonicProbe`) and, with `log`, ASE_TOY_LOG (the batch callable's call log).
fn spawn_args(args: &[OsString], dir: &Path, tag: &str, log: Option<&Path>) -> ClientProc {
    let clients = test_client("");
    let mut envs: Vec<(&str, &std::ffi::OsStr)> = vec![("PYTHONPATH", clients.as_os_str())];
    if let Some(l) = log {
        envs.push(("ASE_TOY_LOG", l.as_os_str()));
    }
    spawn(args, &envs, dir, tag)
}

/// K clients of `route` on `sock`, accepted by a `SocketPotential` (with K-8 for `Batch`).
struct Session {
    pot: SocketPotential,
    clients: Vec<ClientProc>,
}

impl Session {
    /// With `logs`, client k logs its batch-callable calls to `dir/calls<k>.txt`.
    fn start(
        route: &Route,
        protocol: Protocol,
        k: usize,
        config: &Path,
        sock: &Path,
        dir: &Path,
        logs: bool,
    ) -> Session {
        let args = client_args(route, protocol, config, sock);
        let clients: Vec<ClientProc> = (0..k)
            .map(|c| {
                let log = dir.join(format!("calls{c}.txt"));
                spawn_args(
                    &args,
                    dir,
                    &format!("client{c}"),
                    logs.then_some(log.as_path()),
                )
            })
            .collect();
        let r = SocketPotential::bind_and_accept(&Address::Unix(sock.to_path_buf()), N, k, START)
            .and_then(|p| match protocol {
                Protocol::Ipi => Ok(p),
                Protocol::Batch(c) => p.with_batch_protocol(c),
            });
        let pot = r.unwrap_or_else(|e| {
            let logs: Vec<String> = clients.iter().map(ClientProc::stderr).collect();
            panic!("{route:?} {protocol:?}: clients did not connect: {e:?}\nstderr: {logs:#?}")
        });
        Session { pot, clients }
    }

    fn eval(&mut self, q: &Beads, cell: Option<&Cell>) -> Evaluation {
        self.pot.evaluate(q, cell, None).unwrap_or_else(|e| {
            let logs: Vec<String> = self.clients.iter().map(ClientProc::stderr).collect();
            panic!("socket evaluation failed: {e:?}\nclient stderr: {logs:#?}")
        })
    }

    /// Drops the potential (EXIT, K-6) and checks that every client exits 0.
    fn finish(self) {
        let Session { pot, mut clients } = self;
        drop(pot);
        for (k, c) in clients.iter_mut().enumerate() {
            c.assert_exit(true, &format!("client {k} after EXIT"));
        }
    }
}

/// K-9, P-3, U-2, K-3, C-2, K-6, K-8: ase's `LennardJones` through `--calculator
/// ase.calculators.lj:LennardJones --kwargs` (ε, σ, r_c converted here with U-2) equals the
/// in-process shifted `LennardJones` to 1e-12 relative, gas phase and box, P = 5, K = 2, in
/// single-bead mode and with `--batch` (c = 2); `virial` is `None` at P = 5. At P = 1 (box) the
/// energies and forces match too and `virial` is `Some(zeros)`: the client sends a zero virial
/// (as K-7; QUESTIONS.md Q47).
#[test]
fn lj_calculator_equals_lennard_jones() {
    let route = Route::Calculator("ase.calculators.lj:LennardJones", Some(lj_kwargs()));
    let c = cell();
    let gas = beads(&cluster(), P, 1);
    let boxed_q = beads(&boxed(), P, 2);
    let one = beads(&boxed(), 1, 3);
    assert_geometry(&gas, None);
    assert_geometry(&boxed_q, Some(&c));
    assert_geometry(&one, Some(&c));
    let mut lj = LennardJones::new(lj_params()).unwrap();
    let want = [
        lj.evaluate(&gas, None, None).unwrap(),
        lj.evaluate(&boxed_q, Some(&c), None).unwrap(),
        lj.evaluate(&one, Some(&c), None).unwrap(),
    ];
    for protocol in [Protocol::Ipi, Protocol::Batch(Some(C))] {
        let d = tempfile::tempdir().unwrap();
        let sock = d.path().join("ase.sock");
        let config = write_config(d.path(), &sock, 2, protocol);
        let mut sess = Session::start(&route, protocol, 2, &config, &sock, d.path(), false);
        for (what, q, cl, w) in [
            ("gas", &gas, None, &want[0]),
            ("box", &boxed_q, Some(&c), &want[1]),
        ] {
            let got = sess.eval(q, cl);
            let what = format!("LJ {protocol:?} {what}");
            assert_close(&got, &w.energies, w.forces.as_slice(), &what);
            assert!(got.virial.is_none(), "{what}: virial at P = 5");
        }
        let got = sess.eval(&one, Some(&c));
        let what = format!("LJ {protocol:?} P = 1");
        assert_close(&got, &want[2].energies, want[2].forces.as_slice(), &what);
        assert_eq!(got.virial, Some([[0.0; 3]; 3]), "{what}: virial");
        sess.finish();
    }
}

/// K-9, U-2, K-3, K-8: the analytic probe through all three routes (`--calculator
/// ase_toy_calcs:HarmonicProbe --kwargs`, `--factory …:probe_calculator` returning a
/// `Calculator`, `--factory …:probe_batch` returning a batch callable), single-bead and
/// `--batch` (c = 2), K = 2, P = 5, gas phase and box: energies and forces equal the probe
/// formula to 1e-12 relative (gas phase: cell zeros and pbc false; box: cell diag(L) Å and pbc
/// true; species in atom order). The batch callable gets each chunk in one call with `--batch`
/// (call logs "2 8, 1 8" per evaluation on one client and "2 8" on the other) and one bead per
/// call in single-bead mode (3 and 2 calls of "1 8" per evaluation).
#[test]
fn probe_routes_equal_analytic() {
    let c = cell();
    let gas = beads(&cluster(), P, 11);
    let boxed_q = beads(&boxed(), P, 12);
    let cases = [
        (
            "calculator + kwargs",
            probe_calculator_route(),
            PROBE_KWARGS,
            false,
        ),
        (
            "factory -> Calculator",
            factory("probe_calculator"),
            PROBE_DEFAULT,
            false,
        ),
        (
            "factory -> batch callable",
            factory("probe_batch"),
            PROBE_DEFAULT,
            true,
        ),
    ];
    for protocol in [Protocol::Ipi, Protocol::Batch(Some(C))] {
        for (name, route, probe, logs) in &cases {
            let d = tempfile::tempdir().unwrap();
            let sock = d.path().join("ase.sock");
            let config = write_config(d.path(), &sock, 2, protocol);
            let mut sess = Session::start(route, protocol, 2, &config, &sock, d.path(), *logs);
            for (what, q, cl) in [("gas", &gas, None), ("box", &boxed_q, Some(&c))] {
                let got = sess.eval(q, cl);
                let (e, f) = probe.expected(q, cl);
                assert_close(&got, &e, &f, &format!("{name} {protocol:?} {what}"));
            }
            sess.finish();
            if *logs {
                let mut got: Vec<String> = (0..2)
                    .map(|k| {
                        std::fs::read_to_string(d.path().join(format!("calls{k}.txt")))
                            .unwrap_or_default()
                    })
                    .collect();
                got.sort();
                let mut want = match protocol {
                    Protocol::Ipi => vec!["1 8\n".repeat(6), "1 8\n".repeat(4)],
                    Protocol::Batch(_) => vec!["2 8\n1 8\n".repeat(2), "2 8\n".repeat(2)],
                };
                want.sort();
                assert_eq!(got, want, "{name} {protocol:?}: batch-callable calls (b N)");
            }
        }
    }
}

/// K-9, D-3, K-7: no state between calls. With K = 2 probe clients (`--calculator` route), box
/// beads A (P = 5), then gas-phase beads B (P = 4, other positions), then A again give bitwise the
/// same energies and forces for A both times, in single-bead mode and with `--batch` (c = 2); A
/// also equals the probe formula. A fresh K = 1 client whose config names its atoms through
/// `positions_xyz` (K-7 route) gives bitwise the same A (each bead, or each chunk, is the same
/// calculation whichever client serves it).
#[test]
fn stateless_and_xyz_route() {
    let c = cell();
    let a = beads(&boxed(), P, 41);
    let b = beads(&cluster(), 4, 42);
    let route = probe_calculator_route();
    for protocol in [Protocol::Ipi, Protocol::Batch(Some(C))] {
        let d = tempfile::tempdir().unwrap();
        let sock = d.path().join("ase.sock");
        let config = write_config(d.path(), &sock, 2, protocol);
        let mut sess = Session::start(&route, protocol, 2, &config, &sock, d.path(), false);
        let first = sess.eval(&a, Some(&c));
        let other = sess.eval(&b, None);
        let again = sess.eval(&a, Some(&c));
        sess.finish();
        let (e, f) = PROBE_KWARGS.expected(&a, Some(&c));
        assert_close(&first, &e, &f, &format!("{protocol:?} A"));
        let (e, f) = PROBE_KWARGS.expected(&b, None);
        assert_close(&other, &e, &f, &format!("{protocol:?} B"));
        assert!(
            bits_equal(&first, &again),
            "{protocol:?}: A after B differs from A"
        );
        let d = tempfile::tempdir().unwrap();
        let sock = d.path().join("ase.sock");
        let config = write_config_xyz(d.path(), &sock, 1, protocol);
        let mut one = Session::start(&route, protocol, 1, &config, &sock, d.path(), false);
        let single = one.eval(&a, Some(&c));
        one.finish();
        assert!(
            bits_equal(&first, &single),
            "{protocol:?}: K = 1 (positions_xyz config) differs from K = 2"
        );
    }
}

/// Energies `[P]` (Eh) and forces `[P, N, 3]` flat (Eh/bohr) from a raw server, or what went
/// wrong.
type RawResult = Result<(Vec<f64>, Vec<f64>), String>;

/// Bead-by-bead (K-2) or one chunk (K-8) through a raw server.
fn raw_eval(
    srv: &mut RawServer,
    protocol: Protocol,
    h: &[f64; 9],
    hinv: &[f64; 9],
    q: &Beads,
) -> RawResult {
    let n = q.n_atoms();
    match protocol {
        Protocol::Ipi => {
            let mut e = Vec::new();
            let mut f = Vec::new();
            for j in 0..q.n_beads() {
                let r = srv.ipi_request(h, hinv, &q.as_slice()[3 * n * j..3 * n * (j + 1)])?;
                if r.n != n {
                    return Err(format!("N = {} in FORCEREADY", r.n));
                }
                e.push(r.energy);
                f.extend(r.forces);
            }
            Ok((e, f))
        }
        Protocol::Batch(_) => {
            let r = srv.batch_request(h, hinv, q.n_beads() as i32, n as i32, q.as_slice())?;
            if (r.b, r.n) != (q.n_beads(), n) {
                return Err(format!("(b, N) = ({}, {}) in BATCHREADY", r.b, r.n));
            }
            Ok((r.energies, r.forces))
        }
    }
}

/// `raw_eval` succeeded with the probe formula's values (gas phase).
fn assert_raw_control(r: RawResult, q: &Beads, c: &ClientProc, what: &str) {
    let (e, f) =
        r.unwrap_or_else(|e| panic!("{what}: control failed: {e}; stderr:\n{}", c.stderr()));
    let got = Evaluation {
        energies: e,
        forces: Beads::from_vec(q.n_beads(), q.n_atoms(), f)
            .unwrap_or_else(|e| panic!("{what}: control forces: {e:?}")),
        virial: None,
    };
    let (we, wf) = PROBE_KWARGS.expected(q, None);
    assert_close(&got, &we, &wf, &format!("{what}: control"));
}

/// A client of the probe (`--calculator` route) on a fresh socket in `dir`, and the raw server
/// it connected to.
fn raw_session(protocol: Protocol, dir: &Path, tag: &str) -> (ClientProc, RawServer) {
    let sock = dir.join(format!("{tag}.sock"));
    let config = write_config(dir, &sock, 1, protocol);
    let args = client_args(&probe_calculator_route(), protocol, &config, &sock);
    let mut c = spawn_args(&args, dir, tag, None);
    let srv = RawServer::accept(&sock, &mut c.child, &c.log, START);
    (c, srv)
}

/// K-9, K-7, K-3, K-5: a cell h with an off-diagonal element (h_xy = 0.5 bohr, otherwise the test
/// box) is refused, in single-bead mode and with `--batch`: no reply, the client exits non-zero
/// (K-5 then reports `Backend` on the engine side), after the same client served a gas-phase
/// request with the probe formula's values (control). Sent by the raw server (`SocketPotential`
/// sends only diagonal cells, K-3).
#[test]
fn non_diagonal_cell_exits_nonzero() {
    for protocol in [Protocol::Ipi, Protocol::Batch(None)] {
        let d = tempfile::tempdir().unwrap();
        let (mut c, mut srv) = raw_session(protocol, d.path(), "skew");
        let p = if let Protocol::Ipi = protocol { 1 } else { 2 };
        let gas = beads(&cluster(), p, 21);
        let r = raw_eval(&mut srv, protocol, &[0.0; 9], &[0.0; 9], &gas);
        assert_raw_control(r, &gas, &c, &format!("{protocol:?}"));
        let (h, hinv) = skewed_cell(BOX, 0.5);
        let r = raw_eval(&mut srv, protocol, &h, &hinv, &beads(&boxed(), p, 22));
        assert!(
            r.is_err(),
            "{protocol:?}: non-diagonal h must be refused, got {r:?}"
        );
        drop(srv);
        c.assert_exit(false, &format!("{protocol:?}: non-diagonal h"));
    }
}

/// K-9, K-7, K-5: an atom count other than the config's (N − 1 = 7 of 8) is refused, in
/// single-bead mode and with `--batch` (b = 2, N − 1 stated and sent): no reply, the client exits
/// non-zero, after the same client served a request with N atoms (control). The diagonal box is
/// used for the bad request, so only the atom count is wrong.
#[test]
fn atom_count_mismatch_exits_nonzero() {
    for protocol in [Protocol::Ipi, Protocol::Batch(None)] {
        let d = tempfile::tempdir().unwrap();
        let (mut c, mut srv) = raw_session(protocol, d.path(), "count");
        let p = if let Protocol::Ipi = protocol { 1 } else { 2 };
        let gas = beads(&cluster(), p, 31);
        let r = raw_eval(&mut srv, protocol, &[0.0; 9], &[0.0; 9], &gas);
        assert_raw_control(r, &gas, &c, &format!("{protocol:?}"));
        let full = beads(&boxed(), p, 32);
        let mut short = Beads::zeros(p, N - 1);
        for j in 0..p {
            for i in 0..N - 1 {
                short.set(j, i, full.get(j, i));
            }
        }
        let (h, hinv) = diag_cell(BOX);
        let r = raw_eval(&mut srv, protocol, &h, &hinv, &short);
        assert!(
            r.is_err(),
            "{protocol:?}: N - 1 atoms must be refused, got {r:?}"
        );
        drop(srv);
        c.assert_exit(false, &format!("{protocol:?}: N - 1 atoms"));
    }
}

/// Runs a client with `args` against a listener on `sock` for up to 60 s. If it connects, it is
/// sent one gas-phase request (single-bead mode). Returns the request's result (`None` if the
/// client exited without connecting) and leaves the client to exit.
fn try_serve(
    args: &[OsString],
    sock: &Path,
    dir: &Path,
    tag: &str,
) -> (ClientProc, Option<RawResult>) {
    let listener = UnixListener::bind(sock).unwrap();
    listener.set_nonblocking(true).unwrap();
    let mut c = spawn_args(args, dir, tag, None);
    let end = Instant::now() + START;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(30)))
                    .unwrap();
                stream
                    .set_write_timeout(Some(Duration::from_secs(30)))
                    .unwrap();
                let mut srv = RawServer { stream };
                let gas = beads(&cluster(), 1, 51);
                let r = raw_eval(&mut srv, Protocol::Ipi, &[0.0; 9], &[0.0; 9], &gas);
                if r.is_ok() {
                    srv.write(&script_common::raw_server::header("EXIT")).ok();
                }
                return (c, Some(r));
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                if let Ok(Some(_)) = c.child.try_wait() {
                    return (c, None);
                }
                assert!(
                    Instant::now() < end,
                    "{tag}: client neither exited nor connected"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
            Err(e) => panic!("accept: {e}"),
        }
    }
}

/// K-9: bad command lines exit non-zero and serve nothing: both `--calculator` and `--factory`,
/// neither, a `--calculator` without `module:Class`, an unknown class, `--kwargs` that is not
/// JSON, a `--factory` file that does not exist, an unknown factory function, a missing
/// `--config` file, and a config whose `[system]` has neither `symbols` nor `positions_xyz`.
/// Control: the same harness with the valid command line connects, serves the probe's values and
/// exits 0 after EXIT.
#[test]
fn bad_command_lines_exit_nonzero() {
    let d = tempfile::tempdir().unwrap();
    let dir = d.path();
    let sock = dir.join("cli.sock");
    let config = write_config(dir, &sock, 1, Protocol::Ipi);
    let no_species = dir.join("no_species.toml");
    std::fs::write(
        &no_species,
        config_text(
            "positions_angstrom = [[0.0, 0.0, 0.0]]\n",
            &sock,
            1,
            Protocol::Ipi,
        ),
    )
    .unwrap();
    let good = client_args(&probe_calculator_route(), Protocol::Ipi, &config, &sock);
    let base = client_args(
        &Route::Factory(String::new()),
        Protocol::Ipi,
        &config,
        &sock,
    );
    let base = &base[..base.len() - 2];
    let with = |extra: &[&str]| -> Vec<OsString> {
        let mut a = base.to_vec();
        a.extend(extra.iter().map(OsString::from));
        a
    };
    let toy = test_client("ase_toy_calcs.py");
    let toy = toy.display();
    let missing = dir.join("missing.py");
    let cases: Vec<(&str, Vec<OsString>)> = vec![
        (
            "both --calculator and --factory",
            with(&[
                "--calculator",
                "ase_toy_calcs:HarmonicProbe",
                "--factory",
                &format!("{toy}:probe_batch"),
            ]),
        ),
        ("neither --calculator nor --factory", with(&[])),
        (
            "--calculator without module:Class",
            with(&["--calculator", "ase_toy_calcs.HarmonicProbe"]),
        ),
        (
            "unknown calculator class",
            with(&["--calculator", "ase_toy_calcs:NoSuchCalculator"]),
        ),
        (
            "--kwargs not JSON",
            with(&[
                "--calculator",
                "ase_toy_calcs:HarmonicProbe",
                "--kwargs",
                "{\"k\": 0.75,",
            ]),
        ),
        (
            "missing factory file",
            with(&["--factory", &format!("{}:probe_batch", missing.display())]),
        ),
        (
            "unknown factory function",
            with(&["--factory", &format!("{toy}:no_such_factory")]),
        ),
        ("missing config file", {
            let mut a = good.clone();
            a[2] = dir.join("none.toml").into();
            a
        }),
        ("config without species", {
            let mut a = good.clone();
            a[2] = no_species.clone().into();
            a
        }),
    ];
    for (k, (what, args)) in cases.iter().enumerate() {
        std::fs::remove_file(&sock).ok();
        let (mut c, r) = try_serve(args, &sock, dir, &format!("bad{k}"));
        if let Some(r) = r {
            assert!(
                r.is_err(),
                "{what}: a bad command line must not serve: {r:?}"
            );
        }
        c.assert_exit(false, what);
    }
    std::fs::remove_file(&sock).ok();
    let (mut c, r) = try_serve(&good, &sock, dir, "good");
    let r = r.unwrap_or_else(|| panic!("control: exited without connecting:\n{}", c.stderr()));
    assert_raw_control(r, &beads(&cluster(), 1, 51), &c, "valid command line");
    c.assert_exit(true, "control after EXIT");
}
