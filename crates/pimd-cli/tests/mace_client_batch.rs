//! `mace_client.py --batch` against the in-process adapter and the single-bead client
//! (MILESTONE_13 "M13b: Required tests" 2, CPU parts; SPEC K-7, K-8, U-2, D-1, D-3, K-4).
//!
//! Each test starts `crates/pimd-torch/scripts/mace_client.py --batch` from the pixi `ml`
//! environment on a committed pickled tiny MACE model (e3nn, CPU) and drives it through
//! `SocketPotential::with_batch_protocol` (P = 5 beads; c = 2 gives the chunks (0, 2), (2, 2),
//! (4, 1), so the remainder chunk b = 1 follows a b = 2 chunk on the same client when K = 1, and
//! with K = 2 client 0 serves chunks 0 and 2, client 1 chunk 1). Expectations: `MacePotential`
//! (P-6) on the committed v2 export of the same model, chunked like the client
//! (`with_beads_per_graph(c)`), in-process, one libtorch thread; and the single-bead client
//! (M10a). Systems: `mace_client_common` (a gas-phase cluster and the non-cubic orthorhombic box
//! with contacts only through periodic images along x, y and z).
//!
//! What a batched graph can get wrong and how it shows here: edge indices not offset by b·N
//! (every bead after the first of a chunk gets the edges of bead 0, or out-of-range indices),
//! `ptr`/`batch` of the wrong length after a chunk of another size (the 2-entry constant-tensor
//! cache: the remainder chunk b = 1 after b = 2, and P = 4 after P = 5 in the statelessness test),
//! Σ E0 multiplied by b or summed in float32, forces reshaped `[N, b, 3]`, the minimum image
//! dropped in the box: each changes energies by far more than the tolerances below.
#![cfg(feature = "torch")]

mod mace_batch_common;
mod mace_client_common;

use mace_batch_common::{BatchSession, chunked_adapter, write_batch_config_xyz};
use mace_client_common::{
    BIG_E0, BOX, ClientOpts, Session, System, beads, bige0_export, bige0_model, bits_equal, cell,
    eval_adapter, lock, max_abs, max_diffs, min_image_distance, system1, system2, tiny_export,
    tiny_model,
};
use pimd_core::units::{BOHR_IN_ANGSTROM, HARTREE_IN_EV};
use pimd_potentials::Evaluation;
use pimd_torch::{Device, Dtype};

const P: usize = 5;
/// Per-component bead displacement amplitude, bohr.
const SPREAD: f64 = 0.2;

/// r_max of the tiny models, bohr (5 Å; gen_tiny_mace.py).
fn r_max() -> f64 {
    5.0 / BOHR_IN_ANGSTROM
}

/// Premise of the box geometry (as `mace_client.rs`): for each axis a pair of atoms of one bead
/// is within r_max only through a periodic image along that axis (direct distance ≥ r_max).
fn assert_image_contacts(s: &System) {
    let q = beads(&s.boxed, 1, 0.0, 0);
    for a in 0..3 {
        let found = (0..s.symbols.len()).any(|i| {
            (0..s.symbols.len()).any(|j| {
                let (x, y) = (q.get(0, i), q.get(0, j));
                let d = y[a] - x[a];
                let crosses = (d / BOX[a] + 0.5).floor() != 0.0;
                let direct = (0..3).map(|k| (y[k] - x[k]).powi(2)).sum::<f64>().sqrt();
                i != j && crosses && min_image_distance(x, y, BOX) < r_max() && direct >= r_max()
            })
        });
        assert!(found, "premise: no image contact along axis {a}");
    }
}

/// Spacing of f64 values at |x|.
fn ulp(x: f64) -> f64 {
    let x = x.abs();
    f64::from_bits(x.to_bits() + 1) - x
}

/// The float64 near-round-off bound of `mace_client.rs` (M10a test 1): per bead |ΔE| ≤ 64 ulp of
/// the smallest |E| and |ΔF| ≤ 1e-12 · max|F| + 1e-14 Eh/bohr.
fn assert_f64_close(got: &Evaluation, want: &Evaluation, what: &str) {
    let (de, df) = max_diffs(got, want);
    let e_tol = want
        .energies
        .iter()
        .map(|e| 64.0 * ulp(*e))
        .fold(f64::INFINITY, f64::min);
    let f_tol = 1e-12 * max_abs(want) + 1e-14;
    eprintln!(
        "{what}: max|dE| {de:.3e} Eh (tol {e_tol:.1e}), max|dF| {df:.3e} Eh/bohr (tol {f_tol:.1e})"
    );
    assert!(de <= e_tol, "{what}: |dE| {de:e} Eh > {e_tol:e}");
    assert!(df <= f_tol, "{what}: |dF| {df:e} Eh/bohr > {f_tol:e}");
}

/// K-7, K-8, U-2, K-4: e3nn, float64 (the default), CPU, tiny model, test system 1, P = 5, with
/// `--batch`, K ∈ {1, 2} clients and c ∈ {2, None} (chunks (0, 2), (2, 2), (4, 1), or one chunk of
/// 5): a gas-phase cluster and the orthorhombic box (through the same clients) give the chunked
/// adapter's energies and forces, and the single-bead client's (K = 1, M10a), to near round-off.
///
/// Bound (as M10a test 1; both float64, same weights, same edge set): the batched client and the
/// chunked adapter evaluate the same beads per graph but may order edges differently, and the
/// single-bead client evaluates one bead per graph, so only the summation order of per-edge
/// messages and node energies, and the grouping of Σ E0 (≈ 1.6e4 eV) and the eV → Eh conversion,
/// differ. Tolerance: the M10a bound (`assert_f64_close`; M10a measured ≤ 1 ulp in E and 1.7e-18
/// Eh/bohr in F for the single-bead client). Not measured for the batched client in Phase A (no
/// torch on the test author's machine); the M10a argument carries over unchanged. A missing b·N
/// edge offset, a wrong `ptr` for the remainder chunk, Σ E0 times b, forces `[N, b, 3]` or a
/// dropped minimum image move energies by ≥ 1e-3 Eh: far outside.
#[test]
fn e3nn_float64_batch_equals_adapter_and_single_bead() {
    let _g = lock();
    let s = system1();
    assert_image_contacts(&s);
    let gas = beads(&s.cluster, P, SPREAD, 111);
    let boxed = beads(&s.boxed, P, SPREAD, 112);
    let c = cell();
    let chunks = [Some(2), None];
    let want: Vec<[Evaluation; 2]> = chunks
        .iter()
        .map(|&ch| {
            let mut pot = chunked_adapter(&tiny_export(), &s.symbols, Device::Cpu, Dtype::F64, ch);
            [
                eval_adapter(&mut pot, &gas, None),
                eval_adapter(&mut pot, &boxed, Some(&c)),
            ]
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let mut single = Session::start(
        &ClientOpts::defaults(tiny_model()),
        &s.symbols,
        1,
        dir.path(),
    );
    let one = [single.eval(&gas, None), single.eval(&boxed, Some(&c))];
    single.finish();
    for k in [1, 2] {
        for (ci, &ch) in chunks.iter().enumerate() {
            let dir = tempfile::tempdir().unwrap();
            let mut sess = BatchSession::start(
                &ClientOpts::defaults(tiny_model()),
                &s.symbols,
                k,
                ch,
                dir.path(),
            );
            let got = [sess.eval(&gas, None), sess.eval(&boxed, Some(&c))];
            sess.finish();
            for (w, what) in ["gas", "box"].iter().enumerate() {
                let tag = format!("K = {k}, c = {ch:?}, {what}");
                assert!(got[w].virial.is_none(), "{tag}: virial at P = 5 (K-6)");
                assert_f64_close(&got[w], &want[ci][w], &format!("{tag} vs adapter"));
                assert_f64_close(&got[w], &one[w], &format!("{tag} vs single-bead client"));
            }
        }
    }
}

/// K-7, K-8, D-1: e3nn, `--batch --dtype float32`, CPU, K = 2, c = 2, the big-E0 tiny model (E0 ≈
/// ±1e6 eV per atom, `tiny_mace_bige0.model`), test system 2 (H, C, N, O), gas phase and box,
/// P = 5: equal to the adapter at `Dtype::F32` on the v2 export of the same model, chunked by 2,
/// to float32 tolerance; the energy is not offset (Σ E0 once per bead, in float64).
///
/// Tolerance and premises as M10a test 2 (`mace_client.rs`): per bead |ΔE| ≤ 2^-24 · 2^8 ·
/// max(|E_int|, N eV) / H (M9a v2 float32 bound, Q38) and |ΔF| ≤ 2^-24 · 2^8 · (max|F| + 1 eV/Å).
/// Premises (checked): Σ E0 summed in float32, or from a float32-rounded table, misses the float64
/// sum by more than 100 times the energy tolerance; Σ E0 counted b = 2 times per bead (or once per
/// chunk) misses by |Σ E0| ≈ 1e6 eV; and the client really runs float32 (its forces differ from the
/// float64 adapter's by more than 1e-12 · max|F|).
#[test]
fn e3nn_float32_batch_equals_adapter_without_e0_offset() {
    let _g = lock();
    let s = system2();
    assert_image_contacts(&s);
    let gas = beads(&s.cluster, P, SPREAD, 121);
    let boxed = beads(&s.boxed, P, SPREAD, 122);
    let c = cell();
    let n = s.symbols.len() as f64;
    let e0 = |sym: &str| {
        let z = pimd_torch::atomic_number(sym).unwrap();
        BIG_E0.iter().find(|(zz, _)| *zz == z).unwrap().1
    };
    let sum64: f64 = s.symbols.iter().map(|x| e0(x)).sum();
    let sum32 = s.symbols.iter().fold(0f32, |acc, x| acc + e0(x) as f32);
    let sum_rounded: f64 = s.symbols.iter().map(|x| f64::from(e0(x) as f32)).sum();
    let mut pot = chunked_adapter(
        &bige0_export(),
        &s.symbols,
        Device::Cpu,
        Dtype::F32,
        Some(2),
    );
    let want = [
        eval_adapter(&mut pot, &gas, None),
        eval_adapter(&mut pot, &boxed, Some(&c)),
    ];
    drop(pot);
    let mut pot64 = chunked_adapter(
        &bige0_export(),
        &s.symbols,
        Device::Cpu,
        Dtype::F64,
        Some(2),
    );
    let want64 = [
        eval_adapter(&mut pot64, &gas, None),
        eval_adapter(&mut pot64, &boxed, Some(&c)),
    ];
    drop(pot64);
    let opts = ClientOpts {
        dtype: Some("float32"),
        ..ClientOpts::defaults(bige0_model())
    };
    let dir = tempfile::tempdir().unwrap();
    let mut sess = BatchSession::start(&opts, &s.symbols, 2, Some(2), dir.path());
    let got = [sess.eval(&gas, None), sess.eval(&boxed, Some(&c))];
    sess.finish();
    let tol32 = 2f64.powi(-24) * 2f64.powi(8);
    for (w, what) in ["gas", "box"].iter().enumerate() {
        let (_, df64) = max_diffs(&got[w], &want64[w]);
        eprintln!("{what}: max|dF| vs the float64 adapter {df64:.3e} Eh/bohr");
        assert!(
            df64 > 1e-12 * max_abs(&want64[w]),
            "{what}: forces equal the float64 adapter's to {df64:e}: not float32"
        );
        for j in 0..P {
            let e_int = want[w].energies[j] * HARTREE_IN_EV - sum64;
            let e_tol = tol32 * e_int.abs().max(n) / HARTREE_IN_EV;
            let de = (got[w].energies[j] - want[w].energies[j]).abs();
            eprintln!(
                "{what} bead {j}: |dE| {de:.3e} Eh (tol {e_tol:.2e}), E_int {e_int:.6} eV, \
                 float32 E0 sum off by {:.3e} eV, rounded table by {:.3e} eV",
                f64::from(sum32) - sum64,
                sum_rounded - sum64
            );
            assert!(
                (f64::from(sum32) - sum64).abs() / HARTREE_IN_EV > 100.0 * e_tol
                    && (sum_rounded - sum64).abs() / HARTREE_IN_EV > 100.0 * e_tol
                    && sum64.abs() / HARTREE_IN_EV > 100.0 * e_tol,
                "premise: a float32 E0 sum, or Σ E0 counted twice, must be detectable"
            );
            assert!(de <= e_tol, "{what} bead {j}: |dE| {de:e} Eh > {e_tol:e}");
        }
        let f_tol = tol32 * (max_abs(&want[w]) + BOHR_IN_ANGSTROM / HARTREE_IN_EV);
        let (_, df) = max_diffs(&got[w], &want[w]);
        eprintln!("{what}: max|dF| {df:.3e} Eh/bohr (tol {f_tol:.2e})");
        assert!(df <= f_tol, "{what}: |dF| {df:e} Eh/bohr > {f_tol:e}");
    }
}

/// K-7, K-8, D-3: statelessness of `--batch` (CPU, float64, tiny model, test system 1, c = 2).
/// With K = 2 clients the box beads A (P = 5: chunks of 2, 2, 1), then different gas-phase beads
/// B (P = 4: chunks of 2, 2, so the cached constant tensors switch size again), then A again give
/// bitwise the same energies and forces for A both times; a fresh K = 1 client, which evaluates
/// all three chunks of A in sequence (and reads its species from the config's `positions_xyz`
/// file instead of `symbols`, K-7), gives bitwise the same A (each chunk is the same graph
/// whichever client serves it). A cached edge list, a cached result, a `ptr`/`batch` cache keyed
/// on the wrong size, or TorchScript's profiling executor break this.
#[test]
fn batch_same_positions_give_bitwise_same_result() {
    let _g = lock();
    let s = system1();
    let a = beads(&s.boxed, P, SPREAD, 151);
    let b = beads(&s.cluster, 4, SPREAD, 152);
    let c = cell();
    let dir = tempfile::tempdir().unwrap();
    let mut sess = BatchSession::start(
        &ClientOpts::defaults(tiny_model()),
        &s.symbols,
        2,
        Some(2),
        dir.path(),
    );
    let first = sess.eval(&a, Some(&c));
    let other = sess.eval(&b, None);
    let again = sess.eval(&a, Some(&c));
    sess.finish();
    assert!(!bits_equal(&first, &other), "premise: A and B must differ");
    assert!(
        bits_equal(&first, &again),
        "A after B differs from A: {:?}",
        max_diffs(&first, &again)
    );
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("k8.sock");
    let ang: Vec<[f64; 3]> = s
        .boxed
        .iter()
        .map(|x| x.map(|v| v * BOHR_IN_ANGSTROM))
        .collect();
    let config = write_batch_config_xyz(dir.path(), &s.symbols, &ang, &sock, 1, Some(2));
    let opts = ClientOpts::defaults(tiny_model());
    let mut one = BatchSession::start_with(
        &opts,
        &config,
        &sock,
        s.symbols.len(),
        1,
        Some(2),
        dir.path(),
    );
    let single = one.eval(&a, Some(&c));
    one.finish();
    assert!(
        bits_equal(&first, &single),
        "K = 1 differs from K = 2: {:?}",
        max_diffs(&first, &single)
    );
}
