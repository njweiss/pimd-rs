//! MILESTONE_14 required tests 4 (restart, decision 5a; SPEC D-2, D-3): a restrained run with
//! `cv.csv` and `k_vir.csv` interrupted at a checkpoint and continued with `run_from_checkpoint`
//! equals the uninterrupted run bitwise: final checkpoint, and `observables.csv`, `cv.csv` and
//! `k_vir.csv` (each restarted file holds its header and only the rows after the checkpoint, as
//! observables.csv since M4; the first part's rows followed by the restarted rows equal the
//! uninterrupted file's), in 1- and 4-thread pools, with checkpoints on and between recording
//! steps.

mod common;
mod m14_common;

use std::path::Path;

use common::{BASE, bytes, parse, pool, set, tmp};
use m14_common::{DIFF, DIH, DIST, GAS, MON, data_lines, with_restraints};
use pimd_cli::{Config, run, run_from_checkpoint};

/// Header of a file (first line).
fn header(path: &Path) -> String {
    common::text(path).lines().next().unwrap_or("").to_string()
}

fn with_steps(t: &str, n: usize) -> Config {
    parse(&set(t, "sampling", "n_steps", &n.to_string()))
}

/// Uninterrupted `total` steps vs `k` + checkpoint + the rest, in a pool of `threads`; returns
/// the uninterrupted run's final checkpoint.
fn check_restart(t: &str, k: usize, total: usize, threads: usize) -> Vec<u8> {
    let (full, first, second) = (tmp(), tmp(), tmp());
    let what = format!("{k} + {} steps, {threads} threads", total - k);
    pool(threads).install(|| {
        run(&with_steps(t, total), full.path()).unwrap();
        run(&with_steps(t, k), first.path()).unwrap();
        run_from_checkpoint(
            &with_steps(t, total),
            &first.path().join("checkpoint.bin"),
            second.path(),
        )
        .unwrap();
    });
    let ck = bytes(&full.path().join("checkpoint.bin"));
    assert_eq!(
        ck,
        bytes(&second.path().join("checkpoint.bin")),
        "{what}: final checkpoint"
    );
    for f in ["observables.csv", "cv.csv", "k_vir.csv"] {
        let h = header(&full.path().join(f));
        assert!(h.starts_with("step,"), "{what}: {f} header {h:?}");
        let (r1, r2, rf) = (
            data_lines(&first.path().join(f), &h),
            data_lines(&second.path().join(f), &h),
            data_lines(&full.path().join(f), &h),
        );
        for r in &r2 {
            let step: usize = r.split(',').next().unwrap().parse().unwrap();
            assert!(
                step > k,
                "{what}: {f}: restarted file has step {step} <= {k}"
            );
        }
        assert!(!r2.is_empty(), "{what}: {f}: no restarted rows");
        let joined: Vec<String> = r1.into_iter().chain(r2).collect();
        assert_eq!(joined, rf, "{what}: {f} concatenation");
    }
    ck
}

fn gas() -> String {
    let t = with_restraints(GAS, &[DIST, DIFF, DIH, MON]);
    set(
        &set(&t, "output", "cv_every", "3"),
        "output",
        "k_vir_atoms",
        "[1, 2]",
    )
}

/// D-2, D-3, decision 5a: gas phase, checkpoint at 20 (a stride step, not a cv_every step) and at
/// 23 (neither), 1 thread.
#[test]
fn restart_gas_bitwise() {
    check_restart(&gas(), 20, 40, 1);
    check_restart(&gas(), 23, 40, 1);
}

/// D-3: periodic box, 4-thread pool, checkpoint at 30 (a multiple of both stride 5 and
/// cv_every 3), equal to the 1-thread run.
#[test]
fn restart_periodic_threads() {
    let dist = r#"kind = "distance"
atoms = [0, 3]
target_angstrom = 3.125
k_kcal_mol_angstrom2 = 1.0"#;
    let dih = r#"kind = "dihedral"
atoms = [3, 0, 4, 7]
target_deg = 0.0
half_width_deg = 5.0
k_kcal_mol_rad2 = 0.2"#;
    let t = set(
        &set(
            &with_restraints(BASE, &[dist, dih]),
            "output",
            "cv_every",
            "3",
        ),
        "output",
        "k_vir_atoms",
        "\"all\"",
    );
    let a = check_restart(&t, 30, 40, 4);
    let b = check_restart(&t, 30, 40, 1);
    assert_eq!(a, b, "final checkpoint differs between 1 and 4 threads");
}

/// D-3: a chain of three legs (10 → 25 → 40) concatenates to the uninterrupted files.
#[test]
fn restart_chain_of_three() {
    let t = gas();
    let (full, a, b, c) = (tmp(), tmp(), tmp(), tmp());
    run(&with_steps(&t, 40), full.path()).unwrap();
    run(&with_steps(&t, 10), a.path()).unwrap();
    run_from_checkpoint(
        &with_steps(&t, 25),
        &a.path().join("checkpoint.bin"),
        b.path(),
    )
    .unwrap();
    run_from_checkpoint(
        &with_steps(&t, 40),
        &b.path().join("checkpoint.bin"),
        c.path(),
    )
    .unwrap();
    for f in ["observables.csv", "cv.csv", "k_vir.csv"] {
        let h = header(&full.path().join(f));
        let joined: Vec<String> = [a.path(), b.path(), c.path()]
            .iter()
            .flat_map(|d| data_lines(&d.join(f), &h))
            .collect();
        assert_eq!(joined, data_lines(&full.path().join(f), &h), "{f}");
    }
}
