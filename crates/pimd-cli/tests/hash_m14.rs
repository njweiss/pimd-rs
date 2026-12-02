//! MILESTONE_14 required tests 4 (`Config::hash()`, decision 5a): restraints are inside the hash
//! (every field, their number and order), `cv_every` and `k_vir_atoms` are outside it, and configs
//! without restraints hash exactly as before M14 (the `config hash` lines printed by `pimd-rs`
//! built at aed61e1, before any M14 code). The hash is observed through `run.log`, as in the
//! M8 tests, and through restart acceptance (a checkpoint restarts only under the same hash).

mod common;
mod m14_common;

use common::{BASE, parse, set, tmp};
use m14_common::{
    BASE_HASH_MAIN, DIFF, DIH, DIST, GAS, GAS_HASH_MAIN, MON, hash_of, with_restraints,
};
use pimd_cli::{CliError, run, run_from_checkpoint};

/// D-3 (decision 5a): configs without restraints (with or without `k_vir_atoms`) hash as before
/// M14, bit for bit.
#[test]
fn no_restraints_hash_as_main() {
    assert_eq!(hash_of(GAS), GAS_HASH_MAIN, "GAS");
    assert_eq!(hash_of(BASE), BASE_HASH_MAIN, "BASE");
    assert_eq!(
        hash_of(&set(GAS, "output", "k_vir_atoms", "\"all\"")),
        GAS_HASH_MAIN,
        "GAS with k_vir_atoms"
    );
    assert_eq!(
        hash_of(&set(BASE, "output", "k_vir_atoms", "[0, 5]")),
        BASE_HASH_MAIN,
        "BASE with k_vir_atoms"
    );
}

/// D-3, E-10 (decision 5a): `cv_every` and `k_vir_atoms` are outside the hash.
#[test]
fn output_keys_outside_hash() {
    let t = with_restraints(GAS, &[DIST, DIH]);
    let h = hash_of(&t);
    for (key, v) in [
        ("cv_every", "1"),
        ("cv_every", "7"),
        ("k_vir_atoms", "[2]"),
        ("k_vir_atoms", "\"all\""),
    ] {
        assert_eq!(hash_of(&set(&t, "output", key, v)), h, "{key} = {v}");
    }
}

/// R-1, R-2, D-3 (decision 5a): adding a restraint, and changing any field of one (kind, atoms, target,
/// half-width, k, including k = 0 → k > 0), or the order of the restraints, changes the hash; all
/// the variants below hash differently from each other and from the unrestrained config.
#[test]
fn every_restraint_field_in_hash() {
    let variants: Vec<String> = vec![
        GAS.to_string(),
        with_restraints(GAS, &[DIST]),
        with_restraints(GAS, &[DIST, DIH]),
        with_restraints(GAS, &[DIH, DIST]),
        with_restraints(GAS, &[DIST, DIST]),
        with_restraints(GAS, &[MON]),
        with_restraints(
            GAS,
            &[&MON.replace("k_kcal_mol_rad2 = 0.0", "k_kcal_mol_rad2 = 0.1")],
        ),
        with_restraints(GAS, &[&DIST.replace("[0, 1]", "[1, 0]")]),
        with_restraints(GAS, &[&DIST.replace("[0, 1]", "[0, 2]")]),
        with_restraints(GAS, &[&DIST.replace("3.2", "3.25")]),
        with_restraints(GAS, &[&DIST.replace("2.0", "2.5")]),
        with_restraints(GAS, &[&format!("{DIST}\nhalf_width_angstrom = 0.1")]),
        with_restraints(GAS, &[DIFF]),
        with_restraints(GAS, &[&DIFF.replace("0.1", "0.2")]),
        // Same atoms and numbers, another kind.
        with_restraints(
            GAS,
            &[&DIFF.replace("distance_diff", "dihedral").replace(
                "target_angstrom = 0.5\nhalf_width_angstrom = 0.1\nk_kcal_mol_angstrom2 = 1.5",
                "target_deg = 0.5\nhalf_width_deg = 0.1\nk_kcal_mol_rad2 = 1.5",
            )],
        ),
        with_restraints(GAS, &[DIH]),
        with_restraints(GAS, &[&DIH.replace("60.0", "-60.0")]),
    ];
    let hashes: Vec<String> = variants.iter().map(|t| hash_of(t)).collect();
    for a in 0..hashes.len() {
        for b in a + 1..hashes.len() {
            assert_ne!(
                hashes[a], hashes[b],
                "variants {a} and {b} hash alike:\n{}\n---\n{}",
                variants[a], variants[b]
            );
        }
    }
}

/// R-3, D-3 (decision 5a): a checkpoint written under one umbrella window does not restart under another
/// (`CliError::Checkpoint`), nor without the restraints, but does with other `cv_every` and
/// `k_vir_atoms`.
#[test]
fn restart_refuses_other_restraints() {
    let t = with_restraints(GAS, &[DIST, DIH]);
    let first = tmp();
    run(&parse(&set(&t, "sampling", "n_steps", "10")), first.path()).unwrap();
    let ck = first.path().join("checkpoint.bin");
    for other in [
        with_restraints(GAS, &[&DIST.replace("3.2", "3.3"), DIH]),
        with_restraints(GAS, &[DIST]),
        GAS.to_string(),
    ] {
        let out = tmp();
        match run_from_checkpoint(&parse(&other), &ck, out.path()) {
            Err(CliError::Checkpoint(_)) => {}
            r => panic!("restart under other restraints: {r:?}"),
        }
    }
    let same = set(
        &set(&t, "output", "cv_every", "2"),
        "output",
        "k_vir_atoms",
        "[0]",
    );
    let out = tmp();
    let s = run_from_checkpoint(&parse(&same), &ck, out.path()).unwrap();
    assert_eq!(s.n_steps, 40);
}
