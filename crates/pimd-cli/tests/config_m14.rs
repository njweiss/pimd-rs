//! MILESTONE_14 required tests 4 (config): `[[restraints]]` parsing and the U-2/U-3 unit
//! conversions (decision 3a), `[output]` `cv_every` (default `stride` with restraints) and
//! `k_vir_atoms` (a list or "all", decision 4a), and rejections naming the key (`Parse` whose
//! message contains it, or `InvalidValue` whose field contains it; Q48). The atomic-unit values
//! are derived in the comments from the U-2 constants.

mod common;
mod m14_common;

use std::f64::consts::PI;

use common::{BASE, parse, remove, set};
use m14_common::{DIFF, DIH, DIST, GAS, MON, rejects, with_restraints};
use pimd_cli::Config;
use pimd_core::units::{BOHR_IN_ANGSTROM, HARTREE_IN_KCAL_PER_MOL};
use pimd_potentials::{Cv, Restraint};

/// Relative closeness to a few ulps (the conversion order is the implementer's choice).
fn close(a: f64, b: f64, what: &str) {
    assert!(
        (a - b).abs() <= 4.0 * f64::EPSILON * b.abs(),
        "{what}: {a} vs {b}"
    );
}

fn check(r: &Restraint, cv: Cv, target: f64, half_width: f64, k: f64, what: &str) {
    assert_eq!(r.cv, cv, "{what}: cv");
    close(r.target, target, &format!("{what}: target"));
    close(r.half_width, half_width, &format!("{what}: half_width"));
    close(r.k, k, &format!("{what}: k"));
}

/// U-2, U-3, R-1, R-2: every kind, in file order, converted to atomic units at parse time:
/// - lengths Å → bohr: x / 0.529177210903 (U-2 bohr);
/// - angles degrees → rad: x·π/180;
/// - k in kcal/(mol·Å²) → Eh/bohr²: ½ k x_Å² kcal/mol with x_Å = x_bohr·B (B = Å per bohr) and
///   1 Eh = 627.5094740631 kcal/mol (U-2) gives k·B²/627.5094740631;
/// - k in kcal/(mol·rad²) → Eh/rad²: k/627.5094740631;
/// - `half_width` omitted is 0 (harmonic); k = 0 is accepted (monitor only, R-4).
///
/// With restraints and no `cv_every`, `cv_every` defaults to `stride` (5); `k_vir_atoms` absent
/// is `None`.
#[test]
fn parses_all_kinds_with_units() {
    let c = parse(&with_restraints(GAS, &[DIST, DIFF, DIH, MON]));
    let (b, h) = (BOHR_IN_ANGSTROM, HARTREE_IN_KCAL_PER_MOL);
    assert_eq!(c.restraints.len(), 4);
    check(
        &c.restraints[0],
        Cv::Distance { a: 0, b: 1 },
        3.2 / b,
        0.0,
        2.0 * b * b / h,
        "distance",
    );
    check(
        &c.restraints[1],
        Cv::DistanceDiff {
            a: 0,
            b: 2,
            c: 1,
            d: 3,
        },
        0.5 / b,
        0.1 / b,
        1.5 * b * b / h,
        "distance_diff",
    );
    check(
        &c.restraints[2],
        Cv::Dihedral {
            a: 0,
            b: 1,
            c: 2,
            d: 3,
        },
        PI / 3.0,
        PI / 9.0,
        0.5 / h,
        "dihedral",
    );
    let m = &c.restraints[3];
    assert_eq!(
        m.cv,
        Cv::Dihedral {
            a: 3,
            b: 2,
            c: 1,
            d: 0
        }
    );
    assert_eq!(
        (m.target, m.half_width, m.k),
        (0.0, 0.0, 0.0),
        "monitor only"
    );
    assert_eq!(c.output.cv_every, Some(5), "default cv_every = stride");
    assert_eq!(c.output.k_vir_atoms, None);
}

/// U-3: negative targets (a distance difference) and a negative dihedral target convert as
/// above; `target_deg` beyond ±180° is accepted (δ is wrapped, R-2).
#[test]
fn negative_and_large_targets() {
    let diff = r#"kind = "distance_diff"
atoms = [0, 1, 2, 3]
target_angstrom = -0.75
k_kcal_mol_angstrom2 = 1.0"#;
    let dih = r#"kind = "dihedral"
atoms = [0, 1, 2, 3]
target_deg = -120.0
k_kcal_mol_rad2 = 1.0"#;
    let wide = r#"kind = "dihedral"
atoms = [0, 1, 2, 3]
target_deg = 270.0
k_kcal_mol_rad2 = 1.0"#;
    let c = parse(&with_restraints(GAS, &[diff, dih, wide]));
    close(
        c.restraints[0].target,
        -0.75 / BOHR_IN_ANGSTROM,
        "distance_diff target",
    );
    close(c.restraints[1].target, -2.0 * PI / 3.0, "dihedral target");
    close(c.restraints[2].target, 1.5 * PI, "dihedral target 270 deg");
}

/// E-10, R-1 (decisions 4a, 5a): `cv_every` as given; `k_vir_atoms` as a list (order kept) and "all"
/// (0 … N−1).
#[test]
fn output_keys() {
    let t = set(&with_restraints(GAS, &[DIST]), "output", "cv_every", "3");
    let c = parse(&set(&t, "output", "k_vir_atoms", "[3, 0]"));
    assert_eq!(c.output.cv_every, Some(3));
    assert_eq!(c.output.k_vir_atoms, Some(vec![3, 0]));
    let c = parse(&set(&t, "output", "k_vir_atoms", "\"all\""));
    assert_eq!(c.output.k_vir_atoms, Some(vec![0, 1, 2, 3]));
    let c = parse(&set(BASE, "output", "k_vir_atoms", "\"all\""));
    assert_eq!(c.output.k_vir_atoms, Some((0..32).collect::<Vec<usize>>()));
}

/// D-3, U-3 (decision 5a, unchanged existing configs): without `[[restraints]]`, `cv_every` and
/// `k_vir_atoms` the config has no restraints and `None` for both keys; `k_vir_atoms` alone is
/// fine without restraints (it needs none).
#[test]
fn existing_configs_unchanged() {
    for t in [GAS, BASE] {
        let c = parse(t);
        assert!(c.restraints.is_empty());
        assert_eq!(c.output.cv_every, None);
        assert_eq!(c.output.k_vir_atoms, None);
    }
    let c = parse(&set(GAS, "output", "k_vir_atoms", "[1]"));
    assert!(c.restraints.is_empty());
    assert_eq!(c.output.k_vir_atoms, Some(vec![1]));
    assert_eq!(c.output.cv_every, None);
}

/// R-1: `distance_diff` may share atoms between its two distances; restraints work with a cell.
#[test]
fn shared_atoms_and_periodic() {
    let shared = r#"kind = "distance_diff"
atoms = [0, 1, 0, 2]
target_angstrom = 0.0
k_kcal_mol_angstrom2 = 1.0"#;
    let c = parse(&with_restraints(GAS, &[shared]));
    assert_eq!(
        c.restraints[0].cv,
        Cv::DistanceDiff {
            a: 0,
            b: 1,
            c: 0,
            d: 2
        }
    );
    let periodic = r#"kind = "distance"
atoms = [0, 31]
target_angstrom = 3.0
k_kcal_mol_angstrom2 = 1.0"#;
    let c = parse(&with_restraints(BASE, &[periodic]));
    assert_eq!(c.restraints[0].cv, Cv::Distance { a: 0, b: 31 });
}

/// The restraint table `block` with line `key = …` replaced (or appended) by `line`.
fn edit(block: &str, key: &str, line: Option<&str>) -> String {
    let mut out: Vec<String> = block
        .lines()
        .filter(|l| !l.starts_with(&format!("{key} ")))
        .map(str::to_string)
        .collect();
    if let Some(l) = line {
        out.push(l.to_string());
    }
    out.join("\n")
}

fn rejects_block(block: &str, key: &str) {
    rejects(&with_restraints(GAS, &[block]), key);
    // Also when it is not the first restraint.
    rejects(&with_restraints(GAS, &[DIST, block]), key);
}

/// U-3, R-1 (decision 3a): unit keys of the other CV family, and unknown keys, are rejected naming the key.
#[test]
fn mismatched_unit_keys() {
    for (block, line, key) in [
        (DIST, "target_deg = 3.0", "target_deg"),
        (DIST, "half_width_deg = 3.0", "half_width_deg"),
        (DIST, "k_kcal_mol_rad2 = 3.0", "k_kcal_mol_rad2"),
        (DIFF, "target_deg = 3.0", "target_deg"),
        (DIFF, "half_width_deg = 3.0", "half_width_deg"),
        (DIFF, "k_kcal_mol_rad2 = 3.0", "k_kcal_mol_rad2"),
        (DIH, "target_angstrom = 3.0", "target_angstrom"),
        (DIH, "half_width_angstrom = 0.5", "half_width_angstrom"),
        (DIH, "k_kcal_mol_angstrom2 = 3.0", "k_kcal_mol_angstrom2"),
        (DIST, "frobnicate = 1", "frobnicate"),
    ] {
        rejects_block(&format!("{block}\n{line}"), key);
    }
    // A unit key of the wrong family instead of the right one.
    rejects_block(
        &edit(DIST, "target_angstrom", Some("target_deg = 3.2")),
        "target_deg",
    );
    rejects_block(
        &edit(DIH, "k_kcal_mol_rad2", Some("k_kcal_mol_angstrom2 = 0.5")),
        "k_kcal_mol_angstrom2",
    );
}

/// R-1, R-2, U-3: required keys `kind`, `atoms`, the family's target and force-constant keys; an unknown kind
/// is a `Parse` error.
#[test]
fn missing_and_unknown() {
    rejects_block(&edit(DIST, "kind", None), "kind");
    rejects_block(&edit(DIST, "atoms", None), "atoms");
    rejects_block(&edit(DIST, "target_angstrom", None), "target_angstrom");
    rejects_block(
        &edit(DIST, "k_kcal_mol_angstrom2", None),
        "k_kcal_mol_angstrom2",
    );
    rejects_block(&edit(DIH, "target_deg", None), "target_deg");
    rejects_block(&edit(DIH, "k_kcal_mol_rad2", None), "k_kcal_mol_rad2");
    let angle = edit(DIST, "kind", Some("kind = \"angle\""));
    assert!(matches!(
        Config::from_toml_str(&with_restraints(GAS, &[&angle])),
        Err(pimd_cli::CliError::Parse(_))
    ));
}

/// R-1, R-5: atom counts (2 for distance, 4 for distance_diff and dihedral), duplicates as R-1
/// forbids them, and indices ≥ n_atoms (4) name `atoms`.
#[test]
fn bad_atoms() {
    for (block, atoms) in [
        (DIST, "[0, 1, 2]"),
        (DIST, "[0]"),
        (DIST, "[]"),
        (DIFF, "[0, 1, 2]"),
        (DIFF, "[0, 1, 2, 3, 0]"),
        (DIH, "[0, 1, 2]"),
        (DIST, "[1, 1]"),
        (DIFF, "[0, 0, 1, 2]"),
        (DIFF, "[0, 1, 2, 2]"),
        (DIH, "[0, 1, 2, 1]"),
        (DIH, "[3, 1, 2, 3]"),
        (DIST, "[0, 4]"),
        (DIFF, "[0, 1, 2, 9]"),
        (DIH, "[0, 1, 2, 4]"),
    ] {
        rejects_block(
            &edit(block, "atoms", Some(&format!("atoms = {atoms}"))),
            "atoms",
        );
    }
}

/// R-2, R-5: k ≥ 0, half-width ≥ 0, all finite; dihedral half-width ≤ 180° (180° accepted).
#[test]
fn bad_parameters() {
    for (block, key, value) in [
        (DIST, "k_kcal_mol_angstrom2", "-1.0"),
        (DIST, "k_kcal_mol_angstrom2", "nan"),
        (DIST, "k_kcal_mol_angstrom2", "inf"),
        (DIH, "k_kcal_mol_rad2", "-0.5"),
        (DIH, "k_kcal_mol_rad2", "inf"),
        (DIFF, "half_width_angstrom", "-0.1"),
        (DIFF, "half_width_angstrom", "inf"),
        (DIH, "half_width_deg", "-1.0"),
        (DIH, "half_width_deg", "180.5"),
        (DIH, "half_width_deg", "nan"),
        (DIST, "target_angstrom", "nan"),
        (DIST, "target_angstrom", "-inf"),
        (DIH, "target_deg", "inf"),
    ] {
        rejects_block(&edit(block, key, Some(&format!("{key} = {value}"))), key);
    }
    let c = parse(&with_restraints(
        GAS,
        &[&edit(DIH, "half_width_deg", Some("half_width_deg = 180.0"))],
    ));
    close(c.restraints[0].half_width, PI, "180 deg");
}

/// E-10, R-1 (decisions 4a, 5a): `cv_every` ≥ 1 and only with `[[restraints]]` (Q48); `k_vir_atoms` non-empty,
/// distinct, every index < n_atoms, or exactly "all".
#[test]
fn bad_output_keys() {
    let t = with_restraints(GAS, &[DIST]);
    rejects(&set(&t, "output", "cv_every", "0"), "cv_every");
    rejects(&set(GAS, "output", "cv_every", "2"), "cv_every");
    for v in ["[]", "[4]", "[0, 7]", "[1, 1]", "\"some\"", "\"ALL\""] {
        rejects(&set(&t, "output", "k_vir_atoms", v), "k_vir_atoms");
        rejects(&set(GAS, "output", "k_vir_atoms", v), "k_vir_atoms");
    }
}

/// U-3, decision 5a: the other sections still parse as before with restraints present (the base
/// config minus `[output]` keys is still rejected the same way).
#[test]
fn other_rules_unchanged() {
    let t = with_restraints(GAS, &[DIST]);
    rejects(&remove(&t, "checkpoint_every"), "checkpoint_every");
    rejects(&set(&t, "sampling", "stride", "0"), "sampling.stride");
}
