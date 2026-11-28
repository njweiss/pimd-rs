//! Orthorhombic `pimd-traj --box-angstrom Lx,Ly,Lz` (MILESTONE_12 required test 4; SPEC C-1,
//! C-2, C-3; brief "Clarifications": `L` or `Lx,Ly,Lz`, `Lattice="Lx 0 0 0 Ly 0 0 0 Lz"`, per-axis
//! minimum image, make-whole offsets and wrap shifts −floor(c_d/L_d)·L_d).
//!
//! The M9b rules (QUESTIONS.md Q40, `traj.rs` module doc) with L_d per axis. Inputs are multiples
//! of 0.25 Å, so every expected number is exact in f64; expected values are derived by hand below.

#![allow(clippy::needless_range_loop)]

mod traj_common;

use traj_common::*;

/// Symbols and bead half-offsets δ (bead 0 at c − δ, bead 1 at c + δ; P = 2) of the six atoms.
const ATOMS: [(&str, [f64; 3]); 6] = [
    ("O", [0.25, 0.0, 0.0]),
    ("H", [0.0, 0.25, 0.0]),
    ("H", [0.0, 0.0, 0.25]),
    ("F", [0.25, 0.0, 0.0]),
    ("O", [0.0, 0.25, 0.0]),
    ("H", [0.0, 0.0, 0.25]),
];

/// Input centroids (unwrapped), Å. Frame 1 (step 10):
/// - A = atoms 0 (7.75, 5, 6), 1 (0.5, 5, 6): split across x. d_x = −7.25 → C-2 with L_x = 8:
///   0.75 < 1.6, bonded; offset of 1: −floor(−7.25/8 + 1/2)·8 = +8 in x.
/// - B = atoms 2 (4, 9.75, 6), 3 (4, 0.5, 6): split across y. d_y = −9.25 → L_y = 10: 0.75;
///   offset of 3: −floor(−0.925 + 0.5)·10 = +10 in y. (With L_x = 8 for y the offset would be
///   +8.)
/// - C = atoms 4 (2, 2, 11.75), 5 (2, 2, 0.25): split across z. d_z = −11.5 → L_z = 12: 0.5;
///   offset of 5: −floor(−0.958 + 0.5)·12 = +12 in z. (With L_x = 8 for z: −11.5 → −3.5, not
///   bonded.)
/// - Atoms of different molecules are more than 5.7 Å apart under the C-2 minimum image (closest
///   pair: atoms 1 and 3, |(3.5, −4.5, 0)| = 5.70).
///
/// Frame 2 (step 20): A + (1, 0, 0), B + (0, 0.5, 0), C + (0, 0, −12.25).
const FRAME1: [[f64; 3]; 6] = [
    [7.75, 5.0, 6.0],
    [0.5, 5.0, 6.0],
    [4.0, 9.75, 6.0],
    [4.0, 0.5, 6.0],
    [2.0, 2.0, 11.75],
    [2.0, 2.0, 0.25],
];
const FRAME2: [[f64; 3]; 6] = [
    [8.75, 5.0, 6.0],
    [1.5, 5.0, 6.0],
    [4.0, 10.25, 6.0],
    [4.0, 1.0, 6.0],
    [2.0, 2.0, -0.5],
    [2.0, 2.0, -12.0],
];

/// Per-atom total shift (make-whole offset + molecule wrap), Å:
/// - frame 1: roots 0 (7.75, 5, 6), 2 (4, 9.75, 6), 4 (2, 2, 11.75) lie in [0, 8) × [0, 10) ×
///   [0, 12): wrap 0; totals = offsets.
/// - frame 2: root 0 at x = 8.75 → −floor(8.75/8)·8 = −8 (x); root 2 at y = 10.25 →
///   −floor(1.025)·10 = −10 (y); root 4 at z = −0.5 → −floor(−0.5/12)·12 = +12 (z).
///   (With L_x = 8 for every axis: root 2 → −8 in y, root 4 → +8 in z.)
const SHIFTS: [[[f64; 3]; 6]; 2] = [
    [
        [0.0, 0.0, 0.0],
        [8.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 10.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 12.0],
    ],
    [
        [-8.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, -10.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 12.0],
        [0.0, 0.0, 24.0],
    ],
];

/// The default (centroid) output with `--box-angstrom 8,10,12`: FRAME + SHIFTS, by hand.
const CENTROIDS_8_10_12: &str = concat!(
    "6\n",
    "step=10 Lattice=\"8 0 0 0 10 0 0 0 12\" pbc=\"T T T\" Properties=species:S:1:pos:R:3\n",
    "O 7.75 5 6\n",
    "H 8.5 5 6\n",
    "H 4 9.75 6\n",
    "F 4 10.5 6\n",
    "O 2 2 11.75\n",
    "H 2 2 12.25\n",
    "6\n",
    "step=20 Lattice=\"8 0 0 0 10 0 0 0 12\" pbc=\"T T T\" Properties=species:S:1:pos:R:3\n",
    "O 0.75 5 6\n",
    "H 1.5 5 6\n",
    "H 4 0.25 6\n",
    "F 4 1 6\n",
    "O 2 2 11.5\n",
    "H 2 2 12\n",
);

/// `--no-wrap --box-angstrom 8,10,12`: the raw centroids with the lattice.
const NO_WRAP_8_10_12: &str = concat!(
    "6\n",
    "step=10 Lattice=\"8 0 0 0 10 0 0 0 12\" pbc=\"T T T\" Properties=species:S:1:pos:R:3\n",
    "O 7.75 5 6\n",
    "H 0.5 5 6\n",
    "H 4 9.75 6\n",
    "F 4 0.5 6\n",
    "O 2 2 11.75\n",
    "H 2 2 0.25\n",
    "6\n",
    "step=20 Lattice=\"8 0 0 0 10 0 0 0 12\" pbc=\"T T T\" Properties=species:S:1:pos:R:3\n",
    "O 8.75 5 6\n",
    "H 1.5 5 6\n",
    "H 4 10.25 6\n",
    "F 4 1 6\n",
    "O 2 2 -0.5\n",
    "H 2 2 -12\n",
);

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Bead j ∈ {0, 1} of atom i at centroid `c`.
fn bead(i: usize, j: usize, c: [f64; 3]) -> [f64; 3] {
    if j == 0 {
        sub(c, ATOMS[i].1)
    } else {
        add(c, ATOMS[i].1)
    }
}

/// The two-frame `trajectory.xyz` (P = 2, N = 6, bead-major).
fn input() -> String {
    let frames: Vec<InFrame> = [(10, FRAME1), (20, FRAME2)]
        .iter()
        .map(|(step, c)| {
            let rows = (0..2)
                .flat_map(|j| (0..6).map(move |i| (ATOMS[i].0, bead(i, j, c[i]))))
                .collect();
            (*step, rows)
        })
        .collect();
    trajectory_text(2, 6, &frames)
}

/// C-2, C-3 (M12 test 4): `--box-angstrom 8,10,12` on the hand-written 2-frame input gives byte for
/// byte the hand-derived centroid output: `Lattice="8 0 0 0 10 0 0 0 12" pbc="T T T"`, molecules
/// split across x, y and z made whole with per-axis offsets (+8 x, +10 y, +12 z), each molecule
/// wrapped by −floor(c_d/L_d)·L_d per axis.
#[test]
fn orthorhombic_centroids_byte_for_byte() {
    let d = tmp();
    let inp = write(d.path(), "trajectory.xyz", &input());
    let got = convert(
        &[&inp],
        &d.path().join("o.extxyz"),
        &["--box-angstrom", "8,10,12"],
    );
    assert_eq!(got, CENTROIDS_8_10_12);
}

/// C-3 (M12 test 4): with `--beads`, every bead of atom i moves by the same per-atom shift as its
/// centroid (SHIFTS, by hand): ring polymers and molecules are not split, bead index column 0, 1.
#[test]
fn orthorhombic_beads_use_per_atom_shifts() {
    let d = tmp();
    let inp = write(d.path(), "trajectory.xyz", &input());
    let out = convert(
        &[&inp],
        &d.path().join("b.extxyz"),
        &["--beads", "--box-angstrom", "8,10,12"],
    );
    let frames = read_extxyz(&out);
    assert_eq!(frames.len(), 2);
    for (f, (step, c)) in [(10, FRAME1), (20, FRAME2)].iter().enumerate() {
        assert_eq!(frames[f].step(), *step);
        assert_eq!(
            frames[f].comment,
            format!(
                "step={step} Lattice=\"8 0 0 0 10 0 0 0 12\" pbc=\"T T T\" \
                 Properties=species:S:1:pos:R:3:bead:I:1"
            )
        );
        assert_eq!(frames[f].rows.len(), 12);
        for j in 0..2 {
            for i in 0..6 {
                let (sym, x, b) = &frames[f].rows[j * 6 + i];
                assert_eq!(sym, ATOMS[i].0);
                assert_eq!(*b, Some(j));
                assert_eq!(
                    *x,
                    add(bead(i, j, c[i]), SHIFTS[f][i]),
                    "frame {f}, bead {j}, atom {i}"
                );
            }
        }
    }
}

/// C-1 (M12 test 4): `--no-wrap` with an orthorhombic box writes the raw centroids and the orthorhombic
/// lattice; a non-integer box is written with `{}` (`8.5,10,12.25` → `Lattice="8.5 0 0 0 10 0 0 0
/// 12.25"`).
#[test]
fn orthorhombic_no_wrap_and_lattice_text() {
    let d = tmp();
    let inp = write(d.path(), "trajectory.xyz", &input());
    let got = convert(
        &[&inp],
        &d.path().join("n.extxyz"),
        &["--no-wrap", "--box-angstrom", "8,10,12"],
    );
    assert_eq!(got, NO_WRAP_8_10_12);
    let got = convert(
        &[&inp],
        &d.path().join("m.extxyz"),
        &["--no-wrap", "--box-angstrom", "8.5,10,12.25"],
    );
    let want = NO_WRAP_8_10_12.replace(
        "Lattice=\"8 0 0 0 10 0 0 0 12\"",
        "Lattice=\"8.5 0 0 0 10 0 0 0 12.25\"",
    );
    assert_eq!(got, want);
}

/// C-2, C-3 (M12 test 4: "`L` (cubic, byte-identical to M9b)"): `--box-angstrom 10,10,10` gives exactly
/// the M9b test 1 outputs of `--box-angstrom 10` (centroids, `--beads`, `--every 2`,
/// `--no-wrap`), which remain hand-written in `traj_common`.
#[test]
fn equal_lengths_match_cubic_m9b_outputs() {
    let d = tmp();
    let inp = write(d.path(), "trajectory.xyz", INPUT);
    for (name, args, want) in VARIANTS {
        if !args.contains(&BOX) {
            continue;
        }
        let a: Vec<&str> = args
            .iter()
            .map(|&x| if x == BOX { "10,10,10" } else { x })
            .collect();
        let got = convert(&[&inp], &d.path().join(format!("{name}.extxyz")), &a);
        assert_eq!(got, want, "{name} with 10,10,10");
    }
}

/// C-1 (M12 test 4: "malformed strings … fail cleanly"): wrong counts, zero, negative, NaN, infinite,
/// empty parts and non-numbers are errors (non-zero exit, not a panic, message on stderr), and no
/// output file is left.
#[test]
fn malformed_box_strings_fail_cleanly() {
    let d = tmp();
    let inp = write(d.path(), "trajectory.xyz", &input());
    for b in [
        "8,10",
        "8,10,12,14",
        "8,0,12",
        "8,-1,12",
        "8,NaN,12",
        "8,inf,12",
        "8,,12",
        "8,10,",
        ",8,10",
        "a,b,c",
        "",
    ] {
        let out = d.path().join("bad.extxyz");
        let o = run_traj(&[&inp], &out, &["--box-angstrom", b]);
        expect_clean_failure(&o, &format!("--box-angstrom {b:?}"));
        assert!(!out.exists(), "--box-angstrom {b:?}: output left behind");
    }
}
