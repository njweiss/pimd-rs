//! The unit constants and imports of the generic ASE socket client (MILESTONE_13 "M13b: Required
//! tests" 3, static part; SPEC K-9, U-2, U-3, K-7).
//!
//! K-9: `crates/pimd-socket/scripts/ase_client.py` converts bohr ↔ Å and eV ↔ Eh with the U-2
//! constants only (never `ase.units`, which is CODATA 2014 by default) and takes its protocol
//! loops from `ipi_protocol.py` (no runtime dependency on `tests/`). The values are parsed from
//! the script text and compared bitwise with `pimd_core::units`; that the script uses them, and
//! not others, is checked numerically by `ase_client.rs` (1e-12 relative; a CODATA 2014 Hartree
//! moves energies by 8e-9 relative). Needs no Python, so it runs in the default `check.sh`.

use std::path::{Path, PathBuf};

use pimd_core::units::{BOHR_IN_ANGSTROM, HARTREE_IN_EV};

fn script() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("scripts/ase_client.py")
}

fn text() -> String {
    let path = script();
    std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// The value of `NAME = <float>` at the start of a line of `text`, required exactly once.
fn constant(text: &str, name: &str) -> f64 {
    let values: Vec<&str> = text
        .lines()
        .filter_map(|l| l.strip_prefix(name))
        .filter_map(|rest| rest.trim_start().strip_prefix('='))
        .map(|v| v.split('#').next().unwrap().trim())
        .collect();
    assert_eq!(
        values.len(),
        1,
        "`{name} = <float>` must be defined exactly once at the start of a line, found {values:?}"
    );
    values[0]
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("{name} = {:?}: {e}", values[0]))
}

/// K-9, U-2: `BOHR_IN_ANGSTROM` and `HARTREE_IN_EV` in crates/pimd-socket/scripts/ase_client.py
/// equal `pimd_core::units` bitwise.
#[test]
fn script_constants_equal_core_units_bitwise() {
    let text = text();
    for (name, want) in [
        ("BOHR_IN_ANGSTROM", BOHR_IN_ANGSTROM),
        ("HARTREE_IN_EV", HARTREE_IN_EV),
    ] {
        let got = constant(&text, name);
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "{name}: script {got:e} vs pimd_core::units {want:e}"
        );
    }
}

/// K-9, U-2: the script does not take units from ase: no `import ase.units`, `from ase.units …`,
/// `from ase import … units …`, and no `ase.units.` attribute.
#[test]
fn script_does_not_use_ase_units() {
    let text = text();
    let bad: Vec<&str> = text
        .lines()
        .filter(|l| {
            let t = l.trim_start();
            t.starts_with("from ase.units")
                || t.starts_with("import ase.units")
                || (t.starts_with("from ase import")
                    && t["from ase import".len()..]
                        .split([',', ' ', '(', ')'])
                        .any(|w| w == "units"))
        })
        .collect();
    assert!(
        bad.is_empty() && !text.contains("ase.units"),
        "the client must not take unit constants from ase.units (U-2): {bad:?}"
    );
}

/// K-9, K-7: the script loads its protocol loops from `ipi_protocol.py` (both `serve` and
/// `serve_batch` are named) and never refers to the `tests/` tree.
#[test]
fn script_imports_ipi_protocol_not_tests() {
    let text = text();
    assert!(
        text.contains("ipi_protocol.py"),
        "the client must load crates/pimd-socket/scripts/ipi_protocol.py"
    );
    let serve = text
        .match_indices(".serve")
        .any(|(i, _)| !text[i + ".serve".len()..].starts_with("_batch"));
    assert!(
        serve && text.contains(".serve_batch"),
        "the client must use ipi_protocol's `serve` and `serve_batch`"
    );
    for bad in ["tests/", "\"tests\"", "'tests'"] {
        assert!(
            !text.contains(bad),
            "the client must not depend on the tests tree (found {bad:?})"
        );
    }
}
