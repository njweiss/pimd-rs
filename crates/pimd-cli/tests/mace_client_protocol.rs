//! The MACE socket client's i-PI protocol module (MILESTONE_12 required test 5, static part;
//! SPEC K-7: "imports its i-PI protocol loop from `crates/pimd-socket/scripts/ipi_protocol.py`
//! (no runtime dependency on `tests/`)").
//!
//! Static checks on the script texts; needs no torch, so not behind the `torch` feature. The
//! protocol behaviour of the module is checked against `SocketPotential` by
//! `crates/pimd-socket/tests/ipi_protocol_script.rs` (feature `long-validation`, pixi `ref`), and
//! the client end to end by the M10a `mace_client*.rs` tests (`CHECK_TORCH=1`).

use std::path::{Path, PathBuf};

fn script(rel: &str) -> (PathBuf, String) {
    let p = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join(rel);
    let t = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{}: {e}", p.display()));
    (p, t)
}

/// Lines of `text` that are not comments (a `#` at the start of the stripped line).
fn code_lines(text: &str) -> Vec<&str> {
    text.lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect()
}

/// K-7 (M12 test 5): `crates/pimd-socket/scripts/ipi_protocol.py` exists, defines `hdr`,
/// `connect`, `recvall` and `serve` at top level, and refers to no `tests/` path itself.
#[test]
fn protocol_module_exists_standalone() {
    let (p, t) = script("pimd-socket/scripts/ipi_protocol.py");
    for f in ["hdr", "connect", "recvall", "serve"] {
        assert!(
            t.lines().any(|l| l.starts_with(&format!("def {f}("))),
            "{}: no top-level `def {f}(`",
            p.display()
        );
    }
    let bad: Vec<&str> = code_lines(&t)
        .into_iter()
        .filter(|l| l.contains("tests/"))
        .collect();
    assert!(bad.is_empty(), "{}: refers to tests/: {bad:?}", p.display());
}

/// K-7 (M12 test 5): `crates/pimd-torch/scripts/mace_client.py` contains no `tests/` path
/// reference (nor the M5 `ipi_client` module) and loads `pimd-socket/scripts/ipi_protocol.py`.
#[test]
fn mace_client_imports_protocol_module() {
    let (p, t) = script("pimd-torch/scripts/mace_client.py");
    assert!(
        !t.contains("tests/"),
        "{}: still refers to a tests/ path",
        p.display()
    );
    assert!(
        !t.contains("ipi_client"),
        "{}: still refers to the M5 test client",
        p.display()
    );
    let code = code_lines(&t).join("\n");
    assert!(
        code.contains("pimd-socket/scripts/ipi_protocol.py")
            || (code.contains("pimd-socket") && code.contains("ipi_protocol.py")),
        "{}: does not load pimd-socket/scripts/ipi_protocol.py",
        p.display()
    );
}
