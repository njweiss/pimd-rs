//! `[potential]` `protocol` and `beads_per_batch` (MILESTONE_13 decision 2, "Clarifications
//! (M13a): TOML error naming", "M13a: Required tests" 5; SPEC K-8, K-1). The hash behaviour of
//! decision 3 is checked by restarts in `batch_run.rs`.
//!
//! Error naming: foreign or bad keys are `CliError::Parse` whose message contains the key name;
//! `beads_per_batch = 0` is exactly `InvalidValue { what: "potential.beads_per_batch", value: 0 }`.
//! Assumption (report): a `SocketBatch` config validates `address`, `n_clients` and `timeout_s`
//! exactly as the M5 `Socket` config does (same error kinds and names).

mod common;
mod m13_common;

use std::path::PathBuf;

use common::{BASE, parse, remove, set, water_toml};
use m13_common::batch_water_toml;
use pimd_cli::{CliError, Config, PotentialConfig};
use pimd_socket::Address;

const SOCK: &str = "unix:/tmp/pimd-m13.sock";

fn err(toml: &str) -> CliError {
    match Config::from_toml_str(toml) {
        Ok(c) => panic!("config accepted: {c:?}\n{toml}"),
        Err(e) => e,
    }
}

/// `Parse` whose message contains `key`.
fn parse_naming(toml: &str, key: &str) {
    match err(toml) {
        CliError::Parse(m) => assert!(m.contains(key), "Parse message {m:?} does not name {key}"),
        other => panic!("{key}: expected CliError::Parse naming it, got {other:?}"),
    }
}

/// Exactly `InvalidValue { what: field }`.
fn invalid(toml: &str, field: &str) {
    match err(toml) {
        CliError::InvalidValue { what, .. } => assert_eq!(what, field),
        other => panic!("{field}: expected InvalidValue, got {other:?}"),
    }
}

/// The LJ base config with an extra `[potential]` key.
fn lj_with(key: &str, value: &str) -> String {
    set(BASE, "potential", key, value)
}

/// The water config with `kind = "mace"` (a model path that does not exist; symbols given) and
/// an extra `[potential]` key.
fn mace_with(key: &str, value: &str) -> String {
    let w = water_toml(SOCK, 1);
    let start = w.find("kind = \"socket\"").unwrap();
    let end = w.find("[sampling]").unwrap();
    let mace =
        format!("kind = \"mace\"\nmodel = \"/nonexistent-pimd-m13/model.pt\"\n{key} = {value}\n\n");
    format!("{}{}{}", &w[..start], mace, &w[end..])
}

/// Decision 2: `protocol = "ipi"` given explicitly parses to the M5 `PotentialConfig::Socket`,
/// equal to the config without the key.
#[test]
fn protocol_ipi_is_socket() {
    let omitted = parse(&water_toml(SOCK, 3));
    let explicit = parse(&set(
        &water_toml(SOCK, 3),
        "potential",
        "protocol",
        "\"ipi\"",
    ));
    assert_eq!(
        explicit.potential,
        PotentialConfig::Socket {
            address: Address::Unix(PathBuf::from("/tmp/pimd-m13.sock")),
            n_clients: 3,
            timeout_s: 20.0,
        }
    );
    assert_eq!(explicit, omitted, "protocol = \"ipi\" == omitted");
}

/// Decision 2, K-8: `protocol = "batch"` parses to `PotentialConfig::SocketBatch` with the
/// socket fields as given and `beads_per_batch` `None` when absent, `Some(c)` when given
/// (including c > P = 4, used as min(c, P) by the server); a TCP address too.
#[test]
fn protocol_batch_is_socket_batch() {
    let c = parse(&batch_water_toml(SOCK, 2, None));
    assert_eq!(
        c.potential,
        PotentialConfig::SocketBatch {
            address: Address::Unix(PathBuf::from("/tmp/pimd-m13.sock")),
            n_clients: 2,
            timeout_s: 20.0,
            beads_per_batch: None,
        }
    );
    for bpb in [1usize, 3, 4, 10] {
        let c = parse(&batch_water_toml(SOCK, 1, Some(bpb)));
        assert_eq!(
            c.potential,
            PotentialConfig::SocketBatch {
                address: Address::Unix(PathBuf::from("/tmp/pimd-m13.sock")),
                n_clients: 1,
                timeout_s: 20.0,
                beads_per_batch: Some(bpb),
            }
        );
    }
    let t = set(
        &batch_water_toml("localhost:31415", 4, Some(2)),
        "potential",
        "timeout_s",
        "2.5",
    );
    assert_eq!(
        parse(&t).potential,
        PotentialConfig::SocketBatch {
            address: Address::Tcp("localhost:31415".to_string()),
            n_clients: 4,
            timeout_s: 2.5,
            beads_per_batch: Some(2),
        }
    );
    // Everything but [potential] is the same as the i-PI config.
    let ipi = parse(&water_toml(SOCK, 2));
    assert_eq!(c.system, ipi.system);
    assert_eq!(c.sampling, ipi.sampling);
    assert_eq!(c.output, ipi.output);
}

/// "Clarifications (M13a)": `beads_per_batch = 0` is
/// `InvalidValue { what: "potential.beads_per_batch", value: 0.0 }`; a negative or non-integer
/// value is a type error (`Parse`).
#[test]
fn beads_per_batch_zero_and_types() {
    match err(&batch_water_toml(SOCK, 1, Some(0))) {
        CliError::InvalidValue { what, value } => {
            assert_eq!(what, "potential.beads_per_batch");
            assert_eq!(value, 0.0);
        }
        other => panic!("beads_per_batch = 0: expected InvalidValue, got {other:?}"),
    }
    for v in ["-1", "2.5", "\"two\""] {
        let t = set(
            &batch_water_toml(SOCK, 1, None),
            "potential",
            "beads_per_batch",
            v,
        );
        assert!(
            matches!(err(&t), CliError::Parse(_)),
            "beads_per_batch = {v}"
        );
    }
}

/// "Clarifications (M13a)": `beads_per_batch` with `kind = "socket"` and `protocol = "ipi"` or
/// no `protocol` is `Parse` naming `beads_per_batch`.
#[test]
fn beads_per_batch_requires_batch_protocol() {
    let omitted = set(&water_toml(SOCK, 1), "potential", "beads_per_batch", "2");
    parse_naming(&omitted, "beads_per_batch");
    let ipi = set(&omitted, "potential", "protocol", "\"ipi\"");
    parse_naming(&ipi, "beads_per_batch");
}

/// "Clarifications (M13a)": `protocol` or `beads_per_batch` with `kind = "lj"` is `Parse`
/// naming that key (whatever the value, including the default "ipi").
#[test]
fn lj_rejects_socket_protocol_keys() {
    for v in ["\"ipi\"", "\"batch\""] {
        parse_naming(&lj_with("protocol", v), "protocol");
    }
    parse_naming(&lj_with("beads_per_batch", "2"), "beads_per_batch");
}

/// "Clarifications (M13a)": `protocol` or `beads_per_batch` with `kind = "mace"` is `Parse`
/// naming that key, with or without the feature `torch` (the key is foreign to the kind before
/// the model or the feature matter).
#[test]
fn mace_rejects_socket_protocol_keys() {
    for v in ["\"ipi\"", "\"batch\""] {
        parse_naming(&mace_with("protocol", v), "protocol");
    }
    parse_naming(&mace_with("beads_per_batch", "2"), "beads_per_batch");
}

/// "Clarifications (M13a)": an unknown `protocol` string (wrong case, near misses, empty) is
/// `Parse` naming `protocol`; a non-string value is `Parse`.
#[test]
fn unknown_protocol_rejected() {
    for v in ["\"IPI\"", "\"Batch\"", "\"batched\"", "\"socket\"", "\"\""] {
        let t = set(&water_toml(SOCK, 1), "potential", "protocol", v);
        parse_naming(&t, "protocol");
    }
    let t = set(&water_toml(SOCK, 1), "potential", "protocol", "1");
    assert!(matches!(err(&t), CliError::Parse(_)), "protocol = 1");
}

/// K-1 (assumption, report): the batched config validates the socket fields as M5 does:
/// `n_clients = 0` and bad `timeout_s` are `InvalidValue` naming the field, a missing field or a
/// malformed address is `Parse`, and LJ parameters are rejected.
#[test]
fn socket_batch_fields_validated() {
    let b = || batch_water_toml(SOCK, 2, Some(2));
    invalid(
        &set(&b(), "potential", "n_clients", "0"),
        "potential.n_clients",
    );
    for v in ["0.0", "-1.0", "nan", "inf", "1e10"] {
        invalid(
            &set(&b(), "potential", "timeout_s", v),
            "potential.timeout_s",
        );
    }
    for key in ["address", "n_clients", "timeout_s"] {
        assert!(
            matches!(err(&remove(&b(), key)), CliError::Parse(_)),
            "missing {key}"
        );
    }
    for v in ["\"\"", "\"localhost\"", "\"unix:\""] {
        assert!(
            matches!(
                err(&set(&b(), "potential", "address", v)),
                CliError::Parse(_)
            ),
            "address = {v}"
        );
    }
    assert!(matches!(
        err(&set(&b(), "potential", "epsilon_kelvin", "35.6")),
        CliError::Parse(_)
    ));
}
