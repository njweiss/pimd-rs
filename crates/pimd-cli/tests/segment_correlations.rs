//! Per-segment correlation output, `[output] segment_correlations` (MILESTONE_12 required test 2;
//! SPEC Y-4, D-3; brief "Clarifications": file names, header, one row per closed segment,
//! `segment` from 0, `step` = production step at the segment end, values with `{}`, flushed on
//! checkpoint and at the end, outside the config hash, `Parse` without `[dynamics]`).
//!
//! Expectations: the per-segment C_seg of the plain-loop reference cycles (`dyn_common::
//! reference_dynamics`, `pacmd_common::reference_pacmd`: hand-written Y-3/Y-4, independent of
//! `CentroidCorrelation`); the mean and σ over the rows computed here (`dyn_common::mean_sem`,
//! Y-4); the run itself, repeated, at 4 threads and through a restart (D-3); FNV-1a of the M7a
//! outputs written by `pimd-rs` at e6008c9.
#![allow(clippy::needless_range_loop)]

mod common;
mod dyn_common;
mod m12_common;
mod pacmd_common;

use std::path::Path;

use common::{bytes, parse, pool, read_csv, set, text, tmp};
use dyn_common::{BOX8, CLUSTER, DYN_RPMD, DYN_TRPMD, fnv1a, mean_sem, reference_dynamics};
use m12_common::assert_concatenates;
use pacmd_common::{
    CLUSTER_RPMD_FNV1A_E6008C9, CLUSTER_TRPMD_FNV1A_E6008C9, DYN_PACMD, reference_pacmd,
};
use pimd_cli::{CliError, Config, Correlations, RunSummary, run, run_from_checkpoint};

const VV: &str = "segment_c_vv.csv";
const XX: &str = "segment_c_xx.csv";

fn with(base: &str, dynamics: &str) -> String {
    format!("{base}{dynamics}")
}

fn on(toml: &str) -> String {
    set(toml, "output", "segment_correlations", "true")
}

fn off(toml: &str) -> String {
    set(toml, "output", "segment_correlations", "false")
}

fn run_in(cfg: &Config, dir: &Path, threads: usize) -> RunSummary {
    pool(threads).install(|| run(cfg, dir)).unwrap()
}

fn max_abs(v: &[Vec<f64>]) -> f64 {
    v.iter().flatten().fold(0.0, |m, x| m.max(x.abs()))
}

/// The header of a segment file with `n_lags` lags (brief "Clarifications").
fn header(n_lags: usize) -> String {
    let lags: Vec<String> = (0..n_lags).map(|k| format!("lag_{k}")).collect();
    format!("segment,step,{}", lags.join(","))
}

/// Rows of a segment file: (segment, step, values), checking the header and that every value is
/// written with `{}` (re-formatting the parsed number gives the same text).
fn segment_rows(path: &Path, n_lags: usize) -> Vec<(usize, usize, Vec<f64>)> {
    let (h, rows) = read_csv(path);
    assert_eq!(h, header(n_lags), "{}: header", path.display());
    rows.iter()
        .map(|r| {
            assert_eq!(r.len(), 2 + n_lags, "{}: row {r:?}", path.display());
            let v = r[2..]
                .iter()
                .map(|x| {
                    let f: f64 = x.parse().unwrap();
                    assert_eq!(format!("{f}"), *x, "not written with {{}}: {x}");
                    f
                })
                .collect();
            (r[0].parse().unwrap(), r[1].parse().unwrap(), v)
        })
        .collect()
}

/// Checks a segment file against the reference C_seg rows (1e-12 relative to the largest |C|),
/// its numbering and steps, and its column means and σ against correlations.csv columns
/// `mean_col` and `mean_col + 1` (1e-12 and 1e-9 relative to the largest value).
fn check_file(dir: &Path, name: &str, want: &[Vec<f64>], cycle: usize, mean_col: usize) {
    let n_lags = want[0].len();
    let rows = segment_rows(&dir.join(name), n_lags);
    assert_eq!(rows.len(), want.len(), "{name}: one row per segment");
    let scale = max_abs(want);
    for (s, ((seg, step, v), w)) in rows.iter().zip(want).enumerate() {
        assert_eq!(*seg, s, "{name}: segment numbering");
        assert_eq!(*step, (s + 1) * cycle, "{name}: step at the segment end");
        for k in 0..n_lags {
            assert!(
                (v[k] - w[k]).abs() <= 1e-12 * scale,
                "{name}[{s}][{k}]: {:e} vs C_seg {:e}",
                v[k],
                w[k]
            );
        }
    }
    let got: Vec<Vec<f64>> = rows.into_iter().map(|r| r.2).collect();
    let (mean, sem) = mean_sem(&got);
    let (_, corr) = read_csv(&dir.join("correlations.csv"));
    let col = |r: &Vec<String>, c: usize| r[c].parse::<f64>().unwrap();
    let ms = mean.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    let ss = sem.iter().fold(0.0f64, |m, x| m.max(x.abs()));
    for k in 0..n_lags {
        let (cm, cs) = (col(&corr[k], mean_col), col(&corr[k], mean_col + 1));
        assert!(
            (mean[k] - cm).abs() <= 1e-12 * ms,
            "{name}: column mean [{k}] {:e} vs correlations.csv {cm:e}",
            mean[k]
        );
        assert!(
            (sem[k] - cs).abs() <= 1e-9 * ss,
            "{name}: column σ [{k}] {:e} vs correlations.csv {cs:e}",
            sem[k]
        );
    }
}

/// Y-4 (M12 test 2): with `segment_correlations = true`, gas-phase TRPMD, RPMD and PA-CMD runs of
/// the 8-atom cluster (3 cycles of 6 + 12 steps, 4 lags) write segment_c_vv.csv and
/// segment_c_xx.csv: one row per segment equal to the reference C_seg of v̄ and q̄ (1e-12), and
/// their column means and σ (n − 1, over √n) equal the correlations.csv columns c_vv_au,
/// c_vv_sem_au and c_xx_bohr2, c_xx_sem_bohr2 (1e-12, 1e-9).
#[test]
fn gas_phase_rows_match_reference_segments() {
    for (dynamics, pacmd) in [(DYN_TRPMD, false), (DYN_RPMD, false), (DYN_PACMD, true)] {
        let cfg = parse(&on(&with(CLUSTER, dynamics)));
        assert!(cfg.output.segment_correlations, "parsed flag");
        let dy = cfg.dynamics.clone().unwrap();
        let cycle = dy.decorrelation_steps + dy.segment_steps;
        let dir = tmp();
        run_in(&cfg, dir.path(), 1);
        let want = if pacmd {
            reference_pacmd(&cfg)
        } else {
            reference_dynamics(&cfg)
        };
        assert_eq!(want.cvv_seg.len(), 3);
        check_file(dir.path(), VV, &want.cvv_seg, cycle, 2);
        check_file(dir.path(), XX, &want.cxx_seg, cycle, 6);
    }
}

/// Y-4 (M12 test 2, "segment_c_xx.csv only when config.system.cell.is_none()"): the periodic
/// 8-atom box (`BOX8`, TRPMD) writes segment_c_vv.csv equal to the reference C_seg of v̄, its
/// column mean and σ equal to correlations.csv, and no segment_c_xx.csv.
#[test]
fn periodic_run_writes_no_xx_file() {
    let cfg = parse(&on(&with(BOX8, DYN_TRPMD)));
    let dy = cfg.dynamics.clone().unwrap();
    let dir = tmp();
    run_in(&cfg, dir.path(), 1);
    let want = reference_dynamics(&cfg);
    check_file(
        dir.path(),
        VV,
        &want.cvv_seg,
        dy.decorrelation_steps + dy.segment_steps,
        2,
    );
    assert!(
        !dir.path().join(XX).exists(),
        "segment_c_xx.csv written with a cell"
    );
}

/// D-3 (M12 test 2): the segment files are byte-identical when the run is repeated and at 4
/// threads.
#[test]
fn segment_files_are_deterministic() {
    let cfg = parse(&on(&with(CLUSTER, DYN_TRPMD)));
    let (a, b, c) = (tmp(), tmp(), tmp());
    run_in(&cfg, a.path(), 1);
    run_in(&cfg, b.path(), 1);
    run_in(&cfg, c.path(), 4);
    for f in [VV, XX] {
        let fa = bytes(&a.path().join(f));
        assert_eq!(fa, bytes(&b.path().join(f)), "{f}: repeat");
        assert_eq!(fa, bytes(&c.path().join(f)), "{f}: 4 threads");
    }
}

/// Y-4, D-3 (M12 test 2, restart): 4 cycles uninterrupted versus 2 cycles → checkpoint → 2 more:
/// segment_c_vv.csv and segment_c_xx.csv of the two legs concatenate (leg 2 without its header)
/// to the uninterrupted files byte for byte (segments numbered globally, rows of leg 2 only for
/// segments after the checkpoint). TRPMD and PA-CMD.
#[test]
fn restart_splits_segment_files() {
    for dynamics in [DYN_TRPMD, DYN_PACMD] {
        let full_t = set(&on(&with(CLUSTER, dynamics)), "sampling", "n_steps", "72");
        let half_t = set(&full_t, "sampling", "n_steps", "36");
        let (full, leg1, leg2) = (tmp(), tmp(), tmp());
        run_in(&parse(&full_t), full.path(), 1);
        run_in(&parse(&half_t), leg1.path(), 1);
        pool(1)
            .install(|| {
                run_from_checkpoint(
                    &parse(&full_t),
                    &leg1.path().join("checkpoint.bin"),
                    leg2.path(),
                )
            })
            .unwrap();
        for f in [VV, XX] {
            assert_concatenates(full.path(), leg1.path(), leg2.path(), f);
        }
        assert_eq!(
            bytes(&leg2.path().join("checkpoint.bin")),
            bytes(&full.path().join("checkpoint.bin"))
        );
    }
}

/// Y-4 (M12 test 2: "outside the config hash (a checkpoint written with `false` restarts with
/// `true` and vice versa)"): a 2-cycle run with the flag off restarts with it on (leg 2's
/// segment_c_vv.csv / segment_c_xx.csv hold exactly the uninterrupted file's rows of segments 2
/// and 3), and one with it on restarts with it off (leg 2 writes no segment file); in both cases
/// the final checkpoint.bin and correlations.csv equal the uninterrupted run's, and the run.log
/// `config hash` lines of the on and off runs agree.
#[test]
fn flag_is_outside_config_hash() {
    let full_t = set(&on(&with(CLUSTER, DYN_TRPMD)), "sampling", "n_steps", "72");
    let full = tmp();
    run_in(&parse(&full_t), full.path(), 1);
    for (first, second) in [(off(&full_t), on(&full_t)), (on(&full_t), off(&full_t))] {
        let (leg1, leg2) = (tmp(), tmp());
        run_in(
            &parse(&set(&first, "sampling", "n_steps", "36")),
            leg1.path(),
            1,
        );
        pool(1)
            .install(|| {
                run_from_checkpoint(
                    &parse(&second),
                    &leg1.path().join("checkpoint.bin"),
                    leg2.path(),
                )
            })
            .unwrap_or_else(|e| panic!("restart across segment_correlations refused: {e:?}"));
        for f in ["checkpoint.bin", "correlations.csv"] {
            assert_eq!(
                bytes(&leg2.path().join(f)),
                bytes(&full.path().join(f)),
                "{f}"
            );
        }
        let second_on = parse(&second).output.segment_correlations;
        for f in [VV, XX] {
            let p = leg2.path().join(f);
            if second_on {
                let full_text = text(&full.path().join(f));
                let want: Vec<&str> = full_text.lines().skip(3).collect(); // header + segments 0, 1
                let got_text = text(&p);
                let got: Vec<&str> = got_text.lines().skip(1).collect();
                assert_eq!(got, want, "{f}: leg 2 rows");
            } else {
                assert!(!p.exists(), "{f} written with segment_correlations = false");
            }
        }
    }
    let hash = |t: &str| {
        let d = tmp();
        run_in(&parse(t), d.path(), 1);
        text(&d.path().join("run.log"))
            .lines()
            .find(|l| l.starts_with("config hash"))
            .unwrap()
            .to_string()
    };
    assert_eq!(hash(&on(&full_t)), hash(&off(&full_t)));
}

/// Y-4 (M12 test 2: "`segment_correlations = false` (default) writes no `segment_c_*.csv` and
/// leaves `e6008c9` hashes untouched"): the M7a TRPMD and RPMD cluster runs, with the key absent,
/// `false` and `true`, write checkpoint.bin, segments.csv and correlations.csv whose FNV-1a equal
/// the e6008c9 values (the flag is output only); only `true` writes segment files, and the
/// default parses as `false`.
#[test]
fn default_off_and_m7a_outputs_unchanged() {
    for (dynamics, want) in [
        (DYN_TRPMD, CLUSTER_TRPMD_FNV1A_E6008C9),
        (DYN_RPMD, CLUSTER_RPMD_FNV1A_E6008C9),
    ] {
        let base = with(CLUSTER, dynamics);
        assert!(!parse(&base).output.segment_correlations, "default");
        for (toml, writes) in [
            (base.clone(), false),
            (off(&base), false),
            (on(&base), true),
        ] {
            let dir = tmp();
            run_in(&parse(&toml), dir.path(), 1);
            for (f, w) in ["checkpoint.bin", "segments.csv", "correlations.csv"]
                .iter()
                .zip(want)
            {
                assert_eq!(
                    fnv1a(&bytes(&dir.path().join(f))),
                    w,
                    "{f} (writes {writes})"
                );
            }
            for f in [VV, XX] {
                assert_eq!(dir.path().join(f).exists(), writes, "{f} (writes {writes})");
            }
            let names: Vec<String> = std::fs::read_dir(dir.path())
                .unwrap()
                .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
                .filter(|n| n.starts_with("segment_c_"))
                .collect();
            assert_eq!(names.len(), if writes { 2 } else { 0 }, "{names:?}");
        }
    }
}

/// Y-4 (M12 brief "Clarifications"): `segment_correlations = true` without `[dynamics]` is
/// `CliError::Parse` naming `segment_correlations` (M4 neon `BASE` and the gas-phase cluster);
/// `false` without `[dynamics]` parses; a non-boolean value is `Parse`.
#[test]
fn flag_needs_dynamics() {
    for base in [common::BASE, CLUSTER] {
        match Config::from_toml_str(&on(base)) {
            Err(CliError::Parse(msg)) => assert!(
                msg.contains("segment_correlations"),
                "{msg:?} does not name segment_correlations"
            ),
            other => panic!("segment_correlations without [dynamics]: {other:?}"),
        }
        assert!(!parse(&off(base)).output.segment_correlations);
        let bad = set(base, "output", "segment_correlations", "\"yes\"");
        assert!(
            matches!(Config::from_toml_str(&bad), Err(CliError::Parse(_))),
            "non-boolean segment_correlations accepted"
        );
    }
    let ok = parse(&on(&with(CLUSTER, DYN_RPMD)));
    assert!(ok.output.segment_correlations);
}

/// Y-4 (M12 test 2): the summary's correlations are unchanged by the flag (bitwise), so the file
/// is pure output.
#[test]
fn summary_unchanged_by_flag() {
    let bits = |c: &Option<Correlations>| {
        let c = c.as_ref().unwrap();
        c.c_vv
            .iter()
            .chain(&c.c_vv_sem)
            .chain(&c.diffusion)
            .chain(&c.c_xx.as_ref().unwrap().0)
            .map(|x| x.to_bits())
            .collect::<Vec<_>>()
    };
    let base = with(CLUSTER, DYN_TRPMD);
    let (a, b) = (tmp(), tmp());
    let sa = run_in(&parse(&base), a.path(), 1);
    let sb = run_in(&parse(&on(&base)), b.path(), 1);
    assert_eq!(bits(&sa.correlations), bits(&sb.correlations));
    assert_eq!(sa.mean_e_vir.to_bits(), sb.mean_e_vir.to_bits());
}
