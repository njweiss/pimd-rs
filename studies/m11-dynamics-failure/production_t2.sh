#!/usr/bin/env bash
# M11 tier 2 production (docs/experiments/m11-tier2-water.md), one GPU job at a time.
# Owner-approved matrix (2026-11-26): Δt 0.25 fs (PA-CMD by tier 1's rule), 4 segments per run,
# 2 replicas per main group, Q4 one run each at 300 K; lag grid 0.5 fs, n_lags 4001 throughout.
# Batched cueq f32 client, N = 64. Order: 300 K main, Q4, 150 K main (150 K PA-CMD last).
set -uo pipefail
cd "$(dirname "$0")/../.."
O=studies/m11-dynamics-failure/out/tier2/prod
CUEQ=(--python "pixi run -e ml .venv-cueq/bin/python" --client-args "--dtype float32 --backend cueq")
COMMON=(--n-mol 64 --segments 4 "${CUEQ[@]}")
# Sampling per Δt at the 0.5 fs lag grid: 100 fs decorrelation, 2 ps segments, 200 fs equilibration.
DT025=(--dt-fs 0.25 --stride 2 --decorr 400 --seg-steps 8000 --n-equil 800)
DT0125=(--dt-fs 0.125 --stride 4 --decorr 800 --seg-steps 16000 --n-equil 1600)
DT01=(--dt-fs 0.1 --stride 5 --decorr 1000 --seg-steps 20000 --n-equil 2000)
DT005=(--dt-fs 0.05 --stride 10 --decorr 2000 --seg-steps 40000 --n-equil 4000)
run() {  # dir, then run_water.py arguments
  local d="$O/$1"; shift
  if [ -f "$d/wall.txt" ] && grep -q 'rc 0' "$d/wall.txt"; then echo "$d done"; return 0; fi
  python3 studies/m11-dynamics-failure/run_water.py "$d" --mux "$@"
}
seed=2400
for r in 0 1; do
  run T300_classical_r$r --t 300 --p 1 --method classical "${DT025[@]}" --seed $((seed + 1 + 10 * r)) "${COMMON[@]}"
  run T300_rpmd_r$r --t 300 --p 64 --method rpmd "${DT025[@]}" --seed $((seed + 2 + 10 * r)) "${COMMON[@]}"
  run T300_trpmd_r$r --t 300 --p 64 --method trpmd "${DT025[@]}" --seed $((seed + 3 + 10 * r)) "${COMMON[@]}"
  run T300_pa-cmd_r$r --t 300 --p 64 --method pa-cmd "${DT01[@]}" --seed $((seed + 4 + 10 * r)) "${COMMON[@]}"
done
# Q4 sensitivities at 300 K (one run each).
run q4_T300_rpmd_P128 --t 300 --p 128 --method rpmd "${DT025[@]}" --seed 2441 "${COMMON[@]}"
run q4_T300_pa-cmd_P128 --t 300 --p 128 --method pa-cmd "${DT01[@]}" --seed 2442 "${COMMON[@]}"
run q4_T300_rpmd_dt0.125 --t 300 --p 64 --method rpmd "${DT0125[@]}" --seed 2443 "${COMMON[@]}"
run q4_T300_pa-cmd_om32000 --t 300 --p 64 --method pa-cmd --omega-cm 32000 "${DT005[@]}" --seed 2444 "${COMMON[@]}"
for r in 0 1; do
  run T150_classical_r$r --t 150 --p 1 --method classical "${DT025[@]}" --seed $((seed + 51 + 10 * r)) "${COMMON[@]}"
  run T150_rpmd_r$r --t 150 --p 128 --method rpmd "${DT025[@]}" --seed $((seed + 52 + 10 * r)) "${COMMON[@]}"
  run T150_trpmd_r$r --t 150 --p 128 --method trpmd "${DT025[@]}" --seed $((seed + 53 + 10 * r)) "${COMMON[@]}"
done
for r in 0 1; do
  run T150_pa-cmd_r$r --t 150 --p 128 --method pa-cmd "${DT005[@]}" --seed $((seed + 54 + 10 * r)) "${COMMON[@]}"
done
echo "production_t2.sh finished"
