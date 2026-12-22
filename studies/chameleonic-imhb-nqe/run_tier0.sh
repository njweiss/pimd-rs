#!/usr/bin/env bash
# Resumable Tier 0 runner for studies/chameleonic-imhb-nqe.
#
# Usage (from repository root):
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh <bench|bench-solvated|0a|0b> [mace24|mace23s|aimnet2]
#
# Examples:
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh bench mace24
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh bench-solvated mace24
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh 0a mace24
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh 0a aimnet2
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh 0a mace23s
#   ./studies/chameleonic-imhb-nqe/run_tier0.sh 0b mace24
set -euo pipefail
cd "$(dirname "$0")/../.."

STAGE="${1:?usage: $0 <bench|bench-solvated|0a|0b> [mace24|mace23s|aimnet2]}"
MODEL="${2:-mace24}"
STUDY="studies/chameleonic-imhb-nqe"
ENGINE="target/release/pimd-rs"

if [ ! -x "$ENGINE" ]; then
  echo "==> Building release pimd-rs (default features, no torch needed for socket backend)"
  cargo build --release -p pimd-cli --bin pimd-rs
fi

if [ ! -f "$STUDY/out/start/hap/closed.xyz" ]; then
  echo "ERROR: starting geometries missing under $STUDY/out/start/." >&2
  echo "Run build_geometries.py first." >&2
  exit 1
fi

extract_field() {
  # Reads `key = value` from a TOML file (strips quotes and spaces).
  local file="$1" key="$2"
  awk -F'=' -v k="$key" '
    $1 ~ "^[[:space:]]*" k "[[:space:]]*$" {
      v = $2
      sub(/#.*/, "", v)
      gsub(/^[[:space:]"]+|[[:space:]"]+$/, "", v)
      print v
      exit
    }
  ' "$file"
}

is_complete() {
  local out="$1" n_steps="$2"
  [ -f "$out/observables.csv" ] || return 1
  local last_step
  last_step=$(tail -n 1 "$out/observables.csv" | cut -d',' -f1)
  [ "$last_step" = "$n_steps" ]
}

start_client() {
  local cfg="$1" addr="$2" log="$3"
  case "$MODEL" in
    mace24)
      pixi run -e ml .venv-cueq/bin/python crates/pimd-torch/scripts/mace_client.py \
        ff_models/mace_off24/MACE-OFF24_medium.model \
        --config "$cfg" --address "$addr" --batch \
        --backend cueq --dtype float32 --device cuda --patience 300 \
        >"$log" 2>&1 &
      ;;
    mace23s)
      pixi run -e ml .venv-cueq/bin/python crates/pimd-torch/scripts/mace_client.py \
        ff_models/mace_off23/MACE-OFF23_small.model \
        --config "$cfg" --address "$addr" --batch \
        --backend cueq --dtype float32 --device cuda --patience 300 \
        >"$log" 2>&1 &
      ;;
    aimnet2)
      pixi run -e ml .venv-aimnet2/bin/python crates/pimd-socket/scripts/ase_client.py \
        --config "$cfg" --address "$addr" --batch \
        --factory "$STUDY/aimnet2_factory.py:make_batch" --patience 300 \
        >"$log" 2>&1 &
      ;;
    *)
      echo "ERROR: unknown model '$MODEL' (expected mace24, mace23s, or aimnet2)" >&2
      exit 1
      ;;
  esac
  CLIENT_PID=$!
}

CLIENT_PID=""
cleanup_client() {
  if [ -n "$CLIENT_PID" ]; then
    kill "$CLIENT_PID" 2>/dev/null || true
    wait "$CLIENT_PID" 2>/dev/null || true
    CLIENT_PID=""
  fi
}
trap cleanup_client EXIT

run_one() {
  local cfg="$1"
  local set_name run_name out addr sock n_steps
  set_name=$(basename "$(dirname "$cfg")")
  run_name=$(basename "$cfg" .toml)
  out="$STUDY/out/$MODEL/$set_name/$run_name"
  n_steps=$(extract_field "$cfg" "n_steps")
  addr=$(extract_field "$cfg" "address")
  sock="${addr#unix:}"

  if [ -f "$out/config.toml" ] && ! cmp -s "$cfg" "$out/config.toml"; then
    echo "ERROR: $out was produced by a different config; move it aside first." >&2
    return 1
  fi

  if is_complete "$out" "$n_steps"; then
    echo "[skip] $MODEL/$set_name/$run_name (complete at step $n_steps)"
    return 0
  fi

  mkdir -p "$out"
  local restart_args=()
  if [ -f "$out/checkpoint.bin" ]; then
    echo "[resume] $MODEL/$set_name/$run_name from checkpoint.bin"
    local k=0
    while [ -e "$out/part$k" ]; do k=$((k + 1)); done
    mkdir -p "$out/part$k"
    for f in observables.csv cv.csv k_vir.csv trajectory.xyz run.log stdout.log client.log; do
      [ ! -e "$out/$f" ] || mv "$out/$f" "$out/part$k/"
    done
    restart_args=(--restart "$out/checkpoint.bin")
  else
    cp "$cfg" "$out/config.toml"
    echo "[run] $MODEL/$set_name/$run_name (n_steps=$n_steps)"
  fi

  rm -f "$sock"
  start_client "$cfg" "$addr" "$out/client.log"

  local t0 t1 wall status=0
  t0=$(date +%s.%N)
  RAYON_NUM_THREADS=4 "$ENGINE" "$cfg" --out "$out" "${restart_args[@]}" \
    >>"$out/stdout.log" 2>&1 || status=$?
  t1=$(date +%s.%N)

  if [ "$status" -ne 0 ]; then
    cleanup_client
    rm -f "$sock"
    echo "ERROR: engine exited with $status; see $out/stdout.log and client.log" >&2
    return "$status"
  fi
  wait "$CLIENT_PID" 2>/dev/null || true
  CLIENT_PID=""
  rm -f "$sock"

  wall=$(python3 -c "print(f'{$t1 - $t0:.3f}')")
  printf 'wall_s %s n_steps %s restart %s model %s commit %s\n' \
    "$wall" "$n_steps" "${#restart_args[@]}" "$MODEL" "$(git rev-parse --short HEAD)" \
    | tee -a "$out/wall.txt"
}

case "$STAGE" in
  bench)
    for cfg in "$STUDY"/configs/bench/*.toml; do
      run_one "$cfg"
    done
    ;;
  bench-solvated)
    # A chunk that does not fit in GPU memory fails; the remaining chunks still run.
    for cfg in "$STUDY"/configs/bench_solvated/*.toml; do
      run_one "$cfg" || echo "[failed] $cfg"
    done
    ;;
  0a)
    for cfg in "$STUDY"/configs/tier0a_massti_p32/*.toml "$STUDY"/configs/tier0a_isotope_p32/*.toml; do
      run_one "$cfg"
    done
    if [ "$MODEL" = "mace24" ]; then
      for cfg in "$STUDY"/configs/tier0a_umbrella_p1/*.toml "$STUDY"/configs/tier0a_seeds_p1/*.toml; do
        run_one "$cfg"
      done
    fi
    ;;
  0b)
    for cfg in "$STUDY"/configs/tier0b_umbrella_p32/*.toml "$STUDY"/configs/tier0b_checks/*.toml; do
      run_one "$cfg"
    done
    ;;
  *)
    echo "ERROR: unknown stage '$STAGE' (expected bench, bench-solvated, 0a, or 0b)" >&2
    exit 1
    ;;
esac

echo "==> Stage $STAGE ($MODEL) finished."
