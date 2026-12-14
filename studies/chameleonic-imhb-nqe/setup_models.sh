#!/usr/bin/env bash
# Download MACE-OFF24 medium and install AIMNet2 into out-of-repo .venv-aimnet2/.
# Run on the Linux/CUDA box from the repository root:
#   ./studies/chameleonic-imhb-nqe/setup_models.sh
set -euo pipefail
cd "$(dirname "$0")/../.."

MACE24_DIR="ff_models/mace_off24"
MACE24_FILE="$MACE24_DIR/MACE-OFF24_medium.model"
MACE24_URL="https://github.com/ACEsuit/mace-off/raw/main/mace_off24/MACE-OFF24_medium.model"

echo "==> 1. MACE-OFF24 medium weight"
mkdir -p "$MACE24_DIR"
if [ -f "$MACE24_FILE" ]; then
  echo "Already present: $MACE24_FILE"
else
  curl -fL "$MACE24_URL" -o "$MACE24_FILE"
fi
sha256sum "$MACE24_FILE"

echo "==> 2. Verify MACE-OFF24 medium cuEquivariance conversion (.venv-cueq)"
if [ -x ".venv-cueq/bin/python" ]; then
  pixi run -e ml .venv-cueq/bin/python - "$MACE24_FILE" <<'PY'
import sys, torch, mace  # noqa: F401
from mace.cli.convert_e3nn_cueq import run as convert
path = sys.argv[1]
m = torch.load(path, map_location="cpu", weights_only=False)
r_max = float(m.r_max)
print(f"Loaded {path}: r_max={r_max:.3f} A, Z={[int(z) for z in m.atomic_numbers]}")
try:
    convert(m.float(), device="cuda", return_model=True)
    print("cuEquivariance conversion: OK")
except Exception as e:
    print(f"cuEquivariance conversion failed ({e}); check use_reduced_cg (docs/USAGE.md)", file=sys.stderr)
    sys.exit(1)
PY
else
  echo "NOTE: .venv-cueq not found; install per docs/USAGE.md before running cueq."
fi

echo "==> 3. Out-of-repo AIMNet2 venv (.venv-aimnet2, layered on pixi ml)"
if [ ! -x ".venv-aimnet2/bin/python" ]; then
  pixi run -e ml python -m venv --system-site-packages .venv-aimnet2
  constraint=$(mktemp)
  trap 'rm -f "$constraint"' EXIT
  pixi run -e ml python -c 'import torch; print(f"torch=={torch.__version__.split(\"+\")[0]}")' >"$constraint"
  pixi run -e ml .venv-aimnet2/bin/python -m pip install -c "$constraint" aimnet
  rm -f "$constraint"
  trap - EXIT
fi
pixi run -e ml .venv-aimnet2/bin/python - <<'PY'
import sys
sys.path.insert(0, "studies/chameleonic-imhb-nqe")
from aimnet2_factory import make_batch
from ase import Atoms
fn = make_batch()
e, f = fn([Atoms("H2O", positions=[[0, 0, 0], [0.757, 0.586, 0], [-0.757, 0.586, 0]])])
print(f"AIMNet2 smoke test OK: E={float(e[0]):.6f} eV, max|F|={abs(f).max():.4f} eV/A")
PY

echo "==> Setup complete."
