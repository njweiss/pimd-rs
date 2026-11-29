"""Generic ASE socket client (SPEC K-9): an i-PI (K-2) and batched (K-8, `--batch`) force client
wrapping a user-supplied ASE `Calculator` or batch callable.

    pixi run -e ref python crates/pimd-socket/scripts/ase_client.py \
        --config CONFIG.toml --address unix:/path [--batch] \
        (--calculator module:Class [--kwargs JSON] | --factory path.py:func) [--patience 120]
"""

import sys


def main():
    raise NotImplementedError("ase_client")


if __name__ == "__main__":
    sys.exit(main())
