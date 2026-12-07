"""Rerun the GLSIM sweep offline (CPU) from the glsim_sweep*.npz files of runs.

python scripts/reproduce/sweep_glsim.py results/QwenVL3/MSCOCO/seed0_*/storage/glsim_sweep*.npz
Several files (e.g. seeds) are pooled; --current TEXT IMAGE W adds that
setting to the test-half table.
"""

import sys
from argparse import ArgumentParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "external" / "InsLen"))

from util import glsim_sweep


def main():
    parser = ArgumentParser()
    parser.add_argument("files", nargs="+", type=Path)
    parser.add_argument("--current", nargs=3, type=float, metavar=("TEXT", "IMAGE", "W"),
                        default=(35, 35, 0.5))
    parser.add_argument("--heatmap", type=Path, help="Where to save the layer heatmap (.png)")
    args = parser.parse_args()
    text, image, w = args.current
    data = glsim_sweep.load(args.files)
    print("\n".join(glsim_sweep.report(data, (int(text), int(image), w), args.heatmap)))


if __name__ == "__main__":
    main()
