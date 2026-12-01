"""Redraw archived quantitative figures without fitting or resampling.

The copied plot module is unchanged. Only its input/output locations are set here.
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path,
                        help='Empty or new output directory; archived inputs are protected.')
    args = parser.parse_args()
    out = args.output.resolve()
    for protected in ['results', 'models', 'data', 'runtime', 'figures']:
        parent = (ROOT / protected).resolve()
        if out == parent or parent in out.parents:
            parser.error('Output cannot be inside an archived package input directory.')
    if out.exists() and any(out.iterdir()):
        parser.error('Output directory must be empty to avoid replacing existing files.')
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location('archived_plots', ROOT / 'figures/plot_figures.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.DATA = ROOT / 'results/source_data'
    module.ORIGINAL = module.DATA / 'original/via_20261102'
    module.ROBUST = module.DATA / 'original/via_robustness_20261102'
    module.OUT = out
    for name in ['performance_seed_summary', 'conditional_uncertainty', 'controls',
                 'threshold_transfer', 'geometry_modes', 'repeat_performance',
                 'peer_baselines_ablation', 'physics_decomposed_results']:
        getattr(module, name)()


if __name__ == '__main__':
    main()
