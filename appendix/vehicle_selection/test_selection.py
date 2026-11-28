"""Self-checks of the vehicle-selection appendix plus a CLI smoke run."""
import json
import os
import subprocess
import sys
from pathlib import Path

import imageio.v2 as imageio
import pandas as pd
import pytest

from appendix.vehicle_selection import run, selection

ROOT = Path(__file__).resolve().parents[2]


def test_selection_checks():
    selection.run_selection_checks()


def test_learning_checks():
    selection.run_learning_checks()


def test_full_mode_requires_allow_full():
    with pytest.raises(SystemExit):
        run.parse_args(['--mode', 'full'])
    assert run.parse_args(['--mode', 'full', '--allow-full']).allow_full


def test_cli_smoke(tmp_path):
    env = dict(os.environ, MPLBACKEND='Agg')
    proc = subprocess.run(
        [sys.executable, '-m', 'appendix.vehicle_selection.run', '--mode', 'smoke',
         '--out', str(tmp_path), '--jobs', '3'],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    exp = tmp_path / selection.EXPERIMENT_ID / 'smoke'
    spec = json.loads((exp / 'experiment.json').read_text())
    assert spec['mode'] == 'smoke' and spec['evaluation_split'] == 'development'
    for method in selection.METHODS:
        run_dir = exp / f'{method}_seed7'
        for name in ('config.json', 'complete.json', 'best.pt', 'last.pt',
                     'training_episodes.csv', 'losses.csv', 'validation.csv'):
            assert (run_dir / name).is_file(), run_dir / name
        for density in selection.DENSITIES:
            out = run_dir / f'development_{density}'
            for name in ('episodes.csv', 'collision_events.csv', 'decisions.jsonl.gz',
                         'evaluation_complete.json'):
                assert (out / name).is_file(), out / name
    per_run = pd.read_csv(exp / 'per_training_run.csv')
    assert len(per_run) == len(selection.METHODS) * len(selection.DENSITIES)
    assert (exp / 'partner_coverage.csv').is_file()
    for name in ('collision_and_progress.png', 'training_curves.png', 'selector_comparison.png',
                 'risk_example.mp4'):
        assert (exp / name).stat().st_size > 1000, name
    # Rendering must not produce black frames (highway-env 1.12.1 dummy-driver quirk).
    assert imageio.imread(exp / 'selector_comparison_frame.png').max() > 0
