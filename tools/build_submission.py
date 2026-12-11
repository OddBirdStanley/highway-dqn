"""Build and execute the CS 175 project submission from saved project evidence.

Run from the repository root: python -m tools.build_submission
Training and the archived evaluation results are never rerun by this builder.
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import shutil
import sys
import time
from importlib import metadata
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import nbformat
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager
from nbclient import NotebookClient
from nbconvert import HTMLExporter
from nbformat.v4 import new_code_cell as code, new_markdown_cell as md

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / 'tmp/submission_revision/package/project'
ARCHIVE = ROOT / 'project.zip'


def copy(source: str, target: str) -> None:
    dest = STAGE / target
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / source, dest)


def notebook():
    return nbformat.v4.new_notebook(cells=[
        md('''# Highway Driving with Deep Q Networks

CS 175 · Group 19

We compare learned lane-change and speed decisions in HighwayEnv. This demonstration loads two **already trained** mixed-density DQN models, runs six short development simulations and recomputes the final collision results from saved episodes. No training or fresh test-set evaluation runs here. The five actions are left, idle, right, faster and slower; the models receive the same 25-value kinematic observation.

Run all cells from this `project/` directory. Install `requirements.txt` first. The notebook is designed to finish within one minute on CPU; `project.html` shows its executed outputs without requiring Jupyter. The original experiments and tests are included under `src/`; their full historical training data are kept in the research repository.'''),
        code('''from pathlib import Path
import sys, time
started = time.perf_counter()
ROOT = Path.cwd()
assert (ROOT / "src/hdqn").is_dir(), "Start Jupyter in the extracted project directory"
sys.path.insert(0, str(ROOT / "src"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from IPython.display import display
from hdqn import dqn, envs
torch.set_num_threads(1)
pd.set_option("display.max_columns", 12)
print("Input features:", envs.FEATURES)
print("Observation size:", envs.OBS_SIZE, "| actions:", envs.ACTIONS)
print("Traffic densities:", envs.DENSITIES)'''),
        md('''## Load the saved models

Both networks use 25 → 128 → 128 → 5 layers and greedy action selection. Standard targets are 20/25/30 m/s. The lower-speed model adds a 15 m/s target while retaining the same five actions and reward. We include training seed 0 as a demonstration, with all three training seeds represented in the saved final dataset. The JSON manifest records the model sources and SHA-256 checksums.'''),
        code('''models = {name: dqn.load_policy(ROOT / "models" / f"{name}_seed0.pt")
          for name in ("standard", "lower")}
for name, policy in models.items():
    print(name, "| target speeds:", policy.target_speeds or (20, 25, 30),
          "| checkpoint step:", policy.checkpoint["step"])
print(models["standard"].net)'''),
        md('''## Generate example driving simulations

Each model receives the same development scenario at each density, separate from the frozen final test range. Each rollout lasts up to 30 simulated seconds and stops after a crash. These six examples demonstrate inference and produce observations, actions and rewards; they are too few to estimate safety.'''),
        code('''demo_rows, traces = [], {}
for density in ("light", "moderate", "dense"):
    for name, policy in models.items():
        scenario_seed = envs.DEVELOPMENT_SEED0
        env = envs.make_env(density, render=True, target_speeds=policy.target_speeds)
        try:
            obs, info = env.reset(seed=scenario_seed)
            policy.reset(scenario_seed)
            initial_x = float(env.unwrapped.vehicle.position[0])
            total_return = 0.0
            trace = []
            first_frame = env.render() if density == "dense" and name == "lower" else None
            for step in range(30):
                action = policy.act(obs)
                obs, reward, terminated, truncated, info = env.step(action)
                total_return += float(reward)
                trace.append((step + 1, float(env.unwrapped.vehicle.speed), action))
                if terminated or truncated:
                    break
            vehicle = env.unwrapped.vehicle
            demo_rows.append(dict(model=name, density=density, steps=len(trace),
                collision=bool(vehicle.crashed), distance_m=float(vehicle.position[0]) - initial_x,
                avg_speed_mps=float(np.mean([row[1] for row in trace])), episode_return=total_return))
            traces[name, density] = trace
            if first_frame is not None:
                scene = first_frame
        finally:
            env.close()
demo = pd.DataFrame(demo_rows)
display(demo.round(2))
fig, axes = plt.subplots(1, 2, figsize=(11, 3.3))
axes[0].imshow(scene)
axes[0].set_title("Dense development scenario at reset")
axes[0].axis("off")
for name in models:
    trace = np.asarray(traces[name, "dense"])
    axes[1].plot(trace[:, 0], trace[:, 1], label=name)
axes[1].set(xlabel="Simulated seconds", ylabel="Speed (m/s)", title="Dense example speed traces")
axes[1].legend()
fig.tight_layout()
plt.show()'''),
        md('''## Recompute the recorded final results

The final evaluation contains 1,800 episodes: two treatments × three training seeds × three densities × 100 scenarios. Scenarios 3,000,000,000–3,000,000,099 are identical across treatments. The next cell reads these **recorded** outcomes, calculates each trained model’s collision rate, then calculates the mean and sample standard deviation across the three training seeds. Error bars describe variation between trained models, not a confidence interval.'''),
        code('''episodes = pd.read_csv(ROOT / "data/final_episodes.csv")
keys = ["experiment", "train_seed", "density"]
assert len(episodes) == 1800 and not episodes.duplicated(keys + ["scenario_seed"]).any()
assert episodes.groupby(keys).size().eq(100).all()
assert set(episodes.scenario_seed) == set(range(3_000_000_000, 3_000_000_100))
per_seed = episodes.groupby(keys)[["collision", "completion", "distance_m", "avg_speed_mps", "return"]].mean()
saved = pd.read_csv(ROOT / "data/final_per_run.csv").set_index(keys)
np.testing.assert_allclose(per_seed.sort_index(), saved.loc[per_seed.index, per_seed.columns].sort_index(), atol=1e-9)
collision = per_seed["collision"].groupby(["experiment", "density"]).agg(["mean", "std"]) * 100
display(collision.round(2).rename(columns={"mean": "Mean collision %", "std": "SD percentage points"}))
density_order = ["light", "moderate", "dense"]
fig, ax = plt.subplots(figsize=(8, 3.8))
x = np.arange(3)
for offset, name in zip((-0.18, 0.18), ("standard", "lower")):
    rows = collision.loc[name].reindex(density_order)
    ax.bar(x + offset, rows["mean"], width=0.36, yerr=rows["std"], capsize=4, label=name)
ax.set(xticks=x, xticklabels=density_order, ylabel="Collision rate (%)",
       title="Saved final evaluation across three training seeds")
ax.legend()
fig.tight_layout()
plt.show()'''),
        md('''## Original baselines and interpretation

The baseline study uses the earlier, separate original test range. Its main DQN was trained only at moderate density, whereas the final speed-grid study uses mixed-density training. The two tables answer different questions and should not be pooled.'''),
        code('''original = pd.read_csv(ROOT / "data/original_per_run.csv")
selected = original[(original.policy != "dqn") | (original.experiment == "main")].copy()
selected["model"] = np.where(selected.policy == "dqn", "moderate-only DQN", selected.policy)
baseline = selected.groupby(["model", "density"])["collision"].mean().unstack().reindex(columns=density_order) * 100
display(baseline.round(2).rename_axis("Original test collision %"))
elapsed = time.perf_counter() - started
print(f"Notebook computation including imports: {elapsed:.2f} seconds")'''),
        md('''The saved final comparison reduces dense-traffic collisions from **54.0 ± 4.4% to 4.3 ± 1.5%**, while light-traffic collisions increase from **9.7 ± 1.5% to 21.0 ± 12.3%**. Lower-speed controls help one traffic regime but do not improve every density. Return increases at every density, including the one with worse safety, so return alone is an inadequate selection criterion.

Three trained seeds, short episodes, a limited observation and a simplified simulator constrain the result. The example rollouts illustrate model behavior; performance claims come from the full recorded evaluation. See the separately supplied final report and the repository experiment log for details.

**Software attribution:** HighwayEnv supplies traffic and vehicle dynamics; Gymnasium supplies the environment interface; PyTorch supplies neural networks and model loading. Project-specific learning, evaluation and wrappers are in `src/hdqn/`. References: [DQN](https://doi.org/10.1038/nature14236), [HighwayEnv](https://github.com/eleurent/highway-env), [Gymnasium](https://gymnasium.farama.org/), [PyTorch](https://pytorch.org/).'''),
    ], metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                 'language_info': {'name': 'python', 'version': sys.version.split()[0]}})


def describe_source(path: Path) -> str:
    try:
        doc = ast.get_docstring(ast.parse(path.read_text(encoding='utf-8')))
        if doc:
            return ' '.join(doc.splitlines()[0].split())
    except (SyntaxError, UnicodeError):
        pass
    if path.name == '__init__.py':
        return 'Python package initialization.'
    if path.name.startswith('test_'):
        return 'Automated checks for ' + path.stem.removeprefix('test_').replace('_', ' ') + '.'
    return 'Project source for ' + path.stem.replace('_', ' ') + '.'


def main() -> None:
    if STAGE.exists():
        raise SystemExit(f'Refusing to reuse nonempty staging directory: {STAGE}')
    STAGE.mkdir(parents=True)
    descriptions = {}
    for folder in ('hdqn', 'tools', 'tests', 'appendix', 'diagnostics'):
        for p in sorted((ROOT / folder).rglob('*.py')):
            if '__pycache__' in p.parts:
                continue
            target = 'src/' + p.relative_to(ROOT).as_posix()
            copy(str(p.relative_to(ROOT)), target)
            descriptions[target] = describe_source(p)

    original = nbformat.read(ROOT / 'proj.ipynb', as_version=4)
    for cell in original.cells:
        if cell.cell_type == 'code':
            cell.outputs = []
            cell.execution_count = None
    nbformat.write(original, STAGE / 'src/proj.ipynb')
    descriptions['src/proj.ipynb'] = 'Original research notebook source without outputs; requires the full repository data.'

    inputs = {
        'results/final/episodes.csv': ('data/final_episodes.csv', 'All 1,800 frozen final-test episode outcomes.'),
        'results/final/per_run.csv': ('data/final_per_run.csv', 'Final means for each treatment, training seed and density.'),
        'results/final/paired_differences.csv': ('data/final_paired_differences.csv', 'Saved paired treatment differences and uncertainty estimates.'),
        'results/test/per_run.csv': ('data/original_per_run.csv', 'Original baseline and collision-penalty results per trained seed.'),
        'runs/density/mixed/seed0/best.pt': ('models/standard_seed0.pt', 'Validation-selected mixed-density DQN with 20/25/30 m/s targets.'),
        'runs/speed_range/lower/seed0/best.pt': ('models/lower_seed0.pt', 'Validation-selected mixed-density DQN with 15/20/25/30 m/s targets.'),
    }
    manifest = {}
    for source, (target, description) in inputs.items():
        copy(source, target)
        descriptions[target] = description
        manifest[target] = {'source': source, 'sha256': hashlib.sha256((STAGE / target).read_bytes()).hexdigest()}
    (STAGE / 'data/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    descriptions['data/manifest.json'] = 'Source paths and SHA-256 checksums for the bundled data and models.'
    versions = ['highway-env', 'gymnasium', 'torch', 'numpy', 'pandas', 'scipy', 'matplotlib',
                'pygame-ce', 'Pillow', 'imageio', 'imageio-ffmpeg', 'nbformat', 'nbconvert',
                'nbclient', 'ipykernel', 'pytest']
    requirements = '\n'.join(f'{name}=={metadata.version(name)}' for name in versions) + '\n'
    (STAGE / 'requirements.txt').write_text(requirements, encoding='utf-8')
    descriptions['requirements.txt'] = 'Exact local dependency versions for the demonstration, source and tests.'
    (STAGE / 'project.ipynb').write_text(nbformat.writes(notebook()), encoding='utf-8')

    # Execute with the current interpreter without installing a global kernelspec.
    kernels = ROOT / 'tmp/submission_revision/kernels'
    spec = kernels / 'submission'
    spec.mkdir(parents=True, exist_ok=True)
    (spec / 'kernel.json').write_text(json.dumps({'argv': [sys.executable, '-m', 'ipykernel_launcher', '-f', '{connection_file}'],
                                                 'display_name': 'Submission QA', 'language': 'python'}), encoding='utf-8')
    os.environ['JUPYTER_RUNTIME_DIR'] = str(kernels.parent / 'jupyter_runtime')
    Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(exist_ok=True)
    manager = KernelManager(kernel_name='submission', kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
    nb = nbformat.read(STAGE / 'project.ipynb', as_version=4)
    start = time.perf_counter()
    try:
        NotebookClient(nb, km=manager, timeout=60, resources={'metadata': {'path': str(STAGE)}}).execute()
    finally:
        if manager.has_kernel:
            manager.shutdown_kernel(now=True)
    runtime = time.perf_counter() - start
    if runtime >= 60:
        raise RuntimeError(f'Notebook exceeds the one-minute limit: {runtime:.2f}s')
    nbformat.write(nb, STAGE / 'project.ipynb')
    html, _ = HTMLExporter(template_name='lab', embed_images=True).from_notebook_node(nb)
    (STAGE / 'project.html').write_text(html, encoding='utf-8')
    descriptions['project.ipynb'] = 'Executed CPU demonstration with model inference, simulations and recorded result analysis.'
    descriptions['project.html'] = 'Standalone HTML notebook export including every executed cell output.'
    descriptions['README.txt'] = 'Setup instructions, scope and a one-line inventory of every archive file.'
    inventory = '\n'.join(f'{path} - {text}' for path, text in sorted(descriptions.items()))
    data_bytes = sum(p.stat().st_size for p in (STAGE / 'data').rglob('*') if p.is_file())
    assert data_bytes <= 5_000_000
    readme = f'''Highway Driving with Deep Q Networks — CS 175 Group 19

Unzip project.zip, then open a terminal in its single project/ directory.
Use Python 3.13 (the validated interpreter was {sys.version.split()[0]}).
Create a virtual environment and install requirements.txt with pip.
Run: python -m pip install -r requirements.txt
Run: python -m jupyterlab (if installed), or open project.ipynb in VS Code/Jupyter.
For a notebook-only setup: python -m pip install notebook
Then run: python -m notebook project.ipynb
Use Run All from the project/ directory. Installation time is separate from execution.
The verified notebook run took {runtime:.2f} seconds including kernel startup on this machine.
Open project.html directly to see all saved outputs without installing anything.
Data total: {data_bytes:,} bytes, below the 5 MB limit. Two pretrained CPU models are bundled.
Model/data origins and checksums are in data/manifest.json.

Source modules and all project Python scripts are under src/ with their package paths retained.
For source commands/tests, add src/ to PYTHONPATH and run from project/.
Full training/diagnostic scripts refer to historical repository paths and require the full
research repository's runs/ and results/ to reproduce those experiments. They are included
for source review; the submission notebook uses only this archive and does not train models.
The separate final report is delivered as an editable DOCX, outside this archive.
CS 175 also asks each student to submit an individually authored half-page contribution
as IndividualContribution_ID.pdf. Those statements must be supplied by the students.

File inventory (one line per file)
{inventory}
'''
    (STAGE / 'README.txt').write_text(readme, encoding='utf-8')
    files = sorted(p for p in STAGE.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    assert set(descriptions) == {p.relative_to(STAGE).as_posix() for p in files}
    with ZipFile(ARCHIVE, 'w', ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, 'project/' + p.relative_to(STAGE).as_posix())
    with ZipFile(ARCHIVE) as z:
        assert z.testzip() is None
        assert all(n.startswith('project/') for n in z.namelist())
        assert not any(n.endswith('.pdf') for n in z.namelist())
    qa = {'archive': str(ARCHIVE), 'files': len(files), 'data_bytes': data_bytes,
          'notebook_wall_seconds': runtime, 'archive_bytes': ARCHIVE.stat().st_size,
          'sha256': hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()}
    (ROOT / 'tmp/submission_revision/package_qa.json').write_text(json.dumps(qa, indent=2), encoding='utf-8')
    print(json.dumps(qa, indent=2))


if __name__ == '__main__':
    main()
