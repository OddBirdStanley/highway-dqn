# Porting log: proj.ipynb (97d33eb) -> appendix/vehicle_selection

Study logic, constants, seeds, presets, checkpoint rule and output layout are unchanged. Every change is listed here, one line each (what, then why).

## Files
- Notebook study code -> `selection.py` (section comments keep the notebook's numbering); driver cells 28/30/32/34-40 -> `run.py` CLI; checks -> `test_selection.py`. Why: a module with a CLI replaces the notebook.

## Environment and versions
- Removed the `%pip install` cell. Why: packages are preinstalled. Runs on highway-env 1.12.1 (notebook pinned 1.10.2), gymnasium 1.2.2, torch 2.12.0, numpy 2.4.6, pandas 3.0.3, matplotlib 3.10.9, imageio 2.38.1, imageio-ffmpeg 0.6.0 (pinned 0.8.2), pygame-ce 2.5.8, Python 3.14.5.
- Added `render_frame(env)` and used it wherever the notebook called `env.render()` (`compare_selectors`, `record_random_preview`, `highlighted_frame`). Why: highway-env 1.12.1's `EnvViewer` sets `enabled=False` under `SDL_VIDEODRIVER=dummy`, so every frame came back black (measured: mean 0). The helper re-enables offscreen drawing after the viewer is created. It only affects rendering, not dynamics.
- Collision hooks unchanged. Why: in 1.12.1, `RoadObject.handle_collisions`, `_is_colliding`, `Vehicle.step` and `Road.step` behave as in 1.10.2: same eligibility checks, impact assignment, impact applied in `Vehicle.step`, ego-first pair loop. `run_learning_checks` passes. A further manual check also passed: raw and instrumented trajectories match over 12 full random-action episodes at density 1.5 (12 crashes, all partners attributed).
- pandas 3.0, numpy 2.4, torch 2.12 (`torch.load(weights_only=True)`): no code change needed.
- `run.py` sets `MPLBACKEND=Agg` (setdefault) before importing matplotlib. Why: the CLI only writes image files; a GUI backend is not wanted.

## Notebook plumbing
- Removed `IPython.display` (`display`, `Video`). Figures are saved with `savefig(dpi=180)`, tables are written as CSV or printed, and videos stay as files. Why: no notebook front end.
- Cell 28 (mode/output setup) -> `prepare_experiment(mode, output_root, experiment_id, allow_full)`. Why: notebook globals become parameters. The Drive mount and `/content` paths are removed, and the folder is still `<out>/<experiment-id>/<mode>/`.
- Notebook settings -> CLI flags. Why: they were notebook globals.
  - `OUTPUT_ROOT` -> `--out`
  - `EXPERIMENT_ID` -> `--experiment-id` (default `vehicle_selection_v1`, also kept as `selection.EXPERIMENT_ID`)
  - `ALLOW_FULL_TRAINING` -> `--allow-full` (full mode refuses without it)
  - `RESTART_INCOMPLETE_RUNS` -> `--restart-incomplete`
  - `RUN_EVALUATION=False` -> `--skip-evaluation`
  - `VIDEO_METHOD` -> `--video-method`
- `FileExistsError`/`ValueError` messages in `train_dqn`/`prepare_experiment` name the CLI flags instead of notebook variables. Why: those variables no longer exist.
- `plot_outcomes(per_run, directory)` -> `plot_outcomes(per_run, directory, mode, split)`. Why: the title read the `MODE`/`SPLIT` globals.
- Cell 36 (training curves) -> `plot_training_curves(checkpoints, directory)`. Why: it read the `CHECKPOINTS`/`EXPERIMENT_DIR` globals.
- `inspect_episode(...)` gains `experiment_dir, split, episodes, out_path`. It saves `failure_example.png` and `failure_example.csv` and prints the episode row. Why: it read the `EXPERIMENT_DIR`/`SPLIT`/`EPISODES` globals and displayed its output.
- `compare_selectors(seed, out_dir)` writes `selector_comparison.png`, `selector_comparison.csv` and the rendered start frame `selector_comparison_frame.png`. Why: the notebook only displayed the figure and table.
- Cell 12 -> `inspect_installed_environment(verbose)`. The CLI uses `verbose=False`, so it runs the asserts without dumping library source. Why: inspection output belongs in a terminal session, not in every run.
- Cell 18 random-policy preview -> `record_random_preview(path, seed)`, which writes to a given path instead of a temp dir plus `display`. The CLI does not call it. Why: no notebook front end.
- Removed the module-level calls (`run_selection_checks()`, `run_learning_checks()`, `compare_selectors()`, training/evaluation cells). Why: importing a module must not run the study. `run.py` and the tests call them.
- Removed cell 42 (`MAKE_ZIP`, `google.colab.files.download`). Why: Colab-only export.
- `VERSIONS` is no longer printed at import; `run.py` prints it. Why: no import-time output.

## Parallel execution
- Cell 30 loop -> `run.py` submits one `ProcessPoolExecutor` (spawn) job per (method, seed), with `torch.set_num_threads(1)` per worker. Why: parallel training. Each run still reseeds `random`/`numpy`/`torch` at its start. A smoke run with `--jobs 6` and one with `--jobs 1` gave byte-identical per-run/per-evaluation files and identical weights.
- `run_experiment_evaluation`: the loop body is now `evaluate_checkpoint_density(...)` (one checkpoint x density), and `run_experiment_evaluation(..., map_fn=map)` accepts `Executor.map`. Why: one parallel job per checkpoint x density. Result order, file names, manifest and reuse logic are unchanged.
- Added `flush=True` to the training and evaluation progress prints. Why: worker stdout is a pipe and would otherwise be block-buffered.
- New file `timing.json` in the experiment folder (per-phase wall seconds and `jobs`). Why: cost estimates for pilot/full.

## Unchanged behaviour worth knowing
- When evaluations are reused, `all_episodes.csv` is rebuilt from the per-unit CSVs. pandas' default float parser can then change the last digit of some floats (about 1e-14), so it can differ slightly from a fresh run. The notebook behaves the same way.
- Smoke-mode policies are untrained and usually collapse to the same greedy action, so the three methods can produce identical smoke metrics.
