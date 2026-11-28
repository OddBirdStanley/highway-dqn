# Notebook validation (proj.ipynb as received, commit 97d33eb)

Reference: `../root_proposal.txt` (binding).

## Wrong
- Research question replaced: the notebook studies *which vehicles to observe* (nearest / risk / risk_no_closing selectors, collision-partner coverage). Not in the proposal. Kept as an appendix at the owner's request.
- Environment departs from `highway-fast-v0` defaults without proposal backing: custom 120 m sensor wrapper instead of the built-in Kinematics observation, 10 Hz simulation / 5 Hz policy (default 5 / 1), 30 vehicles (default 20), `offroad_terminal=True`.
- Checkpoint rule "lowest validation collision rate, then progress" overrides the reward trade-off; it would mask the collision-penalty experiment.

## Missing
- Random and rule-based (lane-keeping, gap-ahead speed control) baselines on the same observation and seeds.
- Collision-penalty experiment with equal training budgets.
- Common evaluation reward for all policies.
- Videos of successful driving and of common failures.
- Colab-only plumbing (Drive mount, `%pip`) to adapt for local execution.

## Sound, reused
- DQN core: 25 -> 128 -> 128 -> 5 MLP, replay buffer, periodic hard target update, epsilon-greedy, Huber loss, terminated-vs-truncated bootstrapping.
- Seed ranges: train < 1e9, validation 1e9+, development 1_000_100_000+, test 2e9+.
- Episode metrics: collision, completion, progress, speed, lane changes/min, return; multi-seed training; per-run variability plots.
