# Highway Driving with Deep Q Networks

**Group 19**

**Roy Park 58133658**

My main responsibilities were the DQN agent, the training experiments, the follow-up studies and the final frozen evaluation. I also made specific changes to the learning curves and built the submission tooling.

**DQN agent:** I implemented the project's DQN agent and training loop in `hdqn/dqn.py`, including the Q-network, replay buffer, target network, epsilon-greedy exploration and checkpoint saving. I added tests for the learning updates, reproducibility and the distinction between a crash and a time-limit truncation when computing targets.

**Pilots and training:** I ran the discount-factor pilots and the replay-buffer and learning-rate comparisons, and recorded the findings in the experiment log. These supported the final training settings of gamma 0.99, a 200,000-transition replay buffer and 60,000 environment steps per run. I then ran the main setting and the three collision-penalty variants with three training seeds each, producing the 12 checkpoints used in the original test evaluation.

**Learning curves:** I updated the existing plotting code to compare collision rate and distance across penalty settings, while showing return only for the main reward setting. This avoided comparing training returns computed with different rewards. I also adapted the learning curves for the pilot comparisons.

**Failure diagnostics:** I added decision-time traces of observations, Q-values, leader gaps and requested speeds to investigate the dense-traffic rear-end crashes. The traces showed that the collision partner was visible at the last decision in every diagnosed crash, and that the agent was already at the 20 m/s minimum target speed in most rear-end cases. This motivated testing a lower speed floor.

**Follow-up experiments:** I implemented and ran the matched moderate-only versus mixed-density training comparison, the optional Double DQN comparison and the lower-speed control experiment. I kept the control settings, training budgets and scenario comparisons matched, and recorded the results and limitations. I also added parallel checkpoint validation and checked that it preserved the serial training and validation results. The experiments showed dense-traffic gains alongside light-traffic regressions, so I reported both rather than treating higher return as an overall safety improvement.

**Final evaluation and submission:** Building on the existing evaluation framework, I added a separate frozen comparison of the standard and lower-speed mixed-density agents on 1,800 new held-out episodes. I saved the protocol, checkpoint and source hashes, paired results and matched demonstration videos.

**Joint work:** Akhil led the baselines, the original evaluation code and test run, and the appendix study. Stanley led the environment setup, notebook and original figure and video tools. My work used and extended those shared components. We discussed the experiment plan and interpretation together. The report and presentation were team efforts, and all three of us prepared and gave the presentation together.

