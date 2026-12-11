# Highway Driving with Deep Q Networks

**Group 19**

**Akhil Nekkanti 85348775**

We split the project by phase. I was responsible for the baselines, the evaluation code, running the tests, the appendix study and part of the design.

**Design:** I helped design the evaluation protocol. That covered keeping the training, validation and test scenario seeds separate, scoring every policy on the same scenarios with one common evaluation reward, and choosing the metrics we report (collision rate, completion, distance, speed, lane changes and return).

**Baselines:** I added the random and rule-based baseline policies with their tests, and tuned the rule-based thresholds on the validation seeds so the baseline was not tuned on test scenarios.

**Evaluation code:** I wrote the evaluation metrics and the experiment command-line interface that the training, evaluation, aggregation, figure and video steps run through. After review I fixed two issues there: the videos now use the same crash classifier as the evaluation, and the experiment code refuses to mix runs that were trained with different configurations.

**The test run:** I ran all 14 policies (the 12 trained DQN checkpoints across the main and three penalty settings, plus the random and rule-based baselines) on the same 100 held-out scenarios at light, moderate and dense traffic, for 4,200 episodes in total.

**The outputs:** the run produced per-episode results, crash-type breakdowns, per-run logs and the evaluation log. These became the source for the main results and the penalty-ablation tables in our report (Tables 4 and 5).

**The table format:** I changed the results tables so each DQN result shows the mean +/- standard deviation across training seeds plus the per-seed range. That made the seed-to-seed variability visible instead of hiding it behind one interval.

**Appendix study:** I ported the vehicle-selection study into its own appendix module, ran its pilot (20k steps, 1 seed) and its full run (3 selectors x 3 seeds, 150k steps, test split), and recorded the results in the experiment log.

**Joint work:** My teammates led the DQN agent and the training runs, the rest of the design (the environment setup, the network and the training configuration), the notebook, the figures and videos, the analysis, the follow-up experiments and the final frozen evaluation. We discussed the plan and the interpretation of results together. The final report and the presentation were team efforts: I helped write the report, and all three of us prepared and gave the presentation together.
