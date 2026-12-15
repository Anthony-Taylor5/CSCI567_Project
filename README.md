# Which part of DEHB helps?

DEHB combines multi-fidelity budget allocation with evolutionary (DE) proposals. We add two in between methods, Hyperband and DE alone, so each of DEHB's two components can be tested on its own.
`evaluate.py` tunes SAC on Pendulum-v1 over the paper's full 7-hyperparameter search space, giving each method the same budget of 16 training runs of 27,000 steps each (versus 100,000 steps in the paper), repeated 20 times with paired seeds.

Each search's chosen hyperparameters are then evaluated on 5 new random seeds that were never used during tuning: a fresh agent is trained from scratch with each seed and scored, and the script compares the methods with paired Wilcoxon tests and bootstrap confidence intervals.

All outputs are in `results/`: `runs.jsonl` holds every training run, both the search runs and the evaluation runs on the new seeds, one per line, and `figure_report.png` shows the test rewards and paired differences.

Run `python evaluate.py` to print the statistics (test scores, paired comparisons and Wilcoxon tests) and redraw figure_report.png from the saved results, or move results/ aside and run `python evaluate.py run 20 14` to redo the whole experiment (about 4 hours, package versions are listed at the top of the script).
