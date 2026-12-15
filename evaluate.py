"""
which part of dehb helps: budget allocation or evolution?
methods: rs (neither), de (evolution only), hb (allocation only), dehb (both)

python 3.9, stable_baselines3 2.0.0, gymnasium 0.28.1, dehb 0.0.7, configspace 0.7.1
    python evaluate.py                        analyze saved results
    python evaluate.py run [repeats] [jobs]   rerun the whole experiment
"""
import json
import os
import sys
import tempfile
import time
import warnings
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import ConfigSpace as CS
import gymnasium as gym
import matplotlib
import numpy as np
import torch
from scipy.stats import wilcoxon
from stable_baselines3 import SAC
from stable_baselines3.common.evaluation import evaluate_policy

matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")  # quiet library warnings

METHODS = {"rs": "Random search", "de": "DE only", "hb": "Hyperband", "dehb": "DEHB"}
FULL_STEPS = 27_000   # full run (paper used 100,000)
SHORT_STEPS = 9_000   # short run, chosen by our pilot
# (runs per rung, steps per rung), same as dehb 0.0.7
BRACKETS = [([3, 1], [SHORT_STEPS, FULL_STEPS]), ([2], [FULL_STEPS])] * 4
FULL_RUNS = 16        # budget in full runs
DE_POP = 8            # 8 random, then 8 evolved
TEST_SEEDS = [100, 101, 102, 103, 104]   # unseen during tuning
SB3_DEFAULT = dict(learning_rate=3e-4, batch_size=256, gradient_steps=1, train_freq=1, tau=0.005,
                   learning_starts=100, buffer_size=1_000_000)
RESULTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
RUNS_FILE = os.path.join(RESULTS, "runs.jsonl")  # every search and test run


def clean(config):
    """convert integer settings to plain ints"""
    whole = ("batch_size", "gradient_steps", "train_freq", "learning_starts", "buffer_size")
    return {name: int(value) if name in whole else value for name, value in dict(config).items()}


def train_and_score(config, steps, seed, episodes):
    """train sac from scratch and score it"""
    torch.set_num_threads(1)  # one core per run
    kwargs = clean(config)
    kwargs["buffer_size"] = min(kwargs["buffer_size"], steps)  # extra space is never used
    model = SAC("MlpPolicy", gym.make("Pendulum-v1"), seed=seed, verbose=0, gamma=0.99,
                policy_kwargs=dict(net_arch=[64, 64]), **kwargs)
    try:
        model.learn(total_timesteps=steps)
        eval_env = gym.make("Pendulum-v1")
        eval_env.reset(seed=seed + 10_000)  # separate scoring seed
        mean, std = evaluate_policy(model, eval_env, n_eval_episodes=episodes)
        if np.isfinite(mean):
            return float(mean), float(std), model.num_timesteps
    except (ValueError, RuntimeError):  # diverged to nan
        pass
    return -2000.0, float("nan"), model.num_timesteps  # crash score


def run_search(method, repeat):
    """one tuning search, seeded by the repeat"""
    seed = repeat
    np.random.seed(seed)  # seeds de mutations
    space = CS.ConfigurationSpace(seed=seed)  # paper's space, scaled to 27k steps
    space.add_hyperparameters([
        CS.UniformFloatHyperparameter("learning_rate", 1e-6, 1e-1, log=True),
        CS.CategoricalHyperparameter("batch_size", [64, 128, 256, 512]),
        CS.UniformIntegerHyperparameter("gradient_steps", 1, 10),
        CS.UniformIntegerHyperparameter("train_freq", 1, 270),
        CS.UniformFloatHyperparameter("tau", 0.01, 1.0),
        CS.UniformIntegerHyperparameter("learning_starts", 0, 2700),
        CS.UniformIntegerHyperparameter("buffer_size", 1350, 13_500_000),
    ])
    records, start, total_steps = [], time.time(), 0

    def evaluate(config, steps, bracket=None):
        nonlocal total_steps
        reward, std, used = train_and_score(config, int(steps), seed, episodes=5)
        total_steps += used
        records.append(dict(stage="search", method=method, repeat=repeat, bracket=bracket, budget=steps,
                            steps=used, cum_steps=total_steps, reward=reward, reward_std=std, cost=-reward,
                            wall=time.time() - start, config=clean(config)))
        return records[-1]

    def objective(config, budget, **kwargs):  # dehb minimizes fitness
        record = evaluate(config, budget)
        return {"fitness": record["cost"], "cost": record["wall"], "info": {}}

    if method == "rs":
        for _ in range(FULL_RUNS):
            evaluate(space.sample_configuration(), FULL_STEPS)
    elif method == "hb":
        for bracket, (counts, rungs) in enumerate(BRACKETS):
            configs = [space.sample_configuration() for _ in range(counts[0])]
            for rung, steps in enumerate(rungs):
                scored = sorted(((evaluate(c, steps, bracket)["cost"], c) for c in configs), key=lambda x: x[0])
                if rung + 1 < len(rungs):
                    configs = [c for _, c in scored[:counts[rung + 1]]]  # promote the best
    elif method in ("de", "dehb"):
        from dehb import DE, DEHB
        settings = dict(f=objective, cs=space, dimensions=7, mutation_factor=0.2, crossover_prob=0.5)
        if method == "de":
            DE(pop_size=DE_POP, strategy="rand1_bin", **settings).run(
                generations=FULL_RUNS // DE_POP - 1, budget=FULL_STEPS)
        else:
            n_runs = sum(sum(counts) for counts, _ in BRACKETS)
            DEHB(min_budget=SHORT_STEPS, max_budget=FULL_STEPS, eta=3, n_workers=1,
                 output_path=tempfile.mkdtemp(), **settings).run(
                fevals=n_runs, verbose=False, save_intermediate=False, save_history=False)

    return records


def run_test(method, repeat, seed, config):
    """train the chosen configuration on an unseen seed"""
    start = time.time()
    reward, std, used = train_and_score(config, FULL_STEPS, seed, episodes=10)
    return [dict(stage="test", method=method, repeat=repeat, seed=seed, reward=reward, reward_std=std,
                 steps=used, wall=time.time() - start, config=clean(config))]


def best_config(records, method, repeat):
    """best full length configuration of a search"""
    full_runs = [r for r in records if r["stage"] == "search" and r["method"] == method
                 and r["repeat"] == repeat and r["budget"] == FULL_STEPS]
    return min(full_runs, key=lambda r: r["cost"])["config"]


def load_runs():
    """all saved records"""
    return [json.loads(line) for line in open(RUNS_FILE)] if os.path.exists(RUNS_FILE) else []


def run_everything(n_repeats=20, n_jobs=14):
    """run all searches and tests in parallel, skipping saved ones"""
    os.makedirs(RESULTS, exist_ok=True)
    saved = load_runs()
    searched = {(r["method"], r["repeat"]) for r in saved if r["stage"] == "search"}
    tested = {(r["method"], r["repeat"], r["seed"]) for r in saved if r["stage"] == "test"}

    with ProcessPoolExecutor(n_jobs) as pool, open(RUNS_FILE, "a") as out:
        def tests_for(method, repeat, config):
            return [pool.submit(run_test, method, repeat, seed, config)
                    for seed in TEST_SEEDS if (method, repeat, seed) not in tested]

        jobs = tests_for("default", 0, SB3_DEFAULT)
        for repeat in range(n_repeats):
            for method in METHODS:
                if (method, repeat) in searched:
                    jobs += tests_for(method, repeat, best_config(saved, method, repeat))
                else:
                    jobs.append(pool.submit(run_search, method, repeat))

        while jobs:
            finished, waiting = wait(jobs, return_when=FIRST_COMPLETED)
            jobs = list(waiting)
            for job in finished:
                records = job.result()
                out.writelines(json.dumps(r) + "\n" for r in records)
                out.flush()  # save each job as it finishes
                method, repeat = records[0]["method"], records[0]["repeat"]
                print(f"{records[0]['stage']} {method} repeat {repeat} done", flush=True)
                if records[0]["stage"] == "search":
                    jobs += tests_for(method, repeat, best_config(records, method, repeat))


def analyze():
    """print the statistics and draw the figure"""
    rng = np.random.default_rng(0)  # reproducible bootstrap

    def bootstrap_ci(values):
        picks = rng.integers(0, len(values), size=(20_000, len(values)))
        means = np.array([values[p].mean() for p in picks])
        return np.percentile(means, [2.5, 97.5])

    tests = defaultdict(dict)  # (method, repeat) to {seed: reward}
    for r in load_runs():
        if r["stage"] == "test":
            tests[(r["method"], r["repeat"])][r["seed"]] = r["reward"]
    repeats = sorted({r for (m, r) in tests if m in METHODS
                      if all(len(tests.get((k, r), {})) == len(TEST_SEEDS) for k in METHODS)})
    score = {m: np.array([np.mean([tests[(m, r)][s] for s in TEST_SEEDS]) for r in repeats]) for m in METHODS}
    default = np.mean([tests[("default", 0)][s] for s in TEST_SEEDS])

    print(f"{len(repeats)} repeats x {len(TEST_SEEDS)} test seeds   (SB3 default: {default:.0f})\n")
    print(f"{'Method':14s} {'Mean':>6s} {'SD':>5s} {'Median':>7s} {'95% CI':>14s} {'Above -400':>11s}")
    ci = {m: bootstrap_ci(score[m]) for m in METHODS}
    for m, x in score.items():
        print(f"{METHODS[m]:14s} {x.mean():6.0f} {x.std(ddof=1):5.0f} {np.median(x):7.0f} "
              f"{ci[m][0]:6.0f} to {ci[m][1]:4.0f} {(x > -400).sum():8d}/{len(x)}")

    # positive means the first method won
    comparisons = [("dehb", "rs"), ("hb", "rs"), ("de", "rs"), ("dehb", "hb"), ("dehb", "de"), ("hb", "de")]
    diffs = {f"{a}-{b}": score[a] - score[b] for a, b in comparisons}
    # effect of each component
    diffs["effect of allocation"] = (diffs["hb-rs"] + diffs["dehb-de"]) / 2
    diffs["effect of evolution"] = (diffs["de-rs"] + diffs["dehb-hb"]) / 2
    diffs["interaction"] = diffs["dehb-hb"] - diffs["de-rs"]
    print(f"\n{'Comparison':22s} {'Mean':>6s} {'95% CI':>16s} {'W/T/L':>8s} {'Wilcoxon p':>11s}")
    diff_ci = {name: bootstrap_ci(d) for name, d in diffs.items()}
    for name, d in diffs.items():
        p = wilcoxon(d).pvalue if np.any(d != 0) else float("nan")
        wtl = f"{(d > 0).sum()}/{(d == 0).sum()}/{(d < 0).sum()}"
        print(f"{name:22s} {d.mean():6.0f} {diff_ci[name][0]:7.0f} to {diff_ci[name][1]:5.0f} {wtl:>8s} {p:11.4f}")

    # (a) test rewards, (b) paired differences
    colors = {"rs": "#6b6b6b", "de": "#c77c2c", "hb": "#2f6db3", "dehb": "#3a9a5b"}
    jitter = np.random.default_rng(0)  # spreads dots sideways
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw=dict(width_ratios=[1.2, 1.1]))
    for i, m in enumerate(METHODS):
        per_seed = np.array([[tests[(m, r)][sd] for sd in TEST_SEEDS] for r in repeats])
        ax_a.scatter(i + jitter.uniform(-0.18, 0.18, per_seed.shape), per_seed, s=6, color=colors[m], alpha=0.25, lw=0)
        ax_a.scatter(i + jitter.uniform(-0.08, 0.08, len(repeats)), score[m], s=28, marker="D", color=colors[m],
                     edgecolor="black", lw=0.5, zorder=3)
        mean = score[m].mean()
        ax_a.errorbar(i + 0.3, mean, yerr=[[mean - ci[m][0]], [ci[m][1] - mean]], fmt="o", color="black", capsize=4,
                       zorder=4)
    ax_a.axhline(default, ls="--", color="black", lw=1)
    ax_a.text(-0.45, default, " SB3 default", va="bottom", fontsize=8)
    ax_a.set_xticks(range(4), ["RS\nfull budget\nrandom", "DE\nfull budget\nevolved",
                               "HB\nmulti-fidelity\nrandom", "DEHB\nmulti-fidelity\nevolved"], fontsize=8)
    ax_a.set_ylabel("Test reward")
    ax_a.set_title(f"(a) Test reward, {len(repeats)} repeats x {len(TEST_SEEDS)} unseen seeds\n"
                   "dots = seeds, diamonds = repeat means, black = mean and 95% CI", fontsize=9)
    panel_b = [("hb-rs", "hb", "Allocation only\nHB - RS"), ("de-rs", "de", "Evolution only\nDE - RS"),
               ("dehb-rs", "dehb", "Both\nDEHB - RS"), ("dehb-hb", "dehb", "Evolution added\nDEHB - HB")]
    for i, (key, m, _) in enumerate(panel_b):
        d, (lo, hi) = diffs[key].round(1), diff_ci[key]
        ax_b.scatter(i + jitter.uniform(-0.1, 0.1, len(d)), d, s=20, color=colors[m], alpha=0.7)
        ax_b.errorbar(i + 0.28, diffs[key].mean(), yerr=[[diffs[key].mean() - lo], [hi - diffs[key].mean()]],
                      fmt="o", color="black", capsize=4)
    ax_b.axhline(0, color="black", lw=0.8)
    ax_b.set_xticks(range(4), [label for _, _, label in panel_b], fontsize=8)
    ax_b.set_ylabel("Paired difference in test reward")
    ax_b.set_title("(b) Paired differences per repeat (above 0 = first method better)", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "figure_report.png"), dpi=150)


if __name__ == "__main__":
    commands = {"analyze": analyze, "run": run_everything}
    command = sys.argv[1] if len(sys.argv) > 1 else "analyze"
    args = [int(a) if a.isdigit() else a for a in sys.argv[2:]]  # numbers to ints
    if command not in commands:
        sys.exit(__doc__)
    commands[command](*args)
