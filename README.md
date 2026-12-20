# Action-history augmentation for delayed genotype readings in RL-guided antibiotic cycling

Code, configurations and raw results for the BIOE70077 (Reinforcement Learning for Bioengineers, Imperial College London) research paper. 
The paper asks one question: when the genotype reading that a DQN agent receives is `d` steps old, does giving the agent the drugs administered since that reading restore performance?

Three agents are compared on the empirical 16-genotype, 15 beta-lactam *E. coli* landscapes of Mira et al. (2015), inside the `evo_dm` simulator of Weaver et al. (PNAS 121(16), e2303165121, 2024):

| mode | what the network sees |
|---|---|
| `state` | the stale genotype reading only |
| `history` | the stale reading plus the drugs given since that reading |
| `decoy` | the stale reading plus random drugs (same input size as `history`) |
| `repo` | the repository's own agent (Conv1D, true current genotype); used for the no-delay reference and experiment E8 |

Author: Sai Shivani Balamurugan (CID 06084042). 
The paper itself is not part of this repository.

## What is inherited and what is new

* **Inherited (GPL-3.0):** the `evodm` package from <https://github.com/DavisWeaver/evo_dm> (Davis Weaver and Jeff Maltas), commit `d975114`: the evolutionary simulator, the exact dynamic-programming solver and the original DQN agent.
* **New in this repository:** the true observation delay and the three observation modes, the greedy evaluation phase, the experiment runner `run_experiment.py`, all configuration files in `configs/`, all analysis and figure scripts in `scripts/`, the tests added in `evodm/test/`, and the documentation. 
  Every change to an inherited file is listed in [`CHANGES.md`](CHANGES.md).
* **Frozen design:** the hypotheses, metrics and thresholds were written down before the main runs in [`DESIGN_FREEZE.md`](DESIGN_FREEZE.md) (tag `design-freeze`).
* **AI assistance:** most of the code changes, scripts, tests and documentation were written with Claude (Anthropic) under the author's direction. The paper's generative-AI statement gives the details.

## Setup

Tested on macOS (Apple M1, 8 GB RAM, CPU only) with Python 3.9.25 and TensorFlow 2.11.

```
git clone https://github.com/SaiShivani-1603/evodm-delay-history.git
cd evodm-delay-history
git checkout submission            # the version submitted with the paper
conda env create -f environment.yml
conda activate antibio
python -m pip install -e .
python -m pytest evodm/test -q --deselect evodm/test/test_evol_game.py::test_init_dense
```

`environment.yml` was exported on macOS; `requirements-frozen.txt` lists the pinned pip packages for other platforms. 
`ENVIRONMENT.txt` records the software and hardware versions of the runs.

One inherited test, `test_init_dense`, already fails in the original upstream code (commit `d975114`) and is deselected; the other 140 tests pass.

## Quick path: reproduce every table, number and figure from the committed raw results (a few minutes)

All raw results are in `results/raw/`, so nothing has to be retrained to check the paper's numbers.

```
python scripts/fixed_cycles.py            # exhaustive reading-free fixed-cycle baseline (C3)
python scripts/analyze.py                 # main batch: Table I, Table II, mismatch results (H1-H3)
python scripts/mechanism.py               # drug-switch analysis (C4)
python scripts/analyze_ext.py             # extensions E1-E7 (Table III)
python scripts/analyze_e8.py              # E8: the repository's own delay option
mkdir -p figures
python scripts/make_figures.py results/raw figures      # Figs 1, 3, 4, 5, 6 and figure_numbers.json
python scripts/fig2_headline.py results/raw figures     # Fig 2
python scripts/fig7_episodes.py results/raw figures     # Fig 7
```

The figures are written as vector PDFs (and PNG previews) to `figures/`; the committed copies in `figures/` were produced by these commands.

## Full path: rerun the experiments

One run trains for 500 episodes and takes about 26 minutes on the laptop above when run alone. The 64-run main

cat > README.md <<'EOF'
# Action-history augmentation for delayed genotype readings in RL-guided antibiotic cycling

Code, configurations and raw results for the BIOE70077 (Reinforcement Learning for Bioengineers, Imperial College London) research paper. 
The paper asks one question: when the genotype reading that a DQN agent receives is `d` steps old, does giving the agent the drugs administered since that reading restore performance?

Three agents are compared on the empirical 16-genotype, 15 beta-lactam *E. coli* landscapes of Mira et al. (2015), inside the `evo_dm` simulator of Weaver et al. (PNAS 121(16), e2303165121, 2024):

| mode | what the network sees |
|---|---|
| `state` | the stale genotype reading only |
| `history` | the stale reading plus the drugs given since that reading |
| `decoy` | the stale reading plus random drugs (same input size as `history`) |
| `repo` | the repository's own agent (Conv1D, true current genotype); used for the no-delay reference and experiment E8 |

Author: Sai Shivani Balamurugan (CID 06084042). 
The paper itself is not part of this repository.

## What is inherited and what is new

* **Inherited (GPL-3.0):** the `evodm` package from <https://github.com/DavisWeaver/evo_dm> (Davis Weaver and Jeff Maltas), commit `d975114`: the evolutionary simulator, the exact dynamic-programming solver and the original DQN agent.
* **New in this repository:** the true observation delay and the three observation modes, the greedy evaluation phase, the experiment runner `run_experiment.py`, all configuration files in `configs/`, all analysis and figure scripts in `scripts/`, the tests added in `evodm/test/`, and the documentation. 
  Every change to an inherited file is listed in [`CHANGES.md`](CHANGES.md).
* **Frozen design:** the hypotheses, metrics and thresholds were written down before the main runs in [`DESIGN_FREEZE.md`](DESIGN_FREEZE.md) (tag `design-freeze`).
* **AI assistance:** most of the code changes, scripts, tests and documentation were written with Claude (Anthropic) under the author's direction. The paper's generative-AI statement gives the details.

## Setup

Tested on macOS (Apple M1, 8 GB RAM, CPU only) with Python 3.9.25 and TensorFlow 2.11.

```
git clone https://github.com/SaiShivani-1603/evodm-delay-history.git
cd evodm-delay-history
git checkout submission            # the version submitted with the paper
conda env create -f environment.yml
conda activate antibio
python -m pip install -e .
python -m pytest evodm/test -q --deselect evodm/test/test_evol_game.py::test_init_dense
```

`environment.yml` was exported on macOS; `requirements-frozen.txt` lists the pinned pip packages for other platforms. 
`ENVIRONMENT.txt` records the software and hardware versions of the runs.

One inherited test, `test_init_dense`, already fails in the original upstream code (commit `d975114`) and is deselected; the other 140 tests pass.

## Quick path: reproduce every table, number and figure from the committed raw results (a few minutes)

All raw results are in `results/raw/`, so nothing has to be retrained to check the paper's numbers.

```
python scripts/fixed_cycles.py            # exhaustive reading-free fixed-cycle baseline (C3)
python scripts/analyze.py                 # main batch: Table I, Table II, mismatch results (H1-H3)
python scripts/mechanism.py               # drug-switch analysis (C4)
python scripts/analyze_ext.py             # extensions E1-E7 (Table III)
python scripts/analyze_e8.py              # E8: the repository's own delay option
mkdir -p figures
python scripts/make_figures.py results/raw figures      # Figs 1, 3, 4, 5, 6 and figure_numbers.json
python scripts/fig2_headline.py results/raw figures     # Fig 2
python scripts/fig7_episodes.py results/raw figures     # Fig 7
```

The figures are written as vector PDFs (and PNG previews) to `figures/`; the committed copies in `figures/` were produced by these commands.

## Full path: rerun the experiments

One run trains for 500 episodes and takes about 26 minutes on the laptop above when run alone. The 64-run main batch took 30.6 compute-hours; E8 took roughly 3 to 4 hours.

```
python run_experiment.py configs/main/main_history_d2_s10.json    # a single run
caffeinate -i scripts/run_all.sh configs/main 4                   # a whole batch, 4 in parallel
```

`scripts/run_all.sh [config_dir] [parallel_jobs]` skips finished runs, so an interrupted batch can be restarted, and writes one log per run to `logs/`. 
The configuration files are already committed; `scripts/make_configs.py` and `scripts/make_extension_configs*.py` regenerate them.

| batch (`configs/...`) | experiment |
|---|---|
| `main` | main batch (64 runs): `state`, `history`, `decoy` at delays 1 to 3, no-delay references |
| `ext_long`, `ext_long_more` | E1, E6: 1,500 training episodes (seeds 10-14 and 15-17) |
| `ext_conv`, `ext_conv_more` | E2, E6: Conv1D network (seeds 10-14 and 15-17) |
| `ext_seeds` | E3: extra seeds at delays 1 and 3 |
| `ext_noise25`, `ext_noise50` | E4: corrupted genotype readings (25% and 50%) |
| `ext_extra` | E5: longer pre-reading action history |
| `ext_random` | E7: randomly generated correlated landscapes |
| `ext_repo_delay` | E8: the repository's own delay option |

Each run writes to `results/raw/`:

* `<id>.csv`: per-episode fitness during training
* `<id>_eval.csv`: greedy evaluation (epsilon = 0) on 50 fresh episodes
* `<id>_trace.csv`: the drugs chosen in the evaluation episodes
* `<id>_record.json`: configuration, git commit, software versions, hardware and compute time

Mean greedy fitness is the mean fitness over the 20 steps of an episode; lower is better (random policy 0.625, exact optimum 0.052, best reading-free two-drug cycle 0.375). 
In the scripts' output, `a +- b` means the mean and the half-width of the 95% t-interval over seeds.

## Layout

```
evodm/            simulator, agents, evaluation (inherited package, modified; see CHANGES.md)
evodm/test/       unit tests
run_experiment.py run one experiment from a JSON configuration
run_baseline.py   earlier command-line runner used for the pilot runs
configs/          one JSON configuration per run, grouped by batch
scripts/          batch runner, analysis scripts and figure scripts
results/raw/      evaluation tables, action traces and run records for every run
logs/             one log per run
figures/          the paper's figures, generated by scripts/
DESIGN_FREEZE.md  hypotheses and thresholds, frozen before the runs
EXPERIMENTS.md    how to run the experiments
REPRODUCTION.md   scaled reproduction of the original paper's results
CHANGES.md        every change to the inherited code
```

## Licence

GPL-3.0, as the inherited code. See [`LICENSE.md`](LICENSE.md).

## Reference

D. T. Weaver, E. S. King, J. Maltas and J. G. Scott, "Reinforcement learning informs optimal treatment strategies to limit antibiotic resistance", *PNAS* 121(16), e2303165121 (2024).
