# Same Critic, Different Policy: Revisiting OMIGA in Offline Multi-Agent Reinforcement Learning

Code and evaluation records for the paper (B. Park, U. Jung, K. Jang, 2026, manuscript under review).

The paper re-examines OMIGA (Wang et al., NeurIPS 2023) on the twelve Multi-Agent MuJoCo datasets released with it:

* behavior cloning, evaluated in the simulator version that generated the datasets, matches or exceeds the
  published OMIGA results on most datasets (Table 2).
* the cause is OMIGA's policy extraction: it fits a tanh-squashed Gaussian to the dataset actions through
  `atanh`, and the many logged actions at or beyond the action bound all collapse onto the same latent target
  ±8.32 (Fig. 3, Table 3).
* **OMIGA+BC** keeps OMIGA's critic frozen and replaces only the extraction with a TD3+BC objective in the action
  space. Fitting in the action space removes the collapse, and following the critic's gradient adds further gains on
  several datasets, which together recover much of the gap to recent methods (Table 4, Table 7).

Tables 2-4 and 6-12 and Figs. 1-4 of the paper can be regenerated from the records in `results/` without a GPU
(`scripts/make_paper.sh`). Every experiment of ours can be rerun from the scripts in `scripts/`. Table and section
numbers refer to the revised manuscript.

## Layout

```
omiga_rev/                  the code
  omiga.py, networks.py, dataset.py     OMIGA, ported from the released code (commit 39851c0), unchanged
  envs/ma_mujoco.py, obsk.py            Multi-Agent MuJoCo wrapper on gymnasium + MuJoCo 3 (training-time evaluation only)
  envs/mj200_env.py                     the same observation on gym 0.10.8 + mujoco-py 2.0 (every reported return)
  train_omiga.py                        OMIGA critic (and OMIGA's own policy), 10^6 steps
  bc_weighted.py                        behavior cloning (Tables 2, 4) and the weighting experiment (Table 6)
  bc_target.py                          target space x loss (Table 3)
  omiga_bc.py                           OMIGA+BC: TD3+BC actor on the frozen critic (Tables 4, 7)
  eval_mj200.py                         evaluation protocol: MuJoCo 2.0, 100 episodes; initial-state seeds 50000-50099
                                        (selection episodes) or 60000-60099 (independent evaluation episodes)
  diagnostics/                          action spread, over-estimation and deviation (Appendix E)
scripts/                    drivers for the experiments (GPU) and the evaluation (CPU)
analysis/                   one script per table or figure, reading results/
results/                    evaluation records of every policy in the paper (jsonl), dataset statistics, diagnostics
reproductions/              settings of the B3C and OMSD reproductions (Appendix F)
paper/tables, paper/figures what the analysis scripts write
envs/                       the two conda environments
```

Two environments are needed, because the released datasets were generated with MuJoCo 2.0 and the Ant observation
(contact forces) differs under MuJoCo 3:

* `envs/train.yml` (Python 3.11, PyTorch, gymnasium 1.3, mujoco 3.11): training and analysis.
* `envs/eval_mj200.yml` (Python 3.9, gym 0.10.8, mujoco-py 2.0.2.13, MuJoCo 2.0): evaluation and the diagnostics.
  The comments in that file give the five install steps (MuJoCo 2.0 binaries, `LD_LIBRARY_PATH`, the environment,
  a `libOSMesa.so` link, then `pip install --no-build-isolation mujoco-py==2.0.2.13`).

## Data

The twelve Multi-Agent MuJoCo datasets are the ones released with OMIGA. Download them from the OMIGA authors'
Tsinghua Cloud folder, https://cloud.tsinghua.edu.cn/d/dcf588d659214a28a777/ (linked from
https://github.com/ZhengYinan-AIR/OMIGA), and place the hdf5 files in `data/` with their original names:

```
data/Hopper-v2-3x1-{expert,medium-expert,medium,medium-replay}.hdf5
data/HalfCheetah-v2-6x1-{expert,medium-expert,medium,medium-replay}.hdf5
data/Ant-v2-2x4-{expert,medium-expert,medium,medium-replay}.hdf5
```

They are read as released, nothing is converted. `data/` is git-ignored.

## Reproducing the paper from the records

```
conda env create -f envs/train.yml && conda activate omiga-train
bash scripts/make_paper.sh
```

| Paper | Script | Input (`results/`) |
|---|---|---|
| Fig. 1, Fig. 2 | `analysis/make_fig_dataset.py` | `data/` |
| Fig. 3 | `analysis/make_fig_action_latent.py` | `data/` |
| Table 1 (out-of-bound and sigma_10 columns) | `analysis/make_fig_dataset.py`, `omiga_rev/diagnostics/spread.py` | `dataset_summary.json`, `action_spread.json` |
| Table 2, Table 10 | `analysis/make_table_bc.py` | `bc_eval_mj200.jsonl`, `dataset_summary.json` |
| Table 3, Table 6, Table 11, Table 12 | `analysis/make_table_factorial.py` | `factorial_{target,weight}_eval_mj200.jsonl` |
| Table 4 | `analysis/make_table_compare.py` | `{omiga,bc3e5,omiga_bc}_eval_mj200_base60000.jsonl`, `omiga_bc_eval_mj200.jsonl` |
| Table 7, Appendix D | `analysis/make_table_eta.py` | `omiga_bc_eval_mj200.jsonl`, `omiga_bc_eval_mj200_base60000.jsonl` |
| Table 8, Fig. 4 | `omiga_rev/diagnostics/analyze.py`, `analysis/make_fig_spread.py` | `action_spread.json`, `diagnostics/` |
| Table 9, Appendix F | `analysis/make_table_repro.py` | `omiga_eval_mj200_base60000.jsonl`, `alpha1_eval_mj200*.jsonl`, `repro/` |

The tables are written to `paper/tables/` in Markdown, with the intervals of Appendix G next to the values they belong to.

Each record in `results/*_eval_mj200*.jsonl` holds the 100 episode returns and lengths of one policy, so other
statistics can be computed from them. Files without a suffix use the selection episodes (initial-state seeds
50000-50099), and files ending in `_base60000` use the independent evaluation episodes (seeds 60000-60099). The value
of eta is selected on the first set, and Tables 4, 7 and 9 report the second. `results/dataset_summary.json` holds the dataset statistics of Section IV
(episode-return statistics and the share of out-of-bound actions of each dataset, written by `make_fig_dataset.py`).
`data/` is needed only for the dataset figures.

## Rerunning the experiments

Every driver in `scripts/` runs one experiment over all its datasets and seeds: `bash scripts/<name>.sh` is the whole
experiment. The drivers read a few environment variables (`scripts/common.sh`): `PY` (python of the training
environment, default `python`), `PY_EVAL` (python of the evaluation environment), `GPUS` (GPU ids, default `0`),
`PAR` (jobs per GPU, default 3), `SEEDS` (default `0 1 2 3 4`). Runs whose checkpoint already exists are skipped,
logs go to `logs/`. For example, `GPUS="0 1" PAR=4 bash scripts/run_bc.sh` trains the 120 behavior-cloning actors
four at a time on each of two GPUs.

**Step 0: the OMIGA critics** (needed by every later step: the critic is frozen and reused, and the other scripts
read the dataset config from the checkpoint of the same seed)

```
bash scripts/train_critics.sh      # OMIGA, 12 datasets x seeds 0-4, 10^6 steps, released hyperparameters, alpha 10
                                   # -> checkpoints/omiga/OMIGA-<cell>-s<seed>/ckpt_final.pt   (~10 GPU-hours per run)
```

**Table 2 and Table 4: behavior cloning**

```
bash scripts/run_bc.sh             # deterministic actor, squared error, 12 datasets x seeds 0-4
                                   # 10^5 steps     -> checkpoints/bc/B-<cell>-s<seed>/actor_final.pt      (Table 2)
                                   # 3 x 10^5 steps -> checkpoints/bc3e5/B-<cell>-s<seed>/actor_final.pt   (Table 4)
bash scripts/eval_mj200.sh         # -> results/bc_eval_mj200.jsonl, results/bc3e5_eval_mj200.jsonl
python analysis/make_table_bc.py   # Table 2, Table 10 -> paper/tables/table_bc.md
```

**Table 3 and Table 6: the controlled comparison** (target space x loss, and the OMIGA weighting, 12 datasets x seeds 0-4)

```
bash scripts/run_factorial.sh             # bc_target.py arms B A L G -> checkpoints/factorial_target
                                          # bc_weighted.py arms C D   -> checkpoints/factorial_weight
bash scripts/eval_mj200.sh                # -> results/factorial_{target,weight}_eval_mj200.jsonl
python analysis/make_table_factorial.py   # Tables 3, 6, 11, 12 -> paper/tables/table_factorial_{target,weight}.md
```

**Table 4 and Table 7: OMIGA+BC**

```
bash scripts/run_omiga_bc.sh              # TD3+BC actor on the frozen critic of the same seed, eta in {0, 2.5, 5, 10, 40},
                                          # 3 x 10^5 steps, 12 datasets x seeds 0-4 -> checkpoints/omiga_bc/eta<eta>/
bash scripts/eval_mj200.sh                # selection episodes   -> results/{omiga_bc,omiga,bc3e5}_eval_mj200.jsonl
BASE=60000 bash scripts/eval_mj200.sh     # independent episodes -> results/{omiga_bc,omiga,bc3e5}_eval_mj200_base60000.jsonl
python analysis/make_table_compare.py     # Table 4 -> paper/tables/table_compare.md
python analysis/make_table_eta.py         # Table 7 -> paper/tables/table_eta.md
```

**Table 9: reproductions (Appendix F)**

```
bash scripts/run_alpha1.sh                # HalfCheetah medium with alpha = 1: OMIGA and OMIGA+BC -> checkpoints/alpha1/
bash scripts/eval_mj200.sh; BASE=60000 bash scripts/eval_mj200.sh    # -> results/alpha1_eval_mj200*.jsonl
python analysis/make_table_repro.py       # Table 9 -> paper/tables/table_repro.md
```

OMIGA's own policy is stored in the checkpoints of step 0 and is evaluated by `scripts/eval_mj200.sh`
(`results/omiga_eval_mj200*.jsonl`). B3C is trained with its authors' code. OMSD uses the authors' models and updates
with our own driver. `reproductions/README.md` gives the settings, and `results/repro/` holds the per-seed records.

**Table 8 and Fig. 4: critic diagnostics (Appendix E)**

```
bash scripts/run_diagnostics.sh           # action spread (results/action_spread.json), then over-estimation and deviation
                                          # of every (dataset, seed, eta) in MuJoCo 2.0 -> results/diagnostics/, Table 8
python analysis/make_fig_spread.py        # Fig. 4 -> paper/figures/action_spread.png
```

**Fig. 1, Fig. 2, Fig. 3: dataset statistics** (no training, only `data/`)

```
python analysis/make_fig_dataset.py       # -> paper/figures/dataset_{returns,actions}.png, results/dataset_summary.json
python analysis/make_fig_action_latent.py # -> paper/figures/action_latent_Hopper-v2-3x1-expert.png
```

`scripts/eval_mj200.sh` evaluates every policy found under `checkpoints/` that is not yet in `results/` (MuJoCo 2.0,
CPU, 100 episodes; initial-state seeds 50000-50099, or 60000-60099 with `BASE=60000`), so it can be run once after all
training or after each step.
It needs the evaluation environment: `PY_EVAL=<python of envs/eval_mj200.yml> PAR=16 bash scripts/eval_mj200.sh`.
`scripts/make_paper.sh` runs all the analysis scripts at once.

Settings are the ones listed in Appendix B of the paper and are the defaults of each script. Three of the five Ant
medium-replay critics (seeds 1-3) diverged during training (|Q_tot| ≈ 1e10). They are kept in Tables 4 and 7, and
the weighted arms of Table 6 and the diagnostics of Table 8 use seeds 0 and 4 only, as stated in the paper.

Single runs, e.g.

```
python -m omiga_rev.train_omiga --scenario Hopper-v2 --agent_conf 3x1 --data_type medium --seed 0 --out_dir checkpoints/omiga
python -m omiga_rev.omiga_bc --ckpt checkpoints/omiga/OMIGA-Hopper-v2-3x1-medium-s0 --scenario Hopper-v2 --agent_conf 3x1 \
    --data_type medium --seed 0 --eta 5 --out_dir checkpoints/omiga_bc/eta5
python -m omiga_rev.eval_mj200 --out results/my_eval.jsonl --cell Hopper-v2-3x1-medium \
    det:checkpoints/omiga_bc/eta5/TD3BC-Hopper-v2-3x1-medium-s0/actor_final.pt::hopper-medium-eta5-s0      # eval env
```

## Notes on the code

The algorithm, networks and dataset code of OMIGA are the released files. The environment code was replaced
because the released gym 0.17 / mujoco-py stack no longer installs. The critic is trained from the dataset alone,
so it does not depend on the environment. The MuJoCo 3 environment serves only the evaluations logged during
training. All reported returns use the MuJoCo 2.0 environment (`omiga_rev/envs/mj200_env.py`), whose
observation and action mapping were validated by replaying dataset transitions.

## Reference

OMIGA: X. Wang, H. Xu, Y. Zheng, X. Zhan, "Offline multi-agent reinforcement learning with implicit global-to-local
value regularization," NeurIPS 2023. https://github.com/ZhengYinan-AIR/OMIGA
