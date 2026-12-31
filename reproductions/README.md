# Reproductions of B3C and OMSD (Appendix F, Table 9)

Both methods are evaluated under the protocol of the paper: MuJoCo 2.0, five seeds, final iterate, deterministic
actions, 100 episodes of at most 1000 steps from the initial-state seeds 60000-60099. The per-seed records are in
`results/repro/`, and `analysis/make_table_repro.py` builds Table 9 from them. The reproduction of OMIGA itself
uses the code of this repository (`scripts/train_critics.sh`, `scripts/run_alpha1.sh`).

## B3C

* Code: https://github.com/wjkim1202/B3C_OfflineMARL, commit `481e913`, unchanged except for
  `b3c_save_checkpoint.patch`, which saves the final policy and the configuration when `B3C_OUT` is set.
* Training: `run_mujoco.py`, FACMAC+B3C with the non-monotonic mixer, 10^6 steps, seeds 0-4, full observability as
  in the datasets.

  ```
  B3C_OUT=<run_dir> python run_mujoco.py --seed <seed> --coeff_rl <alpha> --clipq <M> --bc 1 --coeff_bc 1 \
      --mixer nonmono --offline_ver <0 expert | 1 medium-expert | 2 medium | 3 medium-replay> \
      --scenario <scenario> --agent_conf <conf> --algo FACMAC --agent_obsk -100 --full_observability 1 --wandb False
  ```

* Hyperparameters, from Table 3 of the B3C paper (`coeff_bc` = 1 everywhere):

  | Task | expert | medium-expert | medium | medium-replay |
  |---|---|---|---|---|
  | Hopper 3x1, `coeff_rl` | 16 | 1 | 8 | 0.25 (`clipq` 0.1) |
  | HalfCheetah 6x1, `coeff_rl` | 16 | 16 | 16 | 16 |
  | Ant 2x4, `coeff_rl` | 1 | 0.5 | 1 | 1 |

  `clipq` is 1 except on Hopper medium-replay.
* Evaluation: `eval_b3c.py` (run in the evaluation environment, with `B3C_ROOT` pointing to the B3C repository).
* The B3C paper does not state the number of seeds for these datasets. The Welch intervals of Table 9 assume five.

## OMSD

* Code: https://github.com/qiaodan-cuhk/OMSD, commit `42f123f`. The model classes and the critic and behavior-model
  updates are the authors'. The three stages are run by our own driver, which loads the OMIGA datasets directly and
  follows the authors' sequential policy update (`SRPO.update_SRPO_policy_ordered`). The driver is not part of this
  repository.
* Critic: joint IQL critic, twin Q and V with two hidden layers of 256 units, expectile 0.7, batch 1024, Adam at
  3e-4, 2 x 10^6 steps, checkpoint at 1.8 x 10^6 steps (epoch 179 of 200, as in the authors' scripts).
* Behavior model: one conditional diffusion model per agent in the sequential order 0-1-2-..., batch 512, AdamW at
  3e-4 with cosine decay, 2 x 10^6 steps, checkpoint at 1.8 x 10^6 steps.
* Policy: deterministic policy per agent, Adam at 3e-4 with cosine decay, batch 512, 10^6 steps.
* Coefficient beta: the OMSD paper lists beta only for the two-agent HalfCheetah datasets of OMAR. We use these
  values, 0.001 for expert, 0.005 for medium and 0.05 for medium-replay, and 0.005 for medium-expert, which the
  paper does not list.
* Seeds: 42, 99, 1000, 9999 and 23477, the seeds of the authors' scripts. As in those scripts, the seeds apply to the
  policy stage. The five policies of a dataset share one critic and one behavior model (seed 42).
* The reproduced returns are below the reported ones on several datasets, and training fails on Ant medium-replay
  (Table 9). These gaps may come from the settings above and not from the method.
