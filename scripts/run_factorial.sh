#!/usr/bin/env bash
# The controlled comparison of Section V and Appendix C: 12 datasets, seeds 0-4, 10^5 steps.
#   target  (Table 3)  omiga_rev/bc_target.py, arms B A L G (action/latent target x MSE/NLL), unweighted
#                      -> checkpoints/factorial_target
#   weight  (Table 6)  omiga_rev/bc_weighted.py, arms C D (latent NLL / action MSE with OMIGA's advantage weights)
#                      -> checkpoints/factorial_weight
# Both load the OMIGA checkpoint of the same seed (the weighted arms use its critic). On Ant medium-replay the critics
# of seeds 1-3 diverged, so the weighted arms of the paper use seeds 0 and 4 there.
source "$(dirname "$0")/common.sh"
job() {  # kind cell seed
  read -r sc conf dt <<< "$(split_cell $2)"
  if [ $1 = target ]; then
    $PY -m omiga_rev.bc_target --arms B A L G --weighted 0 --ckpt checkpoints/omiga/OMIGA-$2-s$3 --scenario $sc \
      --agent_conf $conf --data_type $dt --seed $3 --device cuda:0 --steps 100000 --out checkpoints/factorial_target
  else
    $PY -m omiga_rev.bc_weighted --arms C D --ckpt checkpoints/omiga/OMIGA-$2-s$3 --scenario $sc \
      --agent_conf $conf --data_type $dt --seed $3 --device cuda:0 --steps 100000 --out checkpoints/factorial_weight
  fi > logs/factorial_$1-$2-s$3.log 2>&1 && echo "[done] $1 $2 s$3" || echo "[FAIL] $1 $2 s$3"
}
{ for c in $CELLS; do for s in $SEEDS; do echo "target $c $s"; done; done
  for c in $CELLS; do for s in $SEEDS; do
    [ $c = Ant-v2-2x4-medium-replay ] && [ $s != 0 ] && [ $s != 4 ] && continue
    echo "weight $c $s"; done; done; } | run_jobs
