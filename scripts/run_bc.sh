#!/usr/bin/env bash
# Behavior cloning: deterministic actor, squared error, seeds 0-4 on the 12 datasets (omiga_rev/bc_weighted.py, arm B).
#   checkpoints/bc/B-<cell>-s<seed>/actor_final.pt      10^5 steps      (Table 2, and the action-space MSE of Table 3)
#   checkpoints/bc3e5/B-<cell>-s<seed>/actor_final.pt   3 x 10^5 steps  (Table 4, the budget of OMIGA+BC)
# The script loads the OMIGA checkpoint of the same seed to read its config; the unweighted arm B never uses the critic.
source "$(dirname "$0")/common.sh"
job() {  # dir steps eval_every cell seed
  local d=checkpoints/$1/B-$4-s$5
  [ -f $d/actor_final.pt ] && { echo "[skip] $d"; return; }
  read -r sc conf dt <<< "$(split_cell $4)"
  $PY -m omiga_rev.bc_weighted --arms B --ckpt checkpoints/omiga/OMIGA-$4-s$5 --scenario $sc --agent_conf $conf \
    --data_type $dt --seed $5 --device cuda:0 --steps $2 --eval_every $3 --out checkpoints/$1 > logs/$1-$4-s$5.log 2>&1 \
    && echo "[done] $d" || echo "[FAIL] $d"
}
for b in "bc 100000 10000" "bc3e5 300000 50000"; do for c in $CELLS; do for s in $SEEDS; do echo "$b $c $s"; done; done; done | run_jobs
