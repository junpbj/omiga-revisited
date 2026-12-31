#!/usr/bin/env bash
# HalfCheetah medium with alpha = 1, the value the OMIGA paper reports for this dataset (Appendix F). The released OMIGA
# code and every other run of this repository use alpha = 10. Seeds 0-4:
#   checkpoints/alpha1/omiga/OMIGA-<cell>-s<seed>/ckpt_final.pt                 OMIGA, 10^6 steps, alpha = 1
#   checkpoints/alpha1/omiga_bc/eta<eta>/TD3BC-<cell>-s<seed>/actor_final.pt    OMIGA+BC on that critic, 3 x 10^5 steps
# Then: bash scripts/eval_mj200.sh; BASE=60000 bash scripts/eval_mj200.sh   -> results/alpha1_eval_mj200*.jsonl
source "$(dirname "$0")/common.sh"
C=HalfCheetah-v2-6x1-medium; ETAS=${ETAS:-"0 2.5 5 10 40"}
job() {  # seed
  local ck=checkpoints/alpha1/omiga/OMIGA-$C-s$1
  [ -f $ck/ckpt_final.pt ] || $PY -m omiga_rev.train_omiga --scenario HalfCheetah-v2 --agent_conf 6x1 --data_type medium \
    --seed $1 --device cuda:0 --alpha 1 --total_iterations 1000000 --log_iterations 50000 --num_evaluation 10 \
    --ckpt_iterations 100000 --out_dir checkpoints/alpha1/omiga > logs/alpha1-omiga-s$1.log 2>&1 \
    || { echo "[FAIL] alpha1 critic s$1"; return; }
  for e in $ETAS; do
    [ -f checkpoints/alpha1/omiga_bc/eta$e/TD3BC-$C-s$1/actor_final.pt ] && continue
    $PY -m omiga_rev.omiga_bc --ckpt $ck --scenario HalfCheetah-v2 --agent_conf 6x1 --data_type medium --seed $1 --eta $e \
      --device cuda:0 --total_iterations 300000 --out_dir checkpoints/alpha1/omiga_bc/eta$e \
      > logs/alpha1-omiga_bc-s$1-eta$e.log 2>&1 && echo "[done] alpha1 s$1 eta$e" || echo "[FAIL] alpha1 s$1 eta$e"
  done
}
for s in $SEEDS; do echo "$s"; done | run_jobs
