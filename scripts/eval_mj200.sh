#!/usr/bin/env bash
# Evaluate every saved policy in MuJoCo 2.0 (100 episodes) into results/*.jsonl. CPU only, PAR jobs at a time, in the
# evaluation environment (PY_EVAL). Records already in a file are skipped, so the script can be rerun.
#   BASE=50000 (default)  selection episodes, initial-state seeds 50000-50099  -> results/<name>_eval_mj200.jsonl
#   BASE=60000            independent evaluation episodes, seeds 60000-60099   -> results/<name>_eval_mj200_base60000.jsonl
#
#   name              policies                                   kind
#   bc                checkpoints/bc                             det
#   bc3e5             checkpoints/bc3e5                          det
#   omiga_bc          checkpoints/omiga_bc/eta*                  det
#   omiga             checkpoints/omiga/*/ckpt_final.pt          gauss (OMIGA's own policy)
#   factorial_target  checkpoints/factorial_target               A gauss, L latmse, G actgauss, B det
#   factorial_weight  checkpoints/factorial_weight               C gauss, D det
#   alpha1            checkpoints/alpha1 (scripts/run_alpha1.sh)  OMIGA's own policy and OMIGA+BC, HalfCheetah medium
# The paper uses both episode sets for bc, bc3e5, omiga_bc and omiga, the selection episodes for the two factorial
# files, and for alpha1 the selection episodes (all policies) and the independent episodes (OMIGA's own policy).
# DRY=1 prints the list of evaluations without running them.
source "$(dirname "$0")/common.sh"
export CUDA_VISIBLE_DEVICES= BASE=${BASE:-50000}
if [ $BASE = 50000 ]; then export SUF=_eval_mj200.jsonl; else export SUF=_eval_mj200_base$BASE.jsonl; fi
kind_of() { case $1 in A|C) echo gauss;; L) echo latmse;; G) echo actgauss;; *) echo det;; esac; }
{
  for b in bc bc3e5; do for d in checkpoints/$b/B-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
    n=$(basename $d); c=${n#B-}; c=${c%-s*}; echo "results/$b$SUF $c det:$d/actor_final.pt::$n"; done; done
  for d in checkpoints/omiga_bc/eta*/TD3BC-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
    e=$(basename $(dirname $d)); e=${e#eta}; n=$(basename $d); c=${n#TD3BC-}; c=${c%-s*}; s=${n##*-s}
    echo "results/omiga_bc$SUF $c det:$d/actor_final.pt::$c-eta$e-s$s"; done
  for d in checkpoints/omiga/OMIGA-*-s[0-9]; do [ -f $d/ckpt_final.pt ] || continue
    n=$(basename $d); c=${n#OMIGA-}; c=${c%-s*}; echo "results/omiga$SUF $c gauss:$d/ckpt_final.pt::$n"; done
  for d in checkpoints/alpha1/omiga/OMIGA-*-s[0-9]; do [ -f $d/ckpt_final.pt ] || continue
    n=$(basename $d); c=${n#OMIGA-}; c=${c%-s*}; echo "results/alpha1$SUF $c gauss:$d/ckpt_final.pt::$n"; done
  if [ $BASE = 50000 ]; then
    for k in target weight; do for d in checkpoints/factorial_$k/[A-Z]-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
      n=$(basename $d); a=${n%%-*}; c=${n#*-}; c=${c%-s*}
      echo "results/factorial_${k}$SUF $c $(kind_of $a):$d/actor_final.pt::$n"; done; done
    for d in checkpoints/alpha1/omiga_bc/eta*/TD3BC-*-s[0-9]; do [ -f $d/actor_final.pt ] || continue
      e=$(basename $(dirname $d)); e=${e#eta}; n=$(basename $d); c=${n#TD3BC-}; c=${c%-s*}; s=${n##*-s}
      echo "results/alpha1$SUF $c det:$d/actor_final.pt::$c-eta$e-s$s"; done
  fi
} > logs/eval_jobs.txt
if [ -n "$DRY" ]; then cat logs/eval_jobs.txt; exit 0; fi
xargs -P $PAR -L 1 bash -c '$PY_EVAL -m omiga_rev.eval_mj200 --base $BASE --out $0 --cell $1 "$2"' < logs/eval_jobs.txt
# the records carry seed/eta/arm fields for the analysis scripts
$PY_EVAL - <<'PYEOF'
import glob, json, os, re
for path in glob.glob("results/*" + os.environ["SUF"]):
    rows = [json.loads(l) for l in open(path)]
    for r in rows:
        r["seed"] = int(re.search(r"-s(\d)$", r["run"])[1])
        m = re.search(r"-eta([\d.]+)-s\d$", r["run"])
        if m: r["eta"] = float(m[1])
        if re.match(r"[AC-Z]-", r["run"]): r["arm"] = r["run"][0]
    open(path, "w").write("".join(json.dumps(r) + "\n" for r in rows))
PYEOF
