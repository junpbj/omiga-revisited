"""Tables 3 and 6 of the paper (controlled comparison) and their paired intervals, Tables 11 and 12.

Arms (all 10^5 steps, MuJoCo 2.0, 100 episodes, initial-state seeds 50000-50099, seeds 0-4):
  results/factorial_target_eval_mj200.jsonl   unweighted: A latent NLL (OMIGA's objective without the weights),
                                              L latent MSE, G action NLL, B action MSE (behavior cloning)
  results/factorial_weight_eval_mj200.jsonl   with OMIGA's advantage weights, on the frozen critic of the same seed:
                                              C latent NLL (OMIGA's extraction), D action MSE
On Ant medium-replay the critics of seeds 1-3 diverged, so the weighted arms use seeds 0 and 4 only.
Differences are paired over matched seeds with a 95% t interval.
Writes paper/tables/table_factorial_target.md and table_factorial_weight.md.   Run: python analysis/make_table_factorial.py
"""
import numpy as np
from common import CELLS, by_seed, ms, paired, ci, write

T = by_seed("factorial_target_eval_mj200.jsonl", key=lambda r: (r["arm"], r["cell"]))
W = by_seed("factorial_weight_eval_mj200.jsonl", key=lambda r: (r["arm"], r["cell"]))


def arm(D, a, cell, seeds=None):
    d = D[(a, cell)]; seeds = sorted(d) if seeds is None else seeds
    return np.array([d[s] for s in seeds])


md = ["# Table 3: target space x loss, without advantage weighting", "",
      "| Task | Dataset | Latent NLL (OMIGA) | Latent MSE | Action NLL | Action MSE (BC) |", "|---|---|---|---|---|---|"]
for task, short, cell in CELLS:
    assert all(len(arm(T, a, cell)) == 5 for a in "ALGB"), cell
    md.append(f"| {task} | {short} | " + " | ".join(ms(arm(T, a, cell)) for a in "ALGB") + " |")
md += ["", "# Table 11: action space - latent space for each loss, paired over five seeds", "",
       "| Task | Dataset | NLL | MSE |", "|---|---|---|---|"]
for task, short, cell in CELLS:
    md.append(f"| {task} | {short} | {ci(paired(arm(T, 'G', cell), arm(T, 'A', cell)))} | {ci(paired(arm(T, 'B', cell), arm(T, 'L', cell)))} |")
write("table_factorial_target.md", md)

md = ["# Table 6: latent NLL and action MSE, without and with OMIGA's advantage weights", "",
      "| Task | Dataset | Latent NLL | Latent NLL, weighted | Action MSE | Action MSE, weighted |", "|---|---|---|---|---|---|"]
for task, short, cell in CELLS:
    md.append(f"| {task} | {short} | {ms(arm(T, 'A', cell))} | {ms(arm(W, 'C', cell))} | {ms(arm(T, 'B', cell))} | {ms(arm(W, 'D', cell))} |")
md += ["", "# Table 12: weighted action MSE - weighted latent NLL, paired over matched seeds", "",
       "| Task | Dataset | Seeds | Action MSE - latent NLL |", "|---|---|---|---|"]
for task, short, cell in CELLS:
    seeds = sorted(set(W[("C", cell)]) & set(W[("D", cell)])); c, d = arm(W, "C", cell, seeds), arm(W, "D", cell, seeds)
    md.append(f"| {task} | {short} | {len(seeds)} | " + (ci(paired(d, c)) if len(seeds) >= 3 else f"{(d - c).mean():+.0f}") + " |")
write("table_factorial_weight.md", md)
