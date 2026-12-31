"""Table 2 and Table 10 of the paper: behavior cloning against the results reported for OMIGA.

BC: results/bc_eval_mj200.jsonl (10^5 steps, seeds 0-4, MuJoCo 2.0, 100 episodes, initial-state seeds 50000-50099).
OMIGA: OMIGA paper, Table 1 (mean and standard deviation over five seeds). Data mean: results/dataset_summary.json.
The difference BC - OMIGA uses the 95% Welch interval, because the seeds of the original paper are not available
for pairing. Bold marks the higher mean only when the interval excludes zero.
Writes paper/tables/table_bc.md.   Run: python analysis/make_table_bc.py
"""
import json, os
import numpy as np
from common import ROOT, CELLS, by_seed, five, ms, welch, ci, excludes_zero, write
from make_table_compare import OMIGA

DATA = {(e, q): v["mean"] for e, d in json.load(open(os.path.join(ROOT, "results/dataset_summary.json"))).items() for q, v in d.items()}
QUAL = {"E": "expert", "M-E": "medium-expert", "M": "medium", "M-R": "medium-replay"}
ret = by_seed("bc_eval_mj200.jsonl"); surv = by_seed("bc_eval_mj200.jsonl", field="survival")

md = ["# Table 2: behavior cloning and the reported OMIGA results; Table 10: their difference", "",
      "BC: mean (standard deviation) over five seeds. Bold: the higher mean when the 95% Welch interval of the difference "
      "excludes zero (marked `*`).", "",
      "| Task | Dataset | Data mean | OMIGA (reported) | BC | Survival | BC - OMIGA |", "|---|---|---|---|---|---|---|"]
count = {"BC": 0, "OMIGA": 0, "none": 0}
for task, short, cell in CELLS:
    b = five(ret[cell]); om = OMIGA[(task, short)]; d = welch(b, *om)
    win = "none" if not excludes_zero(d) else "BC" if d[0] > 0 else "OMIGA"; count[win] += 1
    bold = lambda s, m: f"**{s}**" if win == m else s
    sv = "--" if task == "HalfCheetah" else f"{np.mean(five(surv[cell])):.2f}"
    md.append(f"| {task} | {QUAL[short]} | {DATA[(task, QUAL[short])]:.0f} | {bold(f'{om[0]:.0f} ({om[1]:.0f})', 'OMIGA')} | "
              f"{bold(ms(b), 'BC')} | {sv} | {ci(d)} |")
md += ["", f"BC significantly higher on {count['BC']} datasets, OMIGA on {count['OMIGA']}, no significant difference on {count['none']}."]
write("table_bc.md", md)
