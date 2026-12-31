"""Table 7 of the paper and the statistics of Appendix D: OMIGA+BC for each value of eta.

results/omiga_bc_eval_mj200.jsonl             selection episodes (initial-state seeds 50000-50099)
results/omiga_bc_eval_mj200_base60000.jsonl   independent evaluation episodes (seeds 60000-60099), the reported ones
Seeds 0-4; actor seed i is trained on the critic of OMIGA seed i; with eta = 0 the critic term vanishes.
The table reports the independent episodes; bold marks the eta selected on the selection episodes; the last row is the
average percentage of the best return reported by a later method (Table 4) for each fixed eta.
Below the table: the selected eta on the two episode sets, and the selected eta against eta = 0 (both paired over seeds).
Writes paper/tables/table_eta.md.   Run: python analysis/make_table_eta.py
"""
import numpy as np
from common import CELLS, ETAS, by_seed, five, ms, paired, ci, write
from make_table_compare import best_later, selected_eta

sel = by_seed("omiga_bc_eval_mj200.jsonl", key=lambda r: (r["cell"], r["eta"]))
rep = by_seed("omiga_bc_eval_mj200_base60000.jsonl", key=lambda r: (r["cell"], r["eta"]))

md = ["# Table 7: OMIGA+BC for each eta on the independent evaluation episodes", "",
      "| Task | Dataset | Best reported | " + " | ".join(f"eta = {e:g}" for e in ETAS) + " |", "|---|---|---|" + "---|" * len(ETAS)]
pct = {e: [] for e in ETAS}; extra = []
for task, short, cell in CELLS:
    best = best_later(task, short); eta = selected_eta(sel, cell); v = {e: five(rep[(cell, e)]) for e in ETAS}
    for e in ETAS:
        pct[e].append(100 * v[e].mean() / best)
    md.append(f"| {task} | {short} | {best:.0f} | " + " | ".join(f"**{ms(v[e])}**" if e == eta else ms(v[e]) for e in ETAS) + " |")
    s = five(sel[(cell, eta)])
    extra.append(f"| {task} | {short} | {eta:g} | {ms(s)} | {ms(v[eta])} | {100 * (v[eta].mean() / s.mean() - 1):+.1f}% | {ci(paired(v[eta], s))} | "
                 f"{max(ETAS, key=lambda e: v[e].mean()):g} | " + ("--" if eta == 0 else ci(paired(v[eta], v[0.0]))) + " |")
md.append("| Average percentage of the best return | | | " + " | ".join(f"{np.mean(pct[e]):.1f}%" for e in ETAS) + " |")
md += ["", "# Appendix D: the selected eta on the two episode sets, and against eta = 0", "",
       "Paired 95% t intervals over the five seeds; `*` marks an interval that excludes zero.", "",
       "| Task | Dataset | Selected eta | Selection episodes | Independent episodes | Change | Independent - selection | "
       "Best eta on the independent episodes | Selected eta - (eta = 0), independent episodes |", "|---|---|---|---|---|---|---|---|---|"] + extra
write("table_eta.md", md)
