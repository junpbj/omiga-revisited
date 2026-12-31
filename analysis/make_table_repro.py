"""Table 9 of the paper (Appendix F): reproduced against reported returns of OMIGA, B3C and OMSD.

All reproductions: MuJoCo 2.0, five seeds, final iterate, deterministic actions, 100 independent evaluation episodes
(initial-state seeds 60000-60099).
  OMIGA  results/omiga_eval_mj200_base60000.jsonl (alpha = 10); HalfCheetah medium from
         results/alpha1_eval_mj200_base60000.jsonl (alpha = 1, the value of the OMIGA paper for this dataset)
  B3C    results/repro/b3c_eval_mj200_base60000.jsonl    OMSD   results/repro/omsd_eval_mj200_base60000.jsonl
Each reproduced return is compared with the reported one by the 95% Welch interval (reported mean and standard deviation,
five seeds assumed); `*` marks an interval that excludes zero. Brackets: reproduced as a percentage of reported.
Below the table: HalfCheetah medium with alpha = 1 (selection episodes), OMIGA's own policy against OMIGA+BC on the
same critics.
Writes paper/tables/table_repro.md.   Run: python analysis/make_table_repro.py
"""
import numpy as np
from common import CELLS, by_seed, five, ms, welch, paired, ci, excludes_zero, write
from make_table_compare import PUB, OMIGA

HCM = "HalfCheetah-v2-6x1-medium"
om = by_seed("omiga_eval_mj200_base60000.jsonl"); om10_hcm = five(om[HCM])
om[HCM] = by_seed("alpha1_eval_mj200_base60000.jsonl")[HCM]
b3c = by_seed("repro/b3c_eval_mj200_base60000.jsonl"); omsd = by_seed("repro/omsd_eval_mj200_base60000.jsonl")
METHODS = [("OMIGA", om, OMIGA), ("B3C", b3c, PUB["B3C"]), ("OMSD", omsd, PUB["OMSD"])]

md = ["# Table 9: reported and reproduced returns", "",
      "| Task | Dataset | " + " | ".join(f"{m} reported | {m} reproduced | {m} difference" for m, _, _ in METHODS) + " |",
      "|---|---|" + "---|" * (3 * len(METHODS))]
pct = {m: [] for m, _, _ in METHODS}
for task, short, cell in CELLS:
    row = []
    for m, rec, pub in METHODS:
        v = np.array(list(rec[cell].values())); assert len(v) == 5, (m, cell); p = pub.get((task, short))
        if p is None:
            row += ["--", ms(v), "--"]; continue
        d = welch(v, *p); pct[m].append(100 * v.mean() / p[0])
        row += [f"{p[0]:.0f} ({p[1]:.0f})", ms(v) + ("*" if excludes_zero(d) else "") + f" [{100 * v.mean() / p[0]:.0f}%]", ci(d)]
    md.append(f"| {task} | {short} | " + " | ".join(row) + " |")
md += ["", "Average percentage of the reported return: " + ", ".join(f"{m} {np.mean(v):.1f}% ({len(v)} datasets)" for m, v in pct.items())]

a1 = by_seed("alpha1_eval_mj200.jsonl", key=lambda r: r.get("eta", "OMIGA"))
nat, e10 = five(a1["OMIGA"]), five(a1[10.0]); ok = [1, 3, 4]                # the critics of seeds 0 and 2 diverged
md += ["", "# HalfCheetah medium, alpha = 1", "",
       f"- OMIGA with alpha = 10 on the independent episodes: {ms(om10_hcm)}, difference from the reported value {ci(welch(om10_hcm, *OMIGA[('HalfCheetah', 'M')]))}.",
       "- Selection episodes (seeds 50000-50099), per seed 0-4:",
       f"  - OMIGA: {ms(nat)}; " + ", ".join(f"{x:.0f}" for x in nat)] + [
       f"  - OMIGA+BC, eta = {e:g}: {ms(five(a1[e]))}; " + ", ".join(f"{x:.0f}" for x in five(a1[e])) for e in (0.0, 2.5, 5.0, 10.0, 40.0)] + [
       f"- OMIGA+BC (eta = 10) - OMIGA, five critics: {ci(paired(e10, nat))}.",
       f"- The three converged critics (seeds 1, 3, 4): OMIGA+BC {e10[ok].mean():.0f}, OMIGA {nat[ok].mean():.0f}, difference {ci(paired(e10[ok], nat[ok]))}."]
write("table_repro.md", md)
