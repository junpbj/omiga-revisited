"""Table 4 of the paper: OMIGA, BC and OMIGA+BC against the results reported by later methods on the 12 datasets.

Ours (MuJoCo 2.0, seeds 0-4, final iterate, 100 independent evaluation episodes, initial-state seeds 60000-60099):
  OMIGA     its own policy, 10^6 steps, alpha = 10          results/omiga_eval_mj200_base60000.jsonl
  BC        trained on its own for 3 x 10^5 steps           results/bc3e5_eval_mj200_base60000.jsonl
  OMIGA+BC  3 x 10^5 steps on the frozen critic             results/omiga_bc_eval_mj200_base60000.jsonl
            eta of each dataset = highest mean on the selection episodes (seeds 50000-50099, results/omiga_bc_eval_mj200.jsonl)
Published values as printed in each paper:
  OMIGA     Wang et al., NeurIPS 2023, Table 1 (used by Tables 2, 9 and 10, not by this table).
  ComaDICE  Bui et al., ICLR 2025, as reproduced in Oryx (Table 13).
  Oryx      Formanek et al., NeurIPS 2025, Table 13.
  MAC-Flow  Lee et al., ICLR 2026, as reported in Pang et al. (arXiv 2604.08174), Table 2.
  B3C       Kim & Sycara, AAMAS 2026, Table 2 (FACMAC+B3C).
  OMSD      Qiao et al., ICML 2026, Table 3 (Hopper medium-replay not reported).
Bold: highest mean among the later methods in the row. Brackets: OMIGA, BC and OMIGA+BC as a percentage of the bold
value; last row: mean of these percentages over the datasets a method reports (OMSD: 11).
Writes paper/tables/table_compare.md.   Run: python analysis/make_table_compare.py
"""
import collections
import numpy as np
from common import CELLS, TASKS, QUALS, ETAS, by_seed, five, ms, write


PUB = {
    "ComaDICE": {("Hopper", "E"): (2827.70, 62.90), ("Hopper", "M"): (822.60, 66.20), ("Hopper", "M-R"): (906.30, 242.10),
                 ("Hopper", "M-E"): (1362.40, 522.90), ("Ant", "E"): (2056.90, 5.90), ("Ant", "M"): (1425.00, 2.90),
                 ("Ant", "M-R"): (1122.90, 61.00), ("Ant", "M-E"): (1813.90, 68.40), ("HalfCheetah", "E"): (4082.90, 45.70),
                 ("HalfCheetah", "M"): (2664.70, 54.20), ("HalfCheetah", "M-R"): (2855.00, 242.20),
                 ("HalfCheetah", "M-E"): (3889.70, 81.60)},
    "Oryx": {("Hopper", "E"): (1811.70, 1269.70), ("Hopper", "M"): (2050.50, 927.10), ("Hopper", "M-R"): (1222.80, 544.60),
             ("Hopper", "M-E"): (1970.30, 1480.00), ("Ant", "E"): (2060.60, 8.90), ("Ant", "M"): (1426.50, 7.00),
             ("Ant", "M-R"): (1213.00, 113.20), ("Ant", "M-E"): (1863.10, 118.90), ("HalfCheetah", "E"): (4784.20, 161.60),
             ("HalfCheetah", "M"): (3753.40, 203.40), ("HalfCheetah", "M-R"): (3521.10, 223.60),
             ("HalfCheetah", "M-E"): (4182.70, 172.60)},
    "MAC-Flow": {("HalfCheetah", "E"): (4650.0, 271.6), ("HalfCheetah", "M"): (4358.5, 369.2),
                 ("HalfCheetah", "M-R"): (3030.2, 436.8), ("HalfCheetah", "M-E"): (5139.9, 84.1),
                 ("Hopper", "E"): (3592.1, 8.9), ("Hopper", "M"): (1023.5, 253.0), ("Hopper", "M-R"): (1166.3, 451.9),
                 ("Hopper", "M-E"): (2988.3, 480.2), ("Ant", "E"): (2060.2, 20.0), ("Ant", "M"): (1432.4, 17.8),
                 ("Ant", "M-R"): (1498.4, 20.3), ("Ant", "M-E"): (2053.3, 20.4)},
    "B3C": {("Hopper", "E"): (3619.7, 1.6), ("Hopper", "M"): (3242.7, 129.1), ("Hopper", "M-R"): (736.8, 469.4),
            ("Hopper", "M-E"): (3328.0, 369.8), ("Ant", "E"): (2162.8, 46.0), ("Ant", "M"): (1516.5, 14.8),
            ("Ant", "M-R"): (1259.8, 302.4), ("Ant", "M-E"): (2077.6, 194.2), ("HalfCheetah", "E"): (5403.5, 169.7),
            ("HalfCheetah", "M"): (4756.6, 56.3), ("HalfCheetah", "M-R"): (4602.6, 150.2), ("HalfCheetah", "M-E"): (5413.7, 99.4)},
    "OMSD": {("HalfCheetah", "E"): (5545, 156), ("HalfCheetah", "M-E"): (5237, 46), ("HalfCheetah", "M-R"): (4582, 52),
             ("HalfCheetah", "M"): (4695, 62), ("Hopper", "E"): (3595, 66), ("Hopper", "M-E"): (3568, 45),
             ("Hopper", "M"): (3360, 276), ("Ant", "E"): (2191, 46), ("Ant", "M-E"): (2002, 124),
             ("Ant", "M-R"): (1009, 43), ("Ant", "M"): (1619, 77)},
}
OMIGA = {("HalfCheetah", "E"): (3383.61, 552.67), ("HalfCheetah", "M-E"): (2948.46, 518.89),
         ("HalfCheetah", "M"): (3608.13, 237.37), ("HalfCheetah", "M-R"): (2504.70, 83.47),
         ("Hopper", "E"): (859.63, 709.47), ("Hopper", "M-E"): (709.00, 595.66),
         ("Hopper", "M"): (1189.26, 544.30), ("Hopper", "M-R"): (774.18, 494.27),
         ("Ant", "E"): (2055.46, 1.58), ("Ant", "M-E"): (1720.33, 110.63),
         ("Ant", "M"): (1418.44, 5.36), ("Ant", "M-R"): (1105.13, 88.87)}
LATER = ["ComaDICE", "Oryx", "MAC-Flow", "B3C", "OMSD"]
OURS = ["OMIGA", "BC", "OMIGA+BC"]


def best_later(task, short):
    return max(PUB[m][(task, short)][0] for m in LATER if PUB[m].get((task, short)))


def selected_eta(sel, cell):
    """eta with the highest mean return on the selection episodes"""
    return max(ETAS, key=lambda e: five(sel[(cell, e)]).mean())


def main():
    sel = by_seed("omiga_bc_eval_mj200.jsonl", key=lambda r: (r["cell"], r["eta"]))
    ob = by_seed("omiga_bc_eval_mj200_base60000.jsonl", key=lambda r: (r["cell"], r["eta"]))
    om = by_seed("omiga_eval_mj200_base60000.jsonl"); bc = by_seed("bc3e5_eval_mj200_base60000.jsonl")
    fmt = lambda v: "--" if v is None else f"{v[0]:.0f} ({v[1]:.0f})"
    md = ["# Table 4: comparison with later methods (independent evaluation episodes)", "",
          "| Task | Dataset | " + " | ".join(LATER + OURS) + " | eta |", "|---|---|" + "---|" * (len(LATER + OURS) + 1)]
    pct = collections.defaultdict(list)
    for task, short, cell in CELLS:
        best = best_later(task, short); eta = selected_eta(sel, cell)
        ours = {"OMIGA": five(om[cell]), "BC": five(bc[cell]), "OMIGA+BC": five(ob[(cell, eta)])}
        cells = []
        for m in LATER:
            v = PUB[m].get((task, short))
            if v is not None:
                pct[m].append(100 * v[0] / best)
            cells.append(f"**{fmt(v)}**" if v is not None and v[0] == best else fmt(v))
        for m in OURS:
            p = 100 * ours[m].mean() / best; pct[m].append(p); cells.append(f"{ms(ours[m])} [{p:.0f}%]")
        md.append(f"| {task} | {short} | " + " | ".join(cells) + f" | {eta:g} |")
    md += ["", "Average percentage of the bold return: " + ", ".join(f"{m} {np.mean(pct[m]):.1f}%" for m in LATER + OURS)]
    write("table_compare.md", md)


if __name__ == "__main__":
    main()
