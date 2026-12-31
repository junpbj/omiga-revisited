"""Shared pieces of the table scripts: dataset names, record loading and the two interval estimates of Appendix G."""
import collections, json, os
import numpy as np
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = [("Hopper", "Hopper-v2-3x1"), ("HalfCheetah", "HalfCheetah-v2-6x1"), ("Ant", "Ant-v2-2x4")]
QUALS = [("expert", "E"), ("medium-expert", "M-E"), ("medium", "M"), ("medium-replay", "M-R")]
CELLS = [(task, short, f"{prefix}-{q}") for task, prefix in TASKS for q, short in QUALS]     # (task, dataset, cell)
ETAS = [0.0, 2.5, 5.0, 10.0, 40.0]
SEEDS = [0, 1, 2, 3, 4]


def records(name):
    return [json.loads(line) for line in open(os.path.join(ROOT, "results", name))]


def by_seed(name, key=lambda r: r["cell"], field="ret_mean"):
    """results file -> {key: {seed: value}}"""
    out = collections.defaultdict(dict)
    for r in records(name):
        out[key(r)][r["seed"]] = r["fixed"][field]
    return out


def five(d):
    assert sorted(d) == SEEDS, sorted(d)
    return np.array([d[s] for s in SEEDS])


def ms(v):
    return f"{np.mean(v):.0f} ({np.std(v, ddof=1):.0f})"


def welch(a, mean2, sd2, n2=5):
    """a - (mean2, sd2, n2): difference and 95% Welch interval. Used against published results, for which only the
    mean, the standard deviation and the number of seeds are available."""
    a = np.asarray(a); v1, v2 = a.var(ddof=1) / len(a), sd2 ** 2 / n2
    df = (v1 + v2) ** 2 / (v1 ** 2 / (len(a) - 1) + v2 ** 2 / (n2 - 1))
    h = stats.t.ppf(0.975, df) * np.sqrt(v1 + v2); d = a.mean() - mean2
    return d, d - h, d + h


def paired(a, b):
    """a - b over matched seeds: difference and 95% t interval."""
    d = np.asarray(a) - np.asarray(b)
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return d.mean(), d.mean() - h, d.mean() + h


def excludes_zero(t):
    return t[1] > 0 or t[2] < 0


def ci(t):
    return f"{t[0]:+.0f} [{t[1]:+.0f}, {t[2]:+.0f}]" + ("*" if excludes_zero(t) else "")


def write(name, lines):
    path = os.path.join(ROOT, "paper/tables", name)
    open(path, "w").write("\n".join(lines) + "\n"); print("\n".join(lines)); print()
