"""Evaluate B3C (FACMAC+B3C) policies under the protocol of the paper: MuJoCo 2.0, deterministic actions, 100 episodes
of at most 1000 steps, initial states from the environment seeds B3C_BASE .. B3C_BASE + 99.

The policies are trained with the authors' code (https://github.com/wjkim1202/B3C_OfflineMARL, commit 481e913) after
applying b3c_save_checkpoint.patch, which saves policy_final.pt and run.json to the directory given by B3C_OUT.
The script rebuilds the Actor and the MujocoMulti environment of that repository.

  B3C_ROOT=<path to B3C_OfflineMARL> B3C_BASE=60000 B3C_OUT_JSONL=b3c_eval.jsonl python eval_b3c.py <run_dir> ...
"""
import json, os, sys
import numpy as np
import torch

ROOT = os.path.abspath(os.environ["B3C_ROOT"]); OUT = os.path.abspath(os.environ.get("B3C_OUT_JSONL", "b3c_eval.jsonl"))
EPISODES = int(os.environ.get("B3C_EPISODES", "100")); BASE = int(os.environ.get("B3C_BASE", "60000"))
RUNS = [os.path.abspath(p) for p in sys.argv[1:]]
sys.path.insert(0, ROOT); os.chdir(ROOT)
from envs.ma_mujoco.multiagent_mujoco.mujoco_multi import MujocoMulti
from networks.network import Actor

QUALITY = {0: "expert", 1: "medium-expert", 2: "medium", 3: "medium-replay"}
torch.set_num_threads(1)
for rd in RUNS:
    meta = json.load(open(os.path.join(rd, "run.json"))); c = meta["config"]; n = meta["n_agents"]
    env = MujocoMulti(env_args={"scenario": c["scenario"], "agent_conf": c["agent_conf"], "agent_obsk": c["agent_obsk"],
                                "full_observability": c["full_observability"], "episode_limit": 1000})
    net = Actor(meta["obs_dim"], meta["action_dim"], n, c["hidden_sizes"], "cpu")
    net.load_state_dict(torch.load(os.path.join(rd, "policy_final.pt"), map_location="cpu")); net.eval(); eye = torch.eye(n)
    rets, lens = [], []
    for i in range(EPISODES):
        env.timelimit_env.seed(BASE + i); obs, _, _ = env.reset(); R = 0.0; t = 0
        for _ in range(1000):
            with torch.no_grad():
                a = net.get_deterministic_action(torch.cat([torch.as_tensor(np.array(obs), dtype=torch.float32), eye], -1)).numpy()
            obs, _, r, d, _, _ = env.step(a); R += float(np.asarray(r).ravel()[0]); t += 1
            if np.asarray(d).ravel()[0]:
                break
        rets.append(R); lens.append(t)
    rec = dict(run=os.path.basename(rd), cell=f"{c['scenario']}-{c['agent_conf']}-{QUALITY[int(c['offline_ver'])]}", seed=c["seed"],
               algo="B3C", engine="mujoco200", base=BASE, coeff_rl=c["coeff_rl"], coeff_bc=c["coeff_bc"], clipq=c["clipq"],
               fixed=dict(ret_mean=float(np.mean(rets)), survival=float(np.mean(np.array(lens) >= 1000)), len_mean=float(np.mean(lens)),
                          ret=rets, len=lens))
    open(OUT, "a").write(json.dumps(rec) + "\n")
    print(f"{rec['run']}: return {rec['fixed']['ret_mean']:.0f}, survival {rec['fixed']['survival']:.2f}", flush=True)
