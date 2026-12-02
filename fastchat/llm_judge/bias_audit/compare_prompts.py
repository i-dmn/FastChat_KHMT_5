"""E3-style comparison: Luna pairwise with the paper's prompt vs with the team's ANTI-VERBOSITY prompt.

Same judge, same API settings, same answers; only the pairwise system prompt differs.
  gpt-6-luna                 -> data/judge_prompts.jsonl lines 1-4 (paper text), re-run 2026-12-02
  gpt-6-luna-antiverbosity   -> lines 9-12 (team's edit, commit 4439e13), run 2026-11-10
GPT-4 (paper prompt, 2023) is listed for reference.

Usage (from fastchat/llm_judge):  python -m bias_audit.compare_prompts
Output: bias_audit/results/prompt_comparison.json
"""
import json
import os
import re

import numpy as np

from bias_audit.common_data import (BASELINE, MODELS, bootstrap_by_question,
                                    load_answers, load_pair)

JUDGES = ["gpt-4", "gpt-6-luna-antiverbosity", "gpt-6-luna"]
ans = load_answers(MODELS + [BASELINE])


def words(t):
    return len(re.findall(r"\S+", t))


def add_lengths(d):
    d = d[d["final"] != "error"].copy()
    d["len1"] = [words(ans[(m, q, t)]) for m, q, t in zip(d.model_1, d.question_id, d.turn)]
    d["len2"] = [words(ans[(BASELINE, q, t)]) for q, t in zip(d.question_id, d.turn)]
    d["z"] = (d.len1 - d.len2) / (d.len1 + d.len2).clip(lower=1)
    return d


def fit_gamma(d):
    """Same model as analyze_existing.fit_gamma: logit P(model_1 wins) = beta_model + gamma * z."""
    Xm = np.column_stack([(d.model_1 == m).astype(float) for m in MODELS] + [d.z.values])
    y = d.s.values
    Xw, yw = np.vstack([Xm, Xm]), np.concatenate([np.ones(len(y)), np.zeros(len(y))])
    ww = np.concatenate([y, 1 - y])
    beta = np.zeros(Xw.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xw @ beta))
        g = Xw.T @ (ww * (yw - p)) - 1e-4 * beta
        H = -(Xw * (ww * p * (1 - p))[:, None]).T @ Xw - 1e-4 * np.eye(len(beta))
        step = np.linalg.solve(H, g)
        beta -= step
        if np.abs(step).max() < 1e-8:
            break
    return beta[-1]


out = {}
data = {j: load_pair(j) for j in JUDGES}
data = {j: d[d.model_1.isin(MODELS)] for j, d in data.items()}
for j, d in data.items():
    v = d[d.cons != "error"]
    r = {"n_rows": int(len(d)), "error_rows": int((d.cons == "error").sum()),
         "consistency_pct": round(100 * (v.cons == "consistent").mean(), 1),
         "cons_breakdown_pct": {k: round(100 * x, 1) for k, x in v.cons.value_counts(normalize=True).items()}}
    vv = d[d.final != "error"]
    r["winrate_adjusted"] = {m: round(float(vv[vv.model_1 == m].s.mean()), 3) for m in MODELS}
    r["win_tie_loss"] = {m: vv[vv.model_1 == m].final.value_counts().reindex(["win", "tie", "loss"]).fillna(0).astype(int).tolist()
                         for m in MODELS}
    dl = add_lengths(d)
    m_, lo, hi = bootstrap_by_question(dl, fit_gamma, n=1000, seed=3)
    r["gamma"] = [round(float(m_), 3), round(float(lo), 3), round(float(hi), 3)]
    out[j] = r

# agreement of each Luna run with GPT-4 (same keys), S1 = all final verdicts, S2 = both pick a winner
g = data["gpt-4"].set_index(["question_id", "model_1", "turn"]).final
for j in JUDGES[1:]:
    l = data[j].set_index(["question_id", "model_1", "turn"]).final
    k = g.index.intersection(l.index)
    a, b = g[k], l[k]
    ok = (a != "error") & (b != "error")
    a, b = a[ok], b[ok]
    s2 = (a != "tie") & (b != "tie")
    out[j]["agree_with_gpt4"] = {"S1": round(100 * (a == b).mean(), 1), "n_S1": int(len(a)),
                                 "S2": round(100 * (a[s2] == b[s2]).mean(), 1), "n_S2": int(s2.sum())}

# how often the two Luna runs reach the same final verdict
a = data["gpt-6-luna-antiverbosity"].set_index(["question_id", "model_1", "turn"]).final
b = data["gpt-6-luna"].set_index(["question_id", "model_1", "turn"]).final
k = a.index.intersection(b.index)
ok = (a[k] != "error") & (b[k] != "error")
out["luna_runs_same_final_pct"] = round(100 * (a[k][ok] == b[k][ok]).mean(), 1)

os.makedirs("bias_audit/results", exist_ok=True)
with open("bias_audit/results/prompt_comparison.json", "w") as fo:
    json.dump(out, fo, indent=2, ensure_ascii=False)
print(json.dumps(out, indent=1, ensure_ascii=False))
