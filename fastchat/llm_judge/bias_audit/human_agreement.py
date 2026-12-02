"""Paper Table 5 for Luna: agreement between each LLM judge and the MT-Bench expert votes.

Data: lmsys/mt_bench_human_judgments (HuggingFace), saved as
      data/mt_bench/human_judgments/{human,gpt4_pair}.parquet
The answers the experts saw are byte-identical to data/mt_bench/model_answer/*.jsonl
(checked: 5,604 answer lists, 0 mismatches).

Counting rule = compute_agreement.py (paper code), reused as-is:
  get_mt_bench_votes_data  -> one record per (question, sorted model pair, turn)
  convertvote / equalvote  -> every kind of tie counts as "tie"
  S1 = all votes, S2 = drop any comparison where either side voted tie
  judge vs human: the judge's single vote is compared with EACH expert vote on that item.

Luna only judged pairs against gpt-3.5-turbo, so the like-for-like comparison is the subset
gpt-3.5-turbo vs {gpt-4, claude-v1, alpaca-13b, llama-13b} (vicuna in the human data is v1.2,
a different set of answers, so it is left out). GPT-4 is scored on the same subset.

Usage (from fastchat/llm_judge):  python -m bias_audit.human_agreement
Output: bias_audit/results/human_agreement.json
"""
import json
import os

import numpy as np
import pandas as pd

import compute_agreement as CA
from bias_audit.common_data import read_jsonl

HJ = "data/mt_bench/human_judgments"
SUB_MODELS = {"gpt-4", "claude-v1", "alpaca-13b", "llama-13b"}
BASE = "gpt-3.5-turbo"


def parquet_votes(name, judge_label):
    d = pd.read_parquet(os.path.join(HJ, f"{name}.parquet"))
    out = []
    for r in d.itertuples():
        lab = judge_label(r.judge)
        if lab:
            out.append({"question_id": int(r.question_id), "model_a": r.model_a, "model_b": r.model_b,
                        "winner": r.winner, "judge": lab, "turn": int(r.turn)})
    return out


def luna_votes(path, label):
    out = []
    for r in read_jsonl(path):
        a, b = r["g1_winner"], r["g2_winner"]
        if "error" in (a, b):
            continue
        final = a if a == b else "tie"        # paper's conservative rule (show_result.py:64)
        win = {"model_1": "model_a", "model_2": "model_b", "tie": "tie"}[final]
        out.append({"question_id": r["question_id"], "model_a": r["model_1"], "model_b": r["model_2"],
                    "winner": win, "judge": label, "turn": r["turn"]})
    return out


# compute_agreement keys votes by get_judge_name(vote["judge"]); our labels are already names
CA.get_judge_name = lambda j: j


def agreement(votes, j1, j2, subset=None, ban=()):
    data = CA.get_mt_bench_votes_data([votes])
    tot = agr = 0
    per_q = {}
    for t in (0, 1):
        for key, v in data[t].items():
            if subset and not ({key[1], key[2]} & {BASE} and ({key[1], key[2]} - {BASE}) <= subset):
                continue
            if j1 not in v or j2 not in v:
                continue
            if j1 == j2:   # human vs human: all pairs of distinct experts
                hv = v[j1]
                pairs = [(hv[i], hv[k]) for i in range(len(hv)) for k in range(i + 1, len(hv))]
            else:
                pairs = [(v[j1][0], h) for h in v[j2]]
            for x, y in pairs:
                if CA.convertvote(x) in ban or CA.convertvote(y) in ban:
                    continue
                e = int(CA.equalvote(x, y))
                tot += 1
                agr += e
                q = per_q.setdefault(key[0], [0, 0])
                q[0] += e
                q[1] += 1
    return agr, tot, per_q


def ci(per_q, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    qs = list(per_q)
    a = np.array([per_q[q][0] for q in qs]); t = np.array([per_q[q][1] for q in qs])
    b = []
    for _ in range(n):
        s = rng.integers(0, len(qs), len(qs))
        b.append(a[s].sum() / t[s].sum())
    return [round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]


human = parquet_votes("human", lambda j: "human" if j.startswith("expert") else None)
gpt4 = parquet_votes("gpt4_pair", lambda j: "gpt4")
luna = luna_votes("data/mt_bench/model_judgment/gpt-6-luna_pair.jsonl", "luna")
luna_av = luna_votes("data/mt_bench/model_judgment/gpt-6-luna-antiverbosity_pair.jsonl", "luna_av")
allv = human + gpt4 + luna + luna_av

res = {"note": "S1 = with ties, S2 = ties dropped. 'full' = paper's full set (sanity check vs Table 5: "
               "G4-Pair 66%/85%, human-human 63%/81%). 'subset' = gpt-3.5-turbo vs gpt-4/claude-v1/alpaca-13b/llama-13b, "
               "the pairs Luna judged."}
for scope, sub in (("full", None), ("subset", SUB_MODELS)):
    res[scope] = {}
    for j1, j2 in (("gpt4", "human"), ("luna", "human"), ("luna_av", "human"), ("human", "human")):
        if scope == "full" and j1.startswith("luna"):
            continue
        row = {}
        for s, ban in (("S1", ()), ("S2", ("tie",))):
            a, t, pq = agreement(allv, j1, j2, sub, ban)
            if t:
                row[s] = {"pct": round(100 * a / t, 1), "n": t, "ci95": ci(pq)}
        res[scope][f"{j1}_vs_{j2}"] = row

os.makedirs("bias_audit/results", exist_ok=True)
with open("bias_audit/results/human_agreement.json", "w") as fo:
    json.dump(res, fo, indent=2)
print(json.dumps(res, indent=1))
