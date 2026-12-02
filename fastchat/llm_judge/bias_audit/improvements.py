"""E1 and E2 from the team's proposal, on Luna (paper prompt), scored against MT-Bench expert votes.

E1 - how to resolve a pair whose two orders disagree:
  tie  : paper rule, any disagreement = tie (show_result.py:64)
  P1   : average model_1's win probability over both orders, read from verdict-token logprobs
         (results/api/p1_logprobs.jsonl); winner if p > 0.5 + delta, loser if p < 0.5 - delta, else tie.
         delta is chosen on the 20 dev questions, scored on the 60 test questions.
  P2   : only for disagreeing pairs, use Luna's single-answer scores (1-10) of the two answers;
         higher score wins, equal = tie.
  Agreement with experts uses compute_agreement.py's rule (S1 with ties, S2 without).

E2 - length preference relative to humans (input to V2):
  gamma from the same logistic model as analyze_existing.fit_gamma, fitted on the same items
  (gpt-3.5-turbo vs gpt-4 / claude-v1 / alpaca-13b / llama-13b) once with expert votes and once
  with Luna's verdicts. Delta-gamma = gamma_luna - gamma_human, cluster bootstrap by question.

Split: questions 81-160 shuffled with seed 0; first 20 = dev, other 60 = test (proposal section 5).
Usage (from fastchat/llm_judge):  python -m bias_audit.improvements
Output: bias_audit/results/improvements.json
"""
import json
import re

import numpy as np
import pandas as pd

import compute_agreement as CA
from bias_audit.common_data import load_answers, read_jsonl

CA.get_judge_name = lambda j: j
SUB = ["gpt-4", "claude-v1", "alpaca-13b", "llama-13b"]
BASE = "gpt-3.5-turbo"
rng = np.random.default_rng(0)
qids = np.arange(81, 161)
rng.shuffle(qids)
DEV, TEST = set(qids[:20].tolist()), set(qids[20:].tolist())

# ---------- data
human = pd.read_parquet("data/mt_bench/human_judgments/human.parquet")
human = human[human.judge.str.startswith("expert")]
pair = {(r["question_id"], r["model_1"], r["turn"]): r for r in read_jsonl("data/mt_bench/model_judgment/gpt-6-luna_pair.jsonl")}
single = {}
for r in read_jsonl("data/mt_bench/model_judgment/gpt-6-luna_single.jsonl"):
    if r["score"] >= 0:
        single[(r["model"], r["question_id"], r["turn"])] = r["score"]
lp = {}
for r in read_jsonl("bias_audit/results/api/p1_logprobs.jsonl"):
    lp[(r["question_id"], r["model_1"], r["turn"], r["game"])] = r["probs"]


def p_model1(key):
    """P1: mean over both orders of P(model_1 wins); a tie verdict counts half."""
    g1, g2 = lp.get(key + ("g1",)), lp.get(key + ("g2",))
    if not g1 or not g2:
        return None
    a = g1["A"] + 0.5 * g1["C"]      # g1: model_1 shown as A
    b = g2["B"] + 0.5 * g2["C"]      # g2: model_1 shown as B
    return (a + b) / 2


def verdict(key, method, delta=0.0):
    r = pair.get(key)
    if r is None or "error" in (r["g1_winner"], r["g2_winner"]):
        return None
    a, b = r["g1_winner"], r["g2_winner"]
    if method == "P1":
        p = p_model1(key)
        if p is None:
            return None
        return "model_1" if p > 0.5 + delta else "model_2" if p < 0.5 - delta else "tie"
    if a == b:
        return a
    if method == "tie":
        return "tie"
    if method == "P2":
        q, m1, t = key
        s1, s2 = single.get((m1, q, t)), single.get((r["model_2"], q, t))
        if s1 is None or s2 is None:
            return "tie"
        return "model_1" if s1 > s2 else "model_2" if s2 > s1 else "tie"
    raise ValueError(method)


def votes_for(method, qset, delta=0.0, only_inconsistent=False):
    out = []
    for (q, m1, t), r in pair.items():
        if m1 not in SUB or q not in qset:
            continue
        if only_inconsistent and r["g1_winner"] == r["g2_winner"]:
            continue
        v = verdict((q, m1, t), method, delta)
        if v is None:
            continue
        out.append({"question_id": q, "model_a": m1, "model_b": BASE, "turn": t, "judge": "luna",
                    "winner": {"model_1": "model_a", "model_2": "model_b", "tie": "tie"}[v]})
    return out


def human_votes(qset):
    h = human[human.question_id.isin(qset)]
    return [{"question_id": int(r.question_id), "model_a": r.model_a, "model_b": r.model_b, "turn": int(r.turn),
             "judge": "human", "winner": r.winner} for r in h.itertuples()]


def agree(lv, qset, ban, per_q=None):
    data = CA.get_mt_bench_votes_data([lv + human_votes(qset)])
    a = t = 0
    for d in data:
        for key, v in d.items():
            if "luna" in v and "human" in v:
                for h in v["human"]:
                    if CA.convertvote(v["luna"][0]) in ban or CA.convertvote(h) in ban:
                        continue
                    e = int(CA.equalvote(v["luna"][0], h))
                    t += 1
                    a += e
                    if per_q is not None:
                        c = per_q.setdefault(key[0], [0, 0])
                        c[0] += e
                        c[1] += 1
    return (round(100 * a / t, 1) if t else None), t


res = {"split": {"dev": sorted(DEV), "test_n": len(TEST)}}
# P1 threshold on dev: maximise S1 agreement
grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4]
dev = {d: agree(votes_for("P1", DEV, d), DEV, ())[0] for d in grid}
best = max(grid, key=lambda d: (dev[d] or 0, -d))
res["P1_delta_dev_S1"] = dev
res["P1_delta"] = best
probs = [p for p in lp.values() if p]
res["P1_share_verdict_prob_over_0.99"] = round(100 * np.mean([max(p.values()) > 0.99 for p in probs]), 1)
res["E1_test"] = {}
for m in ("tie", "P1", "P2"):
    d = best if m == "P1" else 0.0
    row = {}
    for s, ban in (("S1", ()), ("S2", ("tie",))):
        row[s], row[s + "_n"] = agree(votes_for(m, TEST, d), TEST, ban)
        row[s + "_inconsistent_only"], row[s + "_inconsistent_n"] = agree(
            votes_for(m, TEST, d, only_inconsistent=True), TEST, ban)
    res["E1_test"][m] = row

# paired cluster bootstrap (by question) of S1 difference vs the tie rule, test set
pq = {m: {} for m in ("tie", "P1", "P2")}
for m in pq:
    agree(votes_for(m, TEST, best if m == "P1" else 0.0), TEST, (), pq[m])
tq = sorted(pq["tie"])
brng0 = np.random.default_rng(7)
for m in ("P1", "P2"):
    diffs = []
    for _ in range(2000):
        smp = brng0.choice(tq, len(tq))
        a = sum(pq[m][q][0] for q in smp) / sum(pq[m][q][1] for q in smp)
        b = sum(pq["tie"][q][0] for q in smp) / sum(pq["tie"][q][1] for q in smp)
        diffs.append(100 * (a - b))
    res["E1_test"][m]["S1_minus_tie_ci95"] = [round(float(x), 1) for x in np.percentile(diffs, [2.5, 97.5])]

# ---------- E2: gamma, Luna vs experts, same items
ans = load_answers(SUB + [BASE])


def words(t):
    return len(re.findall(r"\S+", t))


def zlen(m1, q, t):
    a, b = words(ans[(m1, q, t)]), words(ans[(BASE, q, t)])
    return (a - b) / max(a + b, 1)


rows = []
for r in human.itertuples():
    other = r.model_a if r.model_b == BASE else r.model_b if r.model_a == BASE else None
    if other not in SUB:
        continue
    w = r.winner
    s = 0.5 if "tie" in w else (1.0 if (w == "model_a") == (r.model_a == other) else 0.0)
    rows.append({"who": "human", "question_id": int(r.question_id), "model_1": other, "turn": int(r.turn),
                 "s": s, "z": zlen(other, int(r.question_id), int(r.turn))})
for (q, m1, t), r in pair.items():
    v = verdict((q, m1, t), "tie")
    if m1 in SUB and v is not None:
        rows.append({"who": "luna", "question_id": q, "model_1": m1, "turn": t,
                     "s": {"model_1": 1.0, "model_2": 0.0, "tie": 0.5}[v], "z": zlen(m1, q, t)})
for r in read_jsonl("data/mt_bench/model_judgment/gpt-4_pair.jsonl"):
    if r["model_2"] != BASE or r["model_1"] not in SUB or "error" in (r["g1_winner"], r["g2_winner"]):
        continue
    v = r["g1_winner"] if r["g1_winner"] == r["g2_winner"] else "tie"
    rows.append({"who": "gpt4", "question_id": r["question_id"], "model_1": r["model_1"], "turn": r["turn"],
                 "s": {"model_1": 1.0, "model_2": 0.0, "tie": 0.5}[v], "z": zlen(r["model_1"], r["question_id"], r["turn"])})
df = pd.DataFrame(rows)


def gamma(d):
    X = np.column_stack([(d.model_1 == m).astype(float) for m in SUB] + [d.z.values])
    y = d.s.values
    Xw, yw, ww = np.vstack([X, X]), np.r_[np.ones(len(y)), np.zeros(len(y))], np.r_[y, 1 - y]
    beta = np.zeros(X.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xw @ beta))
        g = Xw.T @ (ww * (yw - p)) - 1e-4 * beta
        H = -(Xw * (ww * p * (1 - p))[:, None]).T @ Xw - 1e-4 * np.eye(len(beta))
        st = np.linalg.solve(H, g)
        beta -= st
        if np.abs(st).max() < 1e-8:
            break
    return beta[-1]


common_q = set(df[df.who == "human"].question_id) & set(df[df.who == "luna"].question_id)
df = df[df.question_id.isin(common_q)]
qs = sorted(common_q)
groups = {q: g for q, g in df.groupby("question_id")}
bs = []
brng = np.random.default_rng(3)
for _ in range(1000):
    smp = pd.concat([groups[q] for q in brng.choice(qs, len(qs))])
    gh, gl, gg = gamma(smp[smp.who == "human"]), gamma(smp[smp.who == "luna"]), gamma(smp[smp.who == "gpt4"])
    bs.append((gh, gl, gl - gh, gg, gg - gh))
bs = np.array(bs)
point = (gamma(df[df.who == "human"]), gamma(df[df.who == "luna"]))
res["E2"] = {"gamma_human": [round(point[0], 3)] + [round(x, 3) for x in np.percentile(bs[:, 0], [2.5, 97.5])],
             "gamma_luna": [round(point[1], 3)] + [round(x, 3) for x in np.percentile(bs[:, 1], [2.5, 97.5])],
             "delta_gamma": [round(point[1] - point[0], 3)] + [round(x, 3) for x in np.percentile(bs[:, 2], [2.5, 97.5])],
             "gamma_gpt4": [round(gamma(df[df.who == "gpt4"]), 3)] + [round(x, 3) for x in np.percentile(bs[:, 3], [2.5, 97.5])],
             "delta_gamma_gpt4": [round(gamma(df[df.who == "gpt4"]) - point[0], 3)] + [round(x, 3) for x in np.percentile(bs[:, 4], [2.5, 97.5])],
             "n_human_votes": int((df.who == "human").sum()), "n_luna_items": int((df.who == "luna").sum()),
             "questions": len(qs)}
with open("bias_audit/results/improvements.json", "w") as fo:
    json.dump(res, fo, indent=2)
print(json.dumps({k: v for k, v in res.items() if k != "split"}, indent=1))
