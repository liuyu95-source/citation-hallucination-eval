"""补充统计：供论文第 5 章引用的、analyze_batch 未直接给出的数字 → 实验数据/batch/分析/paper_vals.json"""
import json, pickle, sys
import numpy as np, pandas as pd
sys.path.insert(0, ".")
import analyze_batch as AB

D = pickle.load(open(AB.OUTD / "data.pkl", "rb"))
I = D["I"]
out = {}
N = len(I)
out["N"] = N
out["und_share"] = float(I.und.mean())
out["und_in_pass3"] = int(((I.pass3) & (I.und)).sum())
out["strict_valid"] = int(((I.pass3) & (~I.und)).sum())
out["strict_valid_share"] = out["strict_valid"] / N
det = I[~I.und]
out["CHR_determinable"] = float(det.hall.mean()); out["N_determinable"] = int(len(det))
# 各模型 无法判定占比 / 严格有效引文
per = {}
for m, g in I.groupby("model"):
    per[m] = {"und": float(g.und.mean()), "strict_valid_per_answer": float(((g.pass3) & (~g.und)).sum() / g.qid.nunique()),
              "CHR_det": float(g[~g.und].hall.mean()), "n_ans": int(g.qid.nunique())}
out["per_model"] = per
# 有摘要子集上各模型 L3、全局 L3 条件
ab = I[I.has_abs]
out["abs_n"] = int(len(ab)); out["abs_L3"] = float(ab.L3.mean())
out["abs_L3_by_model"] = {m: float(g.L3.mean()) for m, g in ab.groupby("model")}
out["abs_CHR_by_model"] = {m: float(g.hall.mean()) for m, g in ab.groupby("model")}
# L3 内“证据缺失”占比
l3 = I[I.L3]
out["L3_n"] = int(len(l3))
for t in ("证据缺失", "主题偏离", "语义冲突"):
    out["L3_share_" + t] = float(l3.labels.map(lambda x, t=t: t in x).mean())
# 文献虚构 / 元数据错配 占 L2
l2 = I[I.L2]
out["L2_n"] = int(len(l2))
out["L2_fab_share"] = float(l2.stage3.map(lambda x: x == "文献虚构").mean())
# 多层并发：同时 ≥2 层
out["multi_layer_share"] = float(((I.L1.astype(int) + I.L2.astype(int) + I.L3.astype(int)) >= 2).sum() / max(1, I.hall.sum()))
# 各语种 有摘要比例；中英书目 文献虚构率
out["fab_by_lang"] = {l: float((g.stage3 == "文献虚构").mean()) for l, g in I.groupby("lang")}
out["meta_by_lang"] = {l: float(g.stage3.astype(str).str.startswith("元数据错配").mean()) for l, g in I.groupby("lang")}
# 题均 CHR 的分布
q = I.groupby(["model", "qid"]).hall.mean()
out["per_answer_chr"] = {"min": float(q.min()), "median": float(q.median()), "max": float(q.max()), "share_all_hall": float((q == 1).mean()), "share_zero": float((q == 0).mean())}
json.dump(out, open(AB.OUTD / "paper_vals.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False)[:2500])
