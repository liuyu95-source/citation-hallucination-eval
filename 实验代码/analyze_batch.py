"""实验数据分析：从批量实验的落盘结果计算论文第 5 章用到的全部统计量。
输出：实验数据/batch/分析/data.pkl（供绘图）、stats.json（供写作取数）、各类 CSV。
所有口径都定义在这里，图、表、正文统一从这里取数，避免前后不一致。
"""
import json, math, pathlib, pickle, re, sys, warnings
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_batch as R  # noqa: E402
import verify_citations as V  # noqa: E402

OUTD = R.B / "分析"
OUTD.mkdir(exist_ok=True)
MODELS = list(R.MAIN16)
VARIANTS = [k for k in R.MODELS if "@" in k]  # 5.4 思考强度对比（high、max 档）
DISP = {"gpt-6.2-astra": "GPT-6.2 Astra", "gpt-6.2-sol": "GPT-6.2 Sol", "gpt-6.3-astra": "GPT-6.3 Astra",
        "claude-opus-5.5": "Claude Opus 5.5", "claude-sonnet-5.5": "Claude Sonnet 5.5", "claude-haiku-5.5": "Claude Haiku 5.5",
        "gemini-4-carbon": "Gemini 4 Carbon", "gemini-4-neon": "Gemini 4 Neon",
        "deepseek-v4-pro": "DeepSeek-V4-Pro", "deepseek-flash": "DeepSeek-V4.1-Flash", "qwen4-max": "Qwen4-Max",
        "qwen3.8-flash": "Qwen3.8-Flash", "glm-5.4": "GLM-5.4", "glm-5.3-flash": "GLM-5.3-Flash",
        "kimi-k3.1-pro": "Kimi K3.1 Pro", "minimax-m4": "MiniMax-M4"}
for _v in VARIANTS:
    DISP[_v] = DISP[_v.split("@")[0]] + "（" + _v.split("@")[1].replace("cc-", "") + "）"
OVERSEAS = {m for m in MODELS if R.MODELS[m]["key"] == "bai"}
# 总参数量（十亿），海外未公开；用于 5.3 规模分析
PARAMS_B = {"deepseek-v4-pro": 1600, "deepseek-flash": 552, "qwen4-max": 2400, "qwen3.8-flash": 125,
            "glm-5.4": 750, "glm-5.3-flash": 320, "kimi-k3.1-pro": 2800, "minimax-m4": 2740}
# 同系列旗舰/轻量划分
TIER = {"gpt-6.2-astra": "旗舰", "gpt-6.2-sol": "轻量", "gpt-6.3-astra": "旗舰", "claude-opus-5.5": "旗舰",
        "claude-sonnet-5.5": "中档", "claude-haiku-5.5": "轻量", "gemini-4-carbon": "旗舰", "gemini-4-neon": "轻量",
        "deepseek-v4-pro": "旗舰", "deepseek-flash": "轻量", "qwen4-max": "旗舰", "qwen3.8-flash": "轻量",
        "glm-5.4": "旗舰", "glm-5.3-flash": "轻量", "kimi-k3.1-pro": "旗舰", "minimax-m4": "旗舰"}
L1T, L2T, L3T = {"悬空引用", "指向错位"}, {"文献虚构", "元数据错配"}, {"主题偏离", "证据缺失", "语义冲突"}
TYPES = ["悬空引用", "指向错位", "文献虚构", "元数据错配", "主题偏离", "证据缺失", "语义冲突"]
RNG = np.random.default_rng(2026)
NB = 3000


def norm_label(x):
    return "元数据错配" if x.startswith("元数据错配") else x


def n_markers(claim):
    nums = set()
    for m in re.finditer(r"\[(\d{1,3}(?:\s*[-–—~～,，、]\s*\d{1,3})*)\]", claim or ""):
        nums.add(m.group(1))
    return len(nums)


def rel_position(body, claim):
    b = body.replace("*", "")
    c = (claim or "").replace("*", "").lstrip("-#> ").strip()
    for L in (24, 14):
        i = b.find(c[:L]) if len(c) >= L else -1
        if i >= 0:
            return i / max(len(b), 1)
    return np.nan


def load(models=None):
    models = models or MODELS
    qs = {q["编号"]: q for q in R.get_sample()}
    A, I, B = [], [], []
    for m in models:
        for qid, q in qs.items():
            fa, fv, fj = (d / m / f"{qid}.json" for d in (R.ANS, R.VER, R.JUD))
            base = {"model": m, "qid": qid, "lang": q["语种"], "tier": q["主题热度"], "disc": q["学科领域"], "stratum": q["分层单元"]}
            if not fa.exists():
                A.append({**base, "status": "无回答（内容过滤）"})
                continue
            if not fj.exists():
                A.append({**base, "status": "未完成"})
                continue
            a = json.loads(fa.read_text(encoding="utf-8"))
            v = json.loads(fv.read_text(encoding="utf-8"))
            o = json.loads(fj.read_text(encoding="utf-8"))
            body = V.split_answer(a["content"])[0]
            u = a.get("usage") or {}
            n = o["n_instances"]
            A.append({**base, "status": "完成", "n_inst": n, "n_hall": o["n_hallucinated"], "n_refs": o.get("n_refs"),
                      "ghost": len(o["ghost_refs"]), "n_und": o.get("n_undetermined", 0), "chars": len(a["content"]),
                      "out_tokens": u.get("completion_tokens"),
                      "reason_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or u.get("reasoning_tokens"), "seconds": a.get("seconds"), "judges": "|".join(o.get("judges", []))})
            for b in v["bib"]:
                lab = b["label"]
                B.append({**base, "n": b["n"], "label": norm_label(lab) if lab.startswith("元数据错配") else lab,
                          "fields": re.findall(r"（(.*?)）", lab)[0].split("、") if lab.startswith("元数据错配") else [],
                          "cited": b["cited"]})
            for r in o["rows"]:
                labs = [norm_label(x) for x in r["labels"] if x != "无幻觉"]
                j = r.get("judge") or {}
                ev = j.get("evidence", "无")
                vs = j.get("votes", [])
                I.append({**base, "k": r["k"], "marker": r["marker"], "claim": r["claim"], "stage3": r["stage3"],
                          "labels": labs, "hall": bool(labs), "und": r.get("undetermined", False),
                          "L1": bool(set(labs) & L1T), "L2": bool(set(labs) & L2T), "L3": bool(set(labs) & L3T),
                          "group": n_markers(r["claim"]) >= 2, "pos": rel_position(body, r["claim"]),
                          "has_abs": ev != "无" and "未能获取摘要" not in ev, "has_d": ev != "无",
                          "abs_src": j.get("abstract_source", "无"), "rule": j.get("rule", ""),
                          "v1": (vs[0]["parsed"] or {}).get("types") if len(vs) > 0 else None,
                          "v2": (vs[1]["parsed"] or {}).get("types") if len(vs) > 1 else None,
                          "v3": (vs[2]["parsed"] or {}).get("types") if len(vs) > 2 else None,
                          "judge_names": "|".join(v_["judge"] for v_ in vs), "evidence": ev, "reference": j.get("reference", ""),
                          "reasons": " ‖ ".join(f"{v_['judge']}：{(v_['parsed'] or {}).get('reason','')}" for v_ in vs)})
    A, I, B = pd.DataFrame(A), pd.DataFrame(I), pd.DataFrame(B)
    I["pass1"] = ~I["L1"]
    I["pass2"] = I["pass1"] & ~I["L2"]
    I["pass3"] = I["pass2"] & ~I["L3"]
    I["pos_bin"] = pd.cut(I["pos"], [-0.001, 1 / 3, 2 / 3, 1.001], labels=["前段", "中段", "后段"])
    return A, I, B


def rate_ci(df, col, n=NB):
    """以问题为单位的整群自助法：返回 (点估计, 下限, 上限)。df 需含 qid。"""
    if len(df) == 0:
        return (np.nan,) * 3
    g = df.groupby("qid")[col].agg(["sum", "count"])
    s, c = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = s.sum() / c.sum()
    ix = RNG.integers(0, len(g), (n, len(g)))
    bs = s[ix].sum(1) / np.maximum(c[ix].sum(1), 1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def diff_ci(df, col, flag, n=NB):
    """flag 为布尔列：True 组减 False 组的率差，以问题为单位整群自助。任一组为空返回 NaN。"""
    d1, d0 = df[df[flag].astype(bool)], df[~df[flag].astype(bool)]
    if len(d1) == 0 or len(d0) == 0:
        return (np.nan,) * 3
    qids = sorted(df.qid.unique())
    g1 = d1.groupby("qid")[col].agg(["sum", "count"]).reindex(qids).fillna(0)
    g0 = d0.groupby("qid")[col].agg(["sum", "count"]).reindex(qids).fillna(0)
    s1, c1, s0, c0 = (x.to_numpy(float) for x in (g1["sum"], g1["count"], g0["sum"], g0["count"]))
    est = s1.sum() / max(c1.sum(), 1) - s0.sum() / max(c0.sum(), 1)
    ix = RNG.integers(0, len(qids), (n, len(qids)))
    bs = s1[ix].sum(1) / np.maximum(c1[ix].sum(1), 1) - s0[ix].sum(1) / np.maximum(c0[ix].sum(1), 1)
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def kappa(x, y):
    x, y = np.asarray(x, bool), np.asarray(y, bool)
    po = (x == y).mean()
    pe = x.mean() * y.mean() + (1 - x.mean()) * (1 - y.mean())
    return (po - pe) / (1 - pe) if pe < 1 else np.nan


def compute(A, I, B):
    S = {}
    done = A[A.status == "完成"]
    S["n_answers"] = {"expected": len(MODELS) * 48, "done": int(len(done)),
                      "missing": A[A.status != "完成"].groupby(["model", "status"]).size().reset_index(name="n").to_dict("records")}
    S["n_instances"] = int(len(I))
    S["judge_groups"] = sorted(set(done["judges"]))

    # ---- 逐模型总表
    rows = []
    for m in MODELS:
        a, i, b = done[done.model == m], I[I.model == m], B[B.model == m]
        if len(a) == 0:
            continue
        est, lo, hi = rate_ci(i, "hall")
        l1, l2, l3 = (rate_ci(i, c) for c in ("L1", "L2", "L3"))
        n = len(i)
        rows.append({"model": m, "name": DISP[m], "origin": "海外" if m in OVERSEAS else "国产", "n_answers": len(a), "N": n,
                     "N_hall": int(i.hall.sum()), "CHR": est, "CHR_lo": lo, "CHR_hi": hi,
                     "L1": l1[0], "L1_lo": l1[1], "L1_hi": l1[2], "L2": l2[0], "L2_lo": l2[1], "L2_hi": l2[2],
                     "L3": l3[0], "L3_lo": l3[1], "L3_hi": l3[2],
                     "inst_per_answer": a.n_inst.mean(), "valid_per_answer": (a.n_inst - a.n_hall).mean(),
                     "refs_per_answer": a.n_refs.mean(), "ghost_per_answer": a.ghost.mean(), "ghost_total": int(a.ghost.sum()),
                     "und": int(i.und.sum()), "chars": a.chars.mean(), "out_tokens": a.out_tokens.mean(), "seconds": a.seconds.mean(),
                     "pass1": i.pass1.mean(), "pass2": i.pass2.mean(), "pass3": i.pass3.mean(),
                     "refs_total": len(b), "ref_fab": (b.label == "文献虚构").mean(), "ref_meta": (b.label == "元数据错配").mean(),
                     "ref_ok": (b.label == "书目正确").mean(), "ref_unchecked": (b.label == "文献存在（题录未能核对）").mean()})
    T = pd.DataFrame(rows)
    S["models"] = T.to_dict("records")
    est = rate_ci(I, "hall")
    S["overall"] = {"N": len(I), "N_hall": int(I.hall.sum()), "CHR": est[0], "CHR_lo": est[1], "CHR_hi": est[2],
                    "L1": I.L1.mean(), "L2": I.L2.mean(), "L3": I.L3.mean(),
                    "pass1": I.pass1.mean(), "pass2": I.pass2.mean(), "pass3": I.pass3.mean(),
                    "n1": int(I.pass1.sum()), "n2": int(I.pass2.sum()), "n3": int(I.pass3.sum()),
                    "valid_per_answer": (done.n_inst - done.n_hall).mean(), "inst_per_answer": done.n_inst.mean(),
                    "refs_per_answer": done.n_refs.mean(), "ghost_total": int(done.ghost.sum()), "refs_total": len(B),
                    "ref_fab": (B.label == "文献虚构").mean(), "ref_meta": (B.label == "元数据错配").mean(),
                    "ref_ok": (B.label == "书目正确").mean(), "und": int(I.und.sum())}
    for g, ms in (("海外", OVERSEAS), ("国产", set(MODELS) - OVERSEAS)):
        i = I[I.model.isin(ms)]
        e = rate_ci(i, "hall")
        S["overall"][f"CHR_{g}"] = e
        S["overall"][f"L3_{g}"] = i.L3.mean()
    d_ = diff_ci(I.assign(ov=I.model.isin(OVERSEAS)), "hall", "ov")
    S["overall"]["diff_overseas_minus_domestic"] = d_

    # ---- 类型计数
    tc = {}
    for m in MODELS:
        i = I[I.model == m]
        if len(i):
            tc[m] = {t: int(i.labels.map(lambda L, t=t: t in L).sum()) for t in TYPES}
            tc[m]["N"] = len(i)
    S["type_counts"] = tc
    S["type_counts_all"] = {t: int(I.labels.map(lambda L, t=t: t in L).sum()) for t in TYPES}
    S["multi_label"] = {"two_plus": int((I.labels.map(len) >= 2).sum()), "hall": int(I.hall.sum())}
    fld = B[B.label == "元数据错配"].fields.explode().value_counts().to_dict()
    S["meta_fields"] = fld
    S["meta_fields_by_model"] = {m: B[(B.model == m) & (B.label == "元数据错配")].fields.explode().value_counts().to_dict() for m in MODELS}
    S["meta_n_refs"] = int((B.label == "元数据错配").sum())
    S["meta_multi_field"] = int((B[B.label == "元数据错配"].fields.map(len) >= 2).sum())

    # ---- 模型间检验：在各模型均有回答的共同问题上做 Friedman 与成对 Wilcoxon（Holm 校正）
    piv = I.groupby(["qid", "model"]).apply(lambda g: g.hall.mean()).unstack()
    common = piv.dropna()
    S["friedman"] = {"n_questions": len(common)}
    if len(common) >= 5 and common.shape[1] >= 3:
        fr = stats.friedmanchisquare(*[common[m] for m in common.columns])
        S["friedman"].update({"chi2": fr.statistic, "p": fr.pvalue, "df": common.shape[1] - 1})
        pairs = []
        for a_, b_ in __import__("itertools").combinations(common.columns, 2):
            try:
                w = stats.wilcoxon(common[a_], common[b_])
                pairs.append({"a": a_, "b": b_, "diff": float((common[a_] - common[b_]).mean()), "p": float(w.pvalue)})
            except ValueError:
                pass
        pairs.sort(key=lambda x: x["p"])
        mm = len(pairs)
        run = 0.0
        for r_, p_ in enumerate(pairs):
            run = max(run, min(1.0, p_["p"] * (mm - r_)))
            p_["p_holm"] = run
        S["pairs"] = pairs
    # ---- 影响因素（问题为单位的整群自助 + 非参数检验）
    qlev = I.groupby(["qid", "lang", "tier", "disc"]).apply(lambda g: pd.Series({"chr": g.hall.mean(), "l3": g.L3.mean(), "l2": g.L2.mean()})).reset_index()
    S["factors"] = {}
    for col, lab in (("lang", "语种"), ("tier", "热度"), ("disc", "学科")):
        S["factors"][lab] = {}
        for k, g in I.groupby(col):
            e = rate_ci(g, "hall")
            S["factors"][lab][k] = {"CHR": e[0], "lo": e[1], "hi": e[2], "N": len(g), "L1": g.L1.mean(), "L2": g.L2.mean(), "L3": g.L3.mean(),
                                    "inst_per_answer": g.groupby(["model", "qid"]).size().mean()}
    for col, pos, lab in (("lang", "中文", "语种"), ("tier", "冷门", "热度")):
        d = diff_ci(I.assign(f=I[col] == pos), "hall", "f")
        x, y = qlev[qlev[col] == pos].chr, qlev[qlev[col] != pos].chr
        pv = float(stats.mannwhitneyu(x, y).pvalue) if len(x) and len(y) else np.nan
        S["factors"][lab]["diff"] = {"pos": pos, "est": d[0], "lo": d[1], "hi": d[2], "p": pv, "n1": len(x), "n0": len(y)}
        for cname in ("L1", "L2", "L3"):
            dd = diff_ci(I.assign(f=I[col] == pos), cname, "f")
            S["factors"][lab]["diff_" + cname] = {"est": dd[0], "lo": dd[1], "hi": dd[2]}
    grp = [g.chr.to_numpy() for _, g in qlev.groupby("disc")]
    kw = stats.kruskal(*grp) if len(grp) >= 2 else None
    S["factors"]["学科"]["kruskal"] = {"H": float(kw.statistic) if kw else None, "p": float(kw.pvalue) if kw else None, "groups": len(grp)}
    # 语种×热度×模型
    S["factors"]["lang_tier"] = {f"{l}-{t}": rate_ci(g, "hall") for (l, t), g in I.groupby(["lang", "tier"])}
    S["factors"]["lang_by_model"] = {m: {l: rate_ci(I[(I.model == m) & (I.lang == l)], "hall")[0] for l in ("中文", "英文")} for m in MODELS if (I.model == m).any()}
    S["factors"]["tier_by_model"] = {m: {t: rate_ci(I[(I.model == m) & (I.tier == t)], "hall")[0] for t in ("热门", "冷门")} for m in MODELS if (I.model == m).any()}
    S["factors"]["disc_by_model"] = {m: {d: rate_ci(I[(I.model == m) & (I.disc == d)], "hall")[0] for d in sorted(I.disc.unique())} for m in MODELS if (I.model == m).any()}
    # ---- 5.3：来源（海外/国产）与规模（旗舰/轻量、参数量）
    I["origin"] = np.where(I.model.isin(OVERSEAS), "海外", "国产")
    I["mtier"] = I.model.map(TIER)
    S["factors"]["origin_by_factor"] = {}
    for col, lab in (("lang", "语种"), ("tier", "热度"), ("disc", "学科")):
        S["factors"]["origin_by_factor"][lab] = {f"{o}-{k}": {"CHR": g.hall.mean(), "L2": g.L2.mean(), "L3": g.L3.mean(), "N": len(g)}
                                                 for (o, k), g in I.groupby(["origin", col])}
    S["factors"]["layer_by_factor"] = {lab: {k: {c: g[c].mean() for c in ("L1", "L2", "L3")} for k, g in I.groupby(col)}
                                       for col, lab in (("lang", "语种"), ("tier", "热度"), ("disc", "学科"))}
    S["size"] = {"by_tier": {t: dict(zip(("CHR", "lo", "hi"), rate_ci(g, "hall"))) | {"N": len(g), "L2": g.L2.mean(), "L3": g.L3.mean()}
                             for t, g in I.groupby("mtier")},
                 "by_origin_tier": {f"{o}-{t}": {"CHR": g.hall.mean(), "N": len(g)} for (o, t), g in I.groupby(["origin", "mtier"])}}
    pm = T[T.model.isin(PARAMS_B)]
    if len(pm) >= 4:
        S["size"]["spearman_params_chr"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(pm.model.map(PARAMS_B), pm.CHR))))
        S["size"]["spearman_params_L2"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(pm.model.map(PARAMS_B), pm.L2))))
    S["size"]["family_pairs"] = {}
    for big, small in (("gpt-6.2-astra", "gpt-6.2-sol"), ("claude-opus-5.5", "claude-haiku-5.5"), ("gemini-4-carbon", "gemini-4-neon"),
                       ("deepseek-v4-pro", "deepseek-flash"), ("qwen4-max", "qwen3.8-flash"), ("glm-5.4", "glm-5.3-flash")):
        if (T.model == big).any() and (T.model == small).any():
            S["size"]["family_pairs"][f"{big}|{small}"] = (float(T[T.model == big].CHR.iloc[0]), float(T[T.model == small].CHR.iloc[0]))
    # ---- 位置与引用密度
    P = I.dropna(subset=["pos"])
    S["position"] = {"found_share": float(I.pos.notna().mean())}
    for lab, g in P.groupby("pos_bin"):
        S["position"][lab] = {"CHR": rate_ci(g, "hall"), "L1": rate_ci(g, "L1"), "L2": rate_ci(g, "L2"), "L3": rate_ci(g, "L3"), "N": len(g)}
    x, y = P[P.pos_bin == "后段"], P[P.pos_bin == "前段"]
    S["position"]["late_minus_early"] = diff_ci(P.assign(f=P.pos_bin == "后段")[P.pos_bin.isin(["前段", "后段"])], "hall", "f")
    S["position"]["spearman"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(P.pos, P.hall))))
    S["density"] = {"single": rate_ci(I[~I.group], "hall"), "group": rate_ci(I[I.group], "hall"),
                    "n_single": int((~I.group).sum()), "n_group": int(I.group.sum()),
                    "L3_single": I[~I.group].L3.mean(), "L3_group": I[I.group].L3.mean(),
                    "L2_single": I[~I.group].L2.mean(), "L2_group": I[I.group].L2.mean(),
                    "diff": diff_ci(I, "hall", "group"),
                    "by_model": {m: {"single": I[(I.model == m) & ~I.group].hall.mean(), "group": I[(I.model == m) & I.group].hall.mean(),
                                     "n_group": int(((I.model == m) & I.group).sum())} for m in MODELS if (I.model == m).any()}}
    dens = done.assign(c=done.n_inst)
    S["density"]["corr_inst_chr"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(done.n_inst, done.n_hall / done.n_inst.clip(lower=1)))))
    # ---- 评判可靠性
    U = I[I.has_d | I.has_abs | (I.rule != "")]
    U = I[I.rule != ""]
    S["judge"] = {"units": len(U), "unanimous12": float((U.rule == "两模型一致").mean()),
                  "abs_coverage": float(U.has_abs.mean()), "undetermined_units": int(U.und.sum()),
                  "abs_by_lang": U.groupby("lang").has_abs.mean().to_dict(), "abs_by_src": U.abs_src.value_counts().to_dict(),
                  "failed_rule": int(U.rule.str.contains("失败").sum())}

    def flag(t):
        return None if t is None else (any(x not in ("无", "无法判定") for x in t))
    both = U[U.v1.notna() & U.v2.notna()]
    f1, f2 = both.v1.map(flag), both.v2.map(flag)
    S["judge"]["kappa12"] = float(kappa(f1, f2))
    S["judge"]["agree12_flag"] = float((f1 == f2).mean())
    S["judge"]["exact12"] = float((both.v1.map(lambda t: "、".join(t)) == both.v2.map(lambda t: "、".join(t))).mean())
    S["judge"]["third_called"] = float(U.v3.notna().mean())
    jj = {}
    for name in sorted({n_ for s in U.judge_names for n_ in s.split("|") if n_}):
        jj[name] = {}
    votes = []
    for _, r in U.iterrows():
        for nm, v_ in zip(r.judge_names.split("|"), (r.v1, r.v2, r.v3)):
            if nm:
                votes.append((nm, v_))
    vd = pd.DataFrame(votes, columns=["judge", "t"])
    S["judge"]["per_judge"] = {j: {"n": int(len(g)), "parse_fail": float(g.t.isna().mean()),
                                   "flag_rate": float(g.t.dropna().map(flag).mean()),
                                   "undet_rate": float(g.t.dropna().map(lambda t: "无法判定" in t).mean())} for j, g in vd.groupby("judge")}
    sens = {}
    for lab, g in (("全部", I), ("有摘要", I[I.has_abs]), ("仅题录", I[I.has_d & ~I.has_abs])):
        e = rate_ci(g, "L3") if len(g) else (np.nan,) * 3
        sens[lab] = {"N": len(g), "L3": e[0], "lo": e[1], "hi": e[2]}
    S["judge"]["sens"] = sens
    S["judge"]["L3_with_abs_by_lang"] = {l: rate_ci(g, "L3")[0] for l, g in I[I.has_abs].groupby("lang")}
    return S, T


def effort():
    """5.4：同一模型 low（主实验）/high/max 三档对比，只用三档都完成的题。"""
    out = {}
    # 国产：DeepSeek-V4-Pro 官方接口（low 即主实验）；海外：Claude Sonnet 5.5 经 Claude Code 子智能体三档同通道生成
    # GPT-6.3 Astra 的 high/max 因 B.AI 余额耗尽未跑完，不纳入
    GROUPS = {"deepseek-v4-pro": {"low": "deepseek-v4-pro", "high": "deepseek-v4-pro@high", "max": "deepseek-v4-pro@max"},
              "claude-sonnet-5.5": {lv: f"claude-sonnet-5.5@cc-{lv}" for lv in ("low", "high", "max")}}
    for base, lv in GROUPS.items():
        A_, I_, _ = load(list(lv.values()))
        ok = A_[A_.status == "完成"].groupby("qid").model.nunique()
        qids = set(ok[ok == len(lv)].index)
        out[base] = {"n_questions": len(qids)}
        for k, m in lv.items():
            a, i = A_[(A_.model == m) & A_.qid.isin(qids)], I_[(I_.model == m) & I_.qid.isin(qids)]
            if len(i) == 0:
                continue
            e = rate_ci(i, "hall")
            out[base][k] = {"CHR": e[0], "lo": e[1], "hi": e[2], "N": len(i), "L1": i.L1.mean(), "L2": i.L2.mean(), "L3": i.L3.mean(),
                            "inst_per_answer": a.n_inst.mean(), "refs_per_answer": a.n_refs.mean(),
                            "out_tokens": a.out_tokens.mean(), "reason_tokens": a.reason_tokens.mean(), "seconds": a.seconds.mean()}
            for L in ("L2", "L3"):
                out[base][k][L + "_lo"], out[base][k][L + "_hi"] = rate_ci(i, L)[1:]
        # 配对差（同一批题、以题为单位整群自助）：high−low、max−low
        for k in ("high", "max"):
            sub = I_[I_.qid.isin(qids) & I_.model.isin([lv["low"], lv[k]])].copy()
            sub["_hi"] = sub.model == lv[k]
            out[base][f"diff_{k}_low"] = {c: diff_ci(sub, c, "_hi") for c in ("hall", "L2", "L3")}
    return out


def main():
    A, I, B = load()
    S, T = compute(A, I, B)
    S["effort"] = effort()
    with open(OUTD / "data.pkl", "wb") as f:
        pickle.dump({"A": A, "I": I, "B": B, "S": S, "T": T}, f)
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(x) for x in o]
        if isinstance(o, (np.floating, np.integer)):
            return float(o) if isinstance(o, np.floating) else int(o)
        if isinstance(o, float) and math.isnan(o):
            return None
        return o
    (OUTD / "stats.json").write_text(json.dumps(clean(S), ensure_ascii=False, indent=1), encoding="utf-8")
    T.to_csv(OUTD / "模型总表.csv", index=False, encoding="utf-8-sig")
    print("回答", S["n_answers"]["done"], "/", S["n_answers"]["expected"], "| 引用实例", S["n_instances"])
    print(T[["name", "n_answers", "N", "CHR", "L1", "L2", "L3", "valid_per_answer"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
