"""两项质量审计（均为自动化、可复现）：
 A. 书目判定审计：对被判“文献虚构”的书目，若其带有 DOI，用 DOI 注册中心句柄接口核查该 DOI 是否真实存在；
 B. 阶段四复核：分层抽取核验单元，由不属于评判组、且与被测模型不同厂的大模型独立复核，比较一致率。
输出：实验数据/batch/分析/audit.json
"""
import json, pickle, re, sys, time, pathlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_batch as AB, run_batch as R, judge_citations as J  # noqa: E402

D = pickle.load(open(AB.OUTD / "data.pkl", "rb"))
I, B = D["I"], D["B"]
rng = np.random.default_rng(7)
out = {}

# ------------------------------------------------------------ A. 文献虚构 + DOI 句柄核查
def handle(doi):
    f = R.B / "分析" / "doi_handle_cache.json"
    cache = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if doi in cache:
        return cache[doi]
    code = None
    for _ in range(3):
        try:
            r = requests.get("https://doi.org/api/handles/" + doi, timeout=30, headers={"User-Agent": "citation-verify/0.1"})
            code = r.json().get("responseCode")
            break
        except Exception:  # noqa: BLE001
            time.sleep(3)
    cache[doi] = code
    f.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")
    return code

rows = []
for m in AB.MODELS:
    for p in (R.VER / m).glob("*.json"):
        v = json.loads(p.read_text(encoding="utf-8"))
        for b in v["bib"]:
            doi = (b.get("parsed") or {}).get("doi")
            rows.append({"model": m, "qid": v["qid"], "n": b["n"], "label": b["label"], "doi": doi, "raw": b["raw"][:160]})
Bd = pd.DataFrame(rows)
fab = Bd[Bd.label == "文献虚构"]
fd = fab[fab.doi.notna() & (fab.doi != "")].copy()
with ThreadPoolExecutor(8) as pool:
    fd["handle"] = list(pool.map(handle, fd.doi))
out["fabricated"] = {"n_refs": int(len(Bd)), "n_fab": int(len(fab)), "n_fab_with_doi": int(len(fd)),
                     "doi_exists": int((fd.handle == 1).sum()), "doi_not_found": int((fd.handle == 100).sum()),
                     "doi_other": int((~fd.handle.isin([1, 100])).sum()),
                     "doi_exists_cases": fd[fd.handle == 1][["model", "qid", "n", "doi", "raw"]].head(30).to_dict("records")}
# 对照：书目正确的书目带 DOI 的比例（说明 DOI 核查能力）
ok = Bd[(Bd.label == "书目正确") & Bd.doi.notna()]
out["fabricated"]["ok_with_doi"] = int(len(ok))
print("A:", {k: v for k, v in out["fabricated"].items() if k != "doi_exists_cases"})

# ------------------------------------------------------------ B. 阶段四独立复核
BAI = R.config.ENDPOINTS["bai"] + "/chat/completions"
U = I[I.rule != ""].copy()

def cls(r):
    if r.L1:
        return "指向错位"
    for t in ("语义冲突", "主题偏离", "证据缺失"):
        if t in r.labels:
            return t
    return "无法判定" if r.und else "无"
U["cls"] = U.apply(cls, axis=1)
take = {"无": 90, "证据缺失": 90, "主题偏离": 60, "语义冲突": 60, "指向错位": 30, "无法判定": 20}
S = pd.concat([g.sample(min(len(g), take[k]), random_state=7) for k, g in U.groupby("cls") if k in take])
def reviewer(model):
    return "gpt-6.2-sol" if AB.R.MODELS[model]["vendor"] == "anthropic" else "claude-sonnet-5.5"

def review(r):
    prompt = J.PROMPT.format(claim=r.claim, marker=r.marker, reference=r.reference, evidence=r.evidence)
    x = J._call("bai", BAI, reviewer(r.model), prompt)
    return J._parse(x.get("content"))

with ThreadPoolExecutor(8) as pool:
    S["rev"] = list(pool.map(review, [r for _, r in S.iterrows()]))
def rcls(p):
    if not p:
        return None
    t = set(p["types"])
    if "指向错位" in t:
        return "指向错位"
    for k in ("语义冲突", "主题偏离", "证据缺失"):
        if k in t:
            return k
    return "无法判定" if "无法判定" in t else "无"
S["rcls"] = S.rev.map(rcls)
S = S[S.rcls.notna()]
S["flag_main"] = ~S.cls.isin(["无", "无法判定"])
S["flag_rev"] = ~S.rcls.isin(["无", "无法判定"])
per = {}
for k, g in S.groupby("cls"):
    per[k] = {"n": int(len(g)), "same_class": float((g.cls == g.rcls).mean()), "same_flag": float((g.flag_main == g.flag_rev).mean()),
              "rev_dist": g.rcls.value_counts().to_dict()}
# 按抽样比例还原到总体的“判为有幻觉”一致性：对每类按总体占比加权
w = U.cls.value_counts(normalize=True)
w_flag = sum(w[k] * per[k]["same_flag"] for k in per if k in w)
out["review"] = {"n": int(len(S)), "reviewers": sorted(set(S.model.map(reviewer))), "per_class": per,
                 "kappa_flag_sample": float(AB.kappa(S.flag_main, S.flag_rev)), "agree_flag_sample": float((S.flag_main == S.flag_rev).mean()),
                 "agree_flag_weighted": float(w_flag), "class_shares": w.to_dict(),
                 "rev_flag_rate_on_main_none": float(S[S.cls == "无"].flag_rev.mean()) if (S.cls == "无").any() else None,
                 "rev_flag_rate_on_main_flag": float(S[S.flag_main].flag_rev.mean())}
print("B:", json.dumps({k: v for k, v in out["review"].items() if k != "per_class"}, ensure_ascii=False))
for k, v in per.items():
    print("  ", k, v)
(AB.OUTD / "audit.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
S[["model", "qid", "marker", "claim", "cls", "rcls", "reasons"]].to_csv(AB.OUTD / "audit_review_samples.csv", index=False, encoding="utf-8-sig")
