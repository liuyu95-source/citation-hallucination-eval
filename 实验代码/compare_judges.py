"""横向对比候选裁判模型：同一批核验单元，各模型独立判定，统计两两一致率。"""
import itertools, json, pathlib, sys
from concurrent.futures import ThreadPoolExecutor
HERE = pathlib.Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import judge_citations as J, verify_citations as V, config

CAND = [("deepseek", "https://api.deepseek.com/chat/completions", "deepseek-flash"),
        ("deepseek", "https://api.deepseek.com/chat/completions", "deepseek-v4-pro"),
        ("zhipu", config.ENDPOINTS["zhipu"] + "/chat/completions", "glm-5.4"),
        ("kimi", config.ENDPOINTS["kimi"] + "/chat/completions", "kimi-k3.1-pro"),
        ("qwen", config.ENDPOINTS["qwen"] + "/chat/completions", "qwen4-max")]

log = json.loads((HERE.parent / "实验数据/demo_pipeline/全流程示例_qwen4-max.json").read_text(encoding="utf-8"))
res = log["stage1_3"]; bib = {b["n"]: b for b in res["bib"]}
units = []
for k, t in enumerate(res["instances"], 1):
    b = bib.get(t["marker"])
    if b:
        ev, _ = J.evidence_text(b)
        units.append({"k": k, "claim": t["claim"], "marker": t["marker"], "reference": b["raw"], "evidence": ev})

def run(a):
    u, (ven, url, m) = a
    r = J._call(ven, url, m, J.PROMPT.format(**{k: u[k] for k in ("claim", "marker", "reference", "evidence")}))
    p = J._parse(r.get("content"))
    return (m, u["k"], "、".join(p["types"]) if p else "解析失败")

with ThreadPoolExecutor(10) as pool:
    out = list(pool.map(run, itertools.product(units, CAND)))
tab = {}
for m, k, v in out: tab.setdefault(m, {})[k] = v
print("单元 | " + " | ".join(m for _, _, m in CAND))
for u in units:
    print(f"{u['k']:>3}[{u['marker']}] | " + " | ".join(f"{tab[m][u['k']]:<10}" for _, _, m in CAND))
print("\n两两一致率：")
ms = [m for _, _, m in CAND]
for a, b in itertools.combinations(ms, 2):
    same = sum(tab[a][u["k"]] == tab[b][u["k"]] for u in units)
    print(f"  {a:<16} vs {b:<16} {same}/{len(units)} = {same/len(units):.0%}")
print("\n各模型判为有幻觉的单元数：")
for m in ms:
    print(f"  {m:<16} {sum(v not in ('无','无法判定','解析失败') for v in tab[m].values())}/{len(units)}"
          f"  无法判定 {sum(v=='无法判定' for v in tab[m].values())}")
(HERE.parent / "实验数据/demo_pipeline/裁判模型对比.json").write_text(json.dumps(tab, ensure_ascii=False, indent=1), encoding="utf-8")
