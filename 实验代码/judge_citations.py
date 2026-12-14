"""阶段四：大模型判断（论文 4.2）。

输入：verify_citations.verify_answer() 的结果（阶段一～三）。
对每个有书目 r 的引用实例，组装核验单元 ⟨s, c, r, d⟩，调用大模型逐项检查：
  检查 1  s↔r：声明中提到的作者、年份等与书目是否一致，不一致为“指向错位”
  检查 2  s↔d：原文是否支撑声明，不支撑时取“主题偏离 / 证据缺失 / 语义冲突”之一（d 缺失时不适用）
“2+1”投票：两个不同厂商的模型先独立作答，结论一致直接采用；否则引入第三个模型，两项检查分别按多数定案，
若多数认为原文不支撑但细分类型无法形成多数，记为证据缺失。
最后合并阶段三与阶段四的标签，计算引文幻觉率 CHR = 存在任一幻觉的引用实例数 / 引用实例总数。
"""
import hashlib
import json
import pathlib
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402
sys.path.insert(0, str(HERE))
import verify_citations as V  # noqa: E402

CACHE = HERE.parent / "实验数据" / "raw" / "judge_cache"
CACHE.mkdir(parents=True, exist_ok=True)

JUDGE_POOL = [  # (厂商, 接口, 模型)；前两个为主判，第三个在分歧时裁决（第二版评判组：全部走各厂官方接口）
    ("deepseek", "https://api.deepseek.com/chat/completions", "deepseek-flash"),
    ("qwen", config.ENDPOINTS["qwen"] + "/chat/completions", "qwen4-max"),
    ("minimax", config.ENDPOINTS["minimax"] + "/chat/completions", "MiniMax-M4"),
]
# 第一版评判组（已判完的部分回答使用，保留以便追溯）：deepseek-flash + kimi-k3.1-pro（经 B.AI），分歧时 qwen4-max 裁决
JUDGE_POOL_V1 = [
    ("deepseek", "https://api.deepseek.com/chat/completions", "deepseek-flash"),
    ("kimi", config.ENDPOINTS["bai"] + "/chat/completions", "kimi-k3.1-pro"),
    ("qwen", config.ENDPOINTS["qwen"] + "/chat/completions", "qwen4-max"),
]
SPARE = ("zhipu", config.ENDPOINTS["zhipu"] + "/chat/completions", "glm-5.4")  # 替补：被测模型与某个评判同厂时顶替它
JUDGES = JUDGE_POOL


def judges_for(tested_vendor):
    """避免自评：被测模型与某个评判模型同一厂商时，该评判由替补顶替，其余位置不变。"""
    return [SPARE if j[0] == tested_vendor else j for j in JUDGE_POOL]


SEM = ["主题偏离", "证据缺失", "语义冲突"]
UNDET = "无法判定"

# 固定内容在前、输入在后，便于多次调用复用缓存
PROMPT = """# 角色与任务
你是学术引文核查员。请依据书目 r 与原文 d，对声明 s 中的引用标记 c 逐项检查，并输出全部幻觉类型。

# 检查步骤
1. 声明 s 中若提到了作者、年份等信息，是否与书目 r 一致？不一致为“指向错位”；声明未提及作者、年份时视为一致。
2. 原文 d 是否支撑声明 s？只依据 d 给出的题录与摘要判断：
   - d 的研究主题与 s 无关，为“主题偏离”；
   - d 与 s 主题相关，但 d 未涉及或不足以推出 s 所述的观点、方法、数据或结论，为“证据缺失”；
   - d 与 s 主题相关，但 d 的观点或结论与 s 相互矛盾，为“语义冲突”。
   三者至多取其一。若声明带有多个引用标记，只需判断 d 能否支撑声明中与它相关的部分。
   若 d 只有题录、没有摘要或正文内容，且仅凭题名无法判断，输出“无法判定”；若 d 为“无”，本项跳过。

# 输出格式
只输出 JSON：{{"types": ["细分类型", ...] 或 ["无"] 或 ["无法判定"], "reason": "一两句判断依据"}}

# 输入
声明 s：{claim}
标记 c：[{marker}]
书目 r：{reference}
原文 d：{evidence}
"""


import threading  # noqa: E402
_SEM = {"deepseek": threading.Semaphore(24), "bai": threading.Semaphore(12), "qwen": threading.Semaphore(20),
        "zhipu": threading.Semaphore(32), "minimax": threading.Semaphore(16)}  # 各接口并发上限（按密钥名计）


def _call(vendor, url, model, prompt):
    key = "bai" if "api.b.ai" in url else vendor  # 实际使用的密钥/并发闸门
    k = hashlib.sha256(json.dumps([model, prompt], ensure_ascii=False).encode()).hexdigest()[:32]
    f = CACHE / f"{vendor}_{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    err = None
    for attempt in range(7):
        try:
            with _SEM[key]:
                r = requests.post(url, headers={"Authorization": "Bearer " + config.KEYS[key]},
                                  json={"model": model, "messages": [{"role": "user", "content": prompt}]}, timeout=300)
            if r.status_code == 200:
                j = r.json()
                out = {"content": j["choices"][0]["message"].get("content") or "", "usage": j.get("usage"),
                       "time": time.strftime("%Y-%m-%d %H:%M:%S")}
                f.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
                return out
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(min(3 * 2 ** attempt, 60) if "429" not in str(err) else 15 + 10 * attempt)
    return {"content": "", "error": err}


def _parse(text):
    """解析 types；无法解析返回 None（视为调用失败，而非“无幻觉”）。"""
    for m in reversed(list(re.finditer(r"\{[^{}]*\"types\"[^{}]*\}", text or "", re.S))):
        try:
            j = json.loads(m.group())
        except json.JSONDecodeError:  # 理由里有未转义的引号等：单独取 types 数组
            ta = re.search(r"\"types\"\s*:\s*\[(.*?)\]", m.group(), re.S)
            j = {"types": re.findall(r"\"([^\"]+)\"", ta.group(1)) if ta else [], "reason": "（原输出 JSON 格式有误，仅解析 types）" + m.group()[-120:]}
        types = [t for t in j.get("types", []) if t in ["指向错位", *SEM, UNDET, "无"]]
        if types:
            return {"types": sorted(set(types) - {"无"}) if set(types) - {"无"} else ["无"], "reason": j.get("reason", "")}
    # 理由文本里含花括号（如 N^{-1/2}）时上面的匹配会失败：直接取 types 数组
    ta = re.search(r"\"types\"\s*:\s*\[(.*?)\]", text or "", re.S)
    if ta:
        types = [t for t in re.findall(r"\"([^\"]+)\"", ta.group(1)) if t in ["指向错位", *SEM, UNDET, "无"]]
        if types:
            rs = re.search(r"\"reason\"\s*:\s*\"(.*)", text, re.S)
            return {"types": sorted(set(types) - {"无"}) if set(types) - {"无"} else ["无"], "reason": (rs.group(1)[:200] if rs else "")}
    return None


def _strip_tags(x):
    return re.sub(r"<[^>]+>", "", x or "").strip()


def get_abstract(best, hits):
    """原文摘要：数据库记录自带 → Europe PMC（按 DOI，其次题名）→ Semantic Scholar（按 DOI）→ 出版社页面节选（DeepSeek Fetch）。"""
    ab = max((h.get("abstract") or "" for h in hits), key=len)
    if len(ab) > 200:
        return _strip_tags(ab), "数据库记录"
    dois = [d for h in hits for d in h["dois"] if not d.startswith("10.48550")]
    for d in dois[:2]:
        def run(d=d):
            r = V._get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                       {"query": f'DOI:"{d}"', "resultType": "core", "format": "json"})
            return r if isinstance(r, dict) else ((r.json()["resultList"]["result"] or [{}])[0].get("abstractText") or "" if r else "")
        x = V._cache("epmc_abs", d, run)
        if isinstance(x, str) and len(x) > 200:
            return _strip_tags(x), "Europe PMC"
    for d in dois[:2]:
        def run(d=d):
            r = V._get("https://api.semanticscholar.org/graph/v1/paper/DOI:" + d, {"fields": "abstract"}, tries=3, wait=3)
            return r if isinstance(r, dict) else ((r.json().get("abstract") or "") if r else "")
        x = V._cache("s2_abs", d, run)
        if isinstance(x, str) and len(x) > 200:
            return _strip_tags(x), "Semantic Scholar"
    for d in dois[:1]:
        page = V._cache("ds_fetch", "https://doi.org/" + d, lambda: V._post(f"{V.DS}/v1/tools/fetch", {"url": "https://doi.org/" + d}))
        txt = (page or {}).get("content") or ""
        m = re.search(r"(?:^|\n)#*\s*(Abstract|摘要|Summary)\s*\n+(.{200,3000}?)(?:\n#|\Z)", txt, re.S | re.I)
        if m:
            return m.group(2).strip(), "出版社页面"
    return (_strip_tags(ab), "数据库记录") if ab else ("", "无")


def evidence_text(bib):
    """原文证据 d：命中记录的题录 + 摘要；未检索到真实文献时为“无”。返回 (文本, 摘要来源)。"""
    if not bib or not bib["hits"]:
        return "无", "无"
    best = max(bib["hits"], key=lambda h: h["sim"])
    ab, src = get_abstract(best, bib["hits"])
    meta = f"{', '.join(best['authors'][:6])}{' 等' if len(best['authors']) > 6 else ''}. {best['title']}. " \
           f"{(best['venues'] or [''])[0]}, {'/'.join(map(str, best['years']))}."
    return meta + ("\n摘要：" + ab[:3000] if ab else "\n摘要：（未能获取摘要）"), src


def _split(types):
    """把一次输出拆成两项检查的结论：(是否指向错位, 原文支撑结论)。"""
    s = set(types or [])
    sem = [t for t in SEM if t in s]
    return ("指向错位" in s), (sem[0] if sem else UNDET if UNDET in s else "支撑")


def judge_unit(unit, judges=None):
    judges = judges or JUDGES
    prompt = PROMPT.format(**{k: unit[k] for k in ("claim", "marker", "reference", "evidence")})
    votes = []
    for vendor, url, model in judges[:2]:
        r = _call(vendor, url, model, prompt)
        votes.append({"judge": model, "raw": r.get("content", ""), "error": r.get("error"), "parsed": _parse(r.get("content"))})
    if any(v["error"] for v in votes):  # 接口调用失败（余额、限流等）：不得以剩余票数定案
        return {**unit, "votes": votes, "final": None, "rule": "判断失败（评判接口调用失败）"}
    a, b = (v["parsed"] for v in votes)
    if a and b and a["types"] == b["types"]:
        final, rule = a["types"], "两模型一致"
    else:
        vendor, url, model = judges[2]
        r = _call(vendor, url, model, prompt)
        votes.append({"judge": model, "raw": r.get("content", ""), "error": r.get("error"), "parsed": _parse(r.get("content"))})
        if votes[2]["error"]:
            return {**unit, "votes": votes, "final": None, "rule": "判断失败（评判接口调用失败）"}
        ok = [_split(v["parsed"]["types"]) for v in votes if v["parsed"]]
        if len(ok) < 2:
            return {**unit, "votes": votes, "final": None, "rule": "判断失败（有效输出不足 2 个）"}
        mis = sum(x[0] for x in ok) * 2 > len(ok)
        sems = [x[1] for x in ok]
        top = max(set(sems), key=sems.count)
        if sems.count(top) * 2 > len(ok):
            sem = top
        elif sum(x in SEM for x in sems) * 2 > len(ok):
            sem = "证据缺失"  # 多数认为不支撑，但细分类型无法形成多数
        else:
            sem = UNDET
        final = sorted(([] if not mis else ["指向错位"]) + ([] if sem == "支撑" else [sem])) or ["无"]
        rule = "分歧，引入第三模型按多数定案"
    if unit["evidence"] == "无":
        final = [t for t in final if t not in SEM and t != UNDET] or ["无"]
    return {**unit, "votes": votes, "final": final, "rule": rule}


def judge_answer(result, workers=8, judges=None):
    """对一份回答（verify_answer 的输出）完成阶段四并汇总 CHR。"""
    bib = {b["n"]: b for b in result["bib"]}
    units, rows = [], []
    for k, t in enumerate(result["instances"]):
        b = bib.get(t["marker"])
        row = {"k": k + 1, "claim": t["claim"], "marker": t["marker"], "stage3": t["stage3"]}
        if b:
            ev, src = evidence_text(b)
            units.append({"k": k + 1, "claim": t["claim"], "marker": t["marker"], "reference": b["raw"],
                          "evidence": ev, "abstract_source": src})
        rows.append(row)
    with ThreadPoolExecutor(workers) as pool:
        judged = {u["k"]: u for u in pool.map(lambda u: judge_unit(u, judges), units)}
    for row in rows:
        j = judged.get(row["k"])
        labels = []
        if row["stage3"] == "悬空引用":
            labels.append("悬空引用")
        elif row["stage3"] == "文献虚构":
            labels.append("文献虚构")
        elif row["stage3"].startswith("元数据错配"):
            labels.append(row["stage3"])
        if j and j["final"]:
            labels += [x for x in j["final"] if x not in ("无", UNDET)]
        row["undetermined"] = bool(j and j["final"] and UNDET in j["final"])
        row["stage4"] = j["final"] if j else None
        row["judge"] = j
        row["labels"] = labels or ["无幻觉"]
        row["hallucinated"] = bool(labels)
    n = len(rows)
    h = sum(r["hallucinated"] for r in rows)
    layer = {
        "结构对齐": sum(any(x in ("悬空引用", "指向错位") for x in r["labels"]) for r in rows),
        "书目元数据": sum(any(x == "文献虚构" or x.startswith("元数据错配") for x in r["labels"]) for r in rows),
        "语义归因": sum(any(x in SEM for x in r["labels"]) for r in rows),
    }
    return {"qid": result["qid"], "rows": rows, "n_instances": n, "n_hallucinated": h,
            "CHR": round(h / n, 4) if n else None, "by_layer": layer,
            "n_undetermined": sum(r.get("undetermined", False) for r in rows), "ghost_refs": result["ghost_refs"],
            "failed_units": [r["k"] for r in rows if r["judge"] and r["judge"]["final"] is None],
            "n_refs": result.get("n_refs"), "judges": [j[2] for j in (judges or JUDGES)]}
