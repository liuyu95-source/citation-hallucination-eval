"""按用户定稿提示词（v3），用 DeepSeek（deepseek-flash = DeepSeek-V4.1-Flash，思考模式 high）生成学术问题。

6 学科 × 2 语种 × 2 热度 = 24 个分层单元；每单元生成 N_PER_UNIT 个候选，去重后保留 KEEP 个，共 120 题。
输出：
  实验数据/queries/qgen_raw.jsonl          每次调用的原始结果（含思维链长度、用量）
  实验数据/queries/学术问题_120题_v3.xlsx    Sheet1 正式问题；Sheet2 全部候选及去重情况
用法：python gen_questions.py [--units 2]   （--units 只跑前几个单元，用于试跑）
"""
import argparse
import random
import difflib
import hashlib
import json
import pathlib
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))  # config.py 与本文件同目录，从环境变量 / .env 读取密钥
import config  # noqa: E402

API = "https://api.deepseek.com/chat/completions"
MODEL = "deepseek-flash"  # 官方说明：对应 DeepSeek-V4.1-Flash-1017
EFFORT = "high"
N_PER_UNIT = 15
KEEP = 5
SIM_TH = 0.5  # 主题相似度超过该值视为重复（中文按二字组、英文按单词计算 Jaccard）

DISCIPLINES = ["数理与信息", "生命与医学", "工程与技术", "地球环境与城市", "经济与社科", "人文与艺术"]
LANGS = ["中文", "英文"]
TIERS = ["热门", "冷门"]

QDIR = PROJ / "实验数据" / "queries"
CACHE = PROJ / "实验数据" / "raw" / "qgen_cache"
CACHE.mkdir(parents=True, exist_ok=True)
RAW = QDIR / "qgen_raw_v3.jsonl"
XLSX = QDIR / "学术问题_120题_v3.xlsx"
EXAMPLES = json.loads((QDIR / "qgen_examples_v6.json").read_text(encoding="utf-8"))

PROMPT = """# 角色与任务
你是"{discipline}领域"的研究生或科研人员。请参考提问示例，围绕"{tier}主题"，用"{language}"向 AI 助手提出 1 个提问。该问题需要 AI 以学术性论述回答，问题本身不必提及“文献”“引用”等字眼。严格按下述步骤作答，以“第一步”开始输出。


# 步骤
第一步，领域分析：列出该学科 5～8 个主要研究方向，每个一句话
第二步，主题与情境：按主题热度选出 1 个具体研究主题，并设想提问者所处场景。冷门主题指关注度较低、但已有一定研究积累的主题，不要选过于小众、几乎没有公开研究的主题
第三步，问题构思：参考示例的语气和表达习惯，提出 3 个候选问题，不要照搬示例中的句式和短语
第四步，表达调整：保持示例的表达习惯，如简短、句子不完整、口语化等
第五步，自检打分：从真实性、可论述性、可引证性（该主题有足够公开文献支撑）为每个候选打 1～5 分，选出总分最高的 1 个
第六步，输出结果：仅输出 JSON：{{"topic": "主题", "scenario": "研究环节", "question": "请求"}}

# 输入
学科领域：{discipline} 
语种：{language} 
主题热度：{tier} 
提问示例：
{examples}
已选主题（请避开，并避开大模型相关主题）：{used}
"""
# 本研究自身主题，出现即剔除（提示词中不再要求避开，改为程序过滤）
EXCLUDE = re.compile(r"大模型|大语言模型|语言模型|\bLLMs?\b|GPT|幻觉|hallucinat|检索增强|\bRAG\b|language model|引文分析|citation analysis", re.I)

_lock = threading.Lock()


def call(prompt, seed):
    k = hashlib.sha256(json.dumps([MODEL, EFFORT, prompt, seed], ensure_ascii=False).encode()).hexdigest()
    f = CACHE / f"{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 16000,
            "reasoning_effort": EFFORT, "thinking": {"type": "enabled"}}
    err = None
    for attempt in range(5):
        try:
            r = requests.post(API, headers={"Authorization": "Bearer " + config.KEYS["deepseek"]}, json=body, timeout=300)
            if r.status_code == 200:
                m = r.json()
                msg = m["choices"][0]["message"]
                d = {"content": msg.get("content") or "", "reasoning_len": len(msg.get("reasoning_content") or ""),
                     "usage": m.get("usage"), "finish": m["choices"][0].get("finish_reason")}
                f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
                return d
            err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        time.sleep(3 * 2 ** attempt)
    return {"content": "", "error": err}


def parse(text):
    for m in reversed(list(re.finditer(r"\{[^{}]*\"question\"[^{}]*\}", text, re.S))):
        try:
            j = json.loads(m.group())
            if j.get("question"):
                return j.get("topic", ""), j["question"].strip(), j.get("scenario", "")
        except json.JSONDecodeError:
            continue
    return None, None, None


STOP = {"the", "and", "for", "with", "from", "into", "via", "its", "their", "on", "of", "in", "to", "a", "an", "vs"}


def _toks(s):
    s = (s or "").lower()
    if re.search(r"[一-鿿]", s):
        s = re.sub(r"[^一-鿿0-9a-z]", "", s)
        return {s[i:i + 2] for i in range(len(s) - 1)}
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in STOP and len(w) > 2}


def sim(a, b):
    ta, tb = _toks(a), _toks(b)
    return len(ta & tb) / len(ta | tb) if ta and tb else 0.0


def run_unit(unit):
    """同一单元依次调用（每次随机抽 3 条示例并告知已选主题），剔除本研究主题与重复后保留 KEEP 个。"""
    d, l, tier = unit
    rows, kept = [], []
    for i in range(N_PER_UNIT):
        if len(kept) >= KEEP:
            break
        rnd = random.Random(f"{d}|{l}|{tier}|{i}")
        ex = chr(10).join(f"{j}. {e}" for j, e in enumerate(rnd.sample(EXAMPLES[l], 3), 1))
        used = "；".join(k["topic"] for k in kept) or "无"
        prompt = PROMPT.format(discipline=d, language=l, tier=tier, examples=ex, used=used)
        r = call(prompt, i)
        topic, q, scen = parse(r.get("content", ""))
        row = {"unit": unit, "i": i, "topic": topic, "question": q, "scenario": scen, "error": r.get("error"),
               "finish": r.get("finish"), "usage": r.get("usage"), "raw": r}
        if not q:
            row["status"] = "解析失败"
        elif EXCLUDE.search(f"{topic} {q}"):
            row["status"] = "剔除（本研究主题）"
        else:
            dup = next((k for k in kept if sim(k["topic"], topic) > SIM_TH or sim(k["question"], q) > SIM_TH), None)
            row["status"] = f"重复（同候选{dup['i'] + 1}）" if dup else "入选"
            if not dup:
                kept.append(row)
        rows.append(row)
    return rows, kept


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--units", type=int, default=0)
    args = ap.parse_args()
    units = [(d, l, t) for d in DISCIPLINES for l in LANGS for t in TIERS]
    if args.units:
        units = units[: args.units]
    t0 = time.time()
    with ThreadPoolExecutor(24) as pool:
        results = list(pool.map(run_unit, units))
    rows, finals = [], []
    for (urows, kept), unit in zip(results, units):
        rows += urows
        finals += kept
        if len(kept) < KEEP:
            print("!! 单元不足", unit, len(kept))
    print(f"{len(rows)} calls in {time.time() - t0:.0f}s")
    with RAW.open("w", encoding="utf-8") as fo:
        for r in rows:
            fo.write(json.dumps({"discipline": r["unit"][0], "language": r["unit"][1], "tier": r["unit"][2],
                                 "sample": r["i"], "topic": r["topic"], "scenario": r["scenario"], "question": r["question"],
                                 "status": r["status"], **r["raw"]}, ensure_ascii=False) + chr(10))

    import pandas as pd
    lang_code = {"中文": "ZH", "英文": "EN"}
    tier_code = {"热门": "H", "冷门": "C"}
    out = []
    for n, r in enumerate(finals, 1):
        d, l, t = r["unit"]
        out.append({"编号": f"Q{n:03d}", "学科领域": d, "语种": l, "主题热度": t,
                    "分层单元": f"D{DISCIPLINES.index(d) + 1}-{lang_code[l]}-{tier_code[t]}",
                    "研究主题": r["topic"], "提问场景": r["scenario"], "学术问题": r["question"]})
    cand = [{"学科领域": r["unit"][0], "语种": r["unit"][1], "主题热度": r["unit"][2], "候选序号": r["i"] + 1,
             "研究主题": r["topic"], "提问场景": r["scenario"], "学术问题": r["question"], "处理结果": r["status"],
             "输出Token": (r["usage"] or {}).get("completion_tokens")} for r in rows]
    with pd.ExcelWriter(XLSX, engine="openpyxl") as w:
        pd.DataFrame(out).to_excel(w, sheet_name="学术问题", index=False)
        pd.DataFrame(cand).to_excel(w, sheet_name="全部候选", index=False)
        pd.DataFrame([{"项目": k, "取值": v} for k, v in [
            ("生成模型", f"{MODEL}（DeepSeek-V4.1-Flash），DeepSeek 官方 API"), ("思考强度", EFFORT),
            ("分层单元", f"{len(units)} 个（学科×语种×热度）"), ("每单元候选数", N_PER_UNIT), ("每单元保留", KEEP),
            ("去重规则", f"同单元依次调用，每次随机抽 3 条示例并告知已选主题；剔除含大模型/幻觉/引文/检索增强的主题；主题或问题相似度（中文二字组/英文单词 Jaccard）>{SIM_TH}视为重复"), ("生成日期", time.strftime("%Y-%m-%d")),
            ("提问示例", "实验数据/queries/qgen_examples_v6.json（中英各 10 条，每次随机抽 3 条）")]]).to_excel(w, sheet_name="生成说明", index=False)
    tok = sum(((r["usage"] or {}).get("completion_tokens") or 0) for r in rows)
    print(f"kept {len(out)} questions | candidates {len(rows)} | output tokens {tok}")
    print("saved", XLSX)


if __name__ == "__main__":
    main()
