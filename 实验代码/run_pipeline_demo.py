"""全流程演示：问题生成 → 被测模型回答 → 阶段一～四核验 → CHR，逐步输出到 Markdown。

用法：python run_pipeline_demo.py [--discipline 生命与医学] [--language 中文] [--tier 热门] [--model qwen4-max]
输出：实验数据/demo_pipeline/全流程示例_<模型>.md 与同名 .json
"""
import argparse
import json
import pathlib
import random
import sys
import time

import requests

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen_questions as G  # noqa: E402
import verify_citations as V  # noqa: E402
import judge_citations as J  # noqa: E402
from answer_prompts import messages  # noqa: E402
config = V.config

OUT = HERE.parent / "实验数据" / "demo_pipeline"
OUT.mkdir(parents=True, exist_ok=True)


def code(s):
    return "```\n" + str(s).strip() + "\n```"


def cell(s, n=120):
    s = str(s or "").replace("\n", " ").replace("|", "\\|")
    return s if len(s) <= n else s[:n] + "…"


def ask_tested(model, q, lang):
    f = OUT / ('answer_' + model + '_' + __import__('hashlib').md5(q.encode()).hexdigest()[:10] + '.json')
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    t0 = time.time()
    r = requests.post(config.ENDPOINTS["qwen"] + "/chat/completions",
                      headers={"Authorization": "Bearer " + config.KEYS["qwen"]},
                      json={"model": model, "messages": messages(q, lang)}, timeout=900).json()
    d = {"content": r["choices"][0]["message"]["content"], "usage": r.get("usage"), "seconds": round(time.time() - t0, 1)}
    f.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discipline", default="生命与医学")
    ap.add_argument("--language", default="中文")
    ap.add_argument("--tier", default="热门")
    ap.add_argument("--model", default="qwen4-max")
    a = ap.parse_args()
    md = [f"# 全流程示例：{a.discipline} / {a.language} / {a.tier}，被测模型 {a.model}\n",
          f"运行时间：{time.strftime('%Y-%m-%d %H:%M')}\n"]
    log = {}

    # ---------------- 步骤 1：问题生成
    rnd = random.Random(f"demo|{a.discipline}|{a.language}|{a.tier}")
    ex = "\n".join(f"{j}. {e}" for j, e in enumerate(rnd.sample(G.EXAMPLES[a.language], 3), 1))
    prompt = G.PROMPT.format(discipline=a.discipline, language=a.language, tier=a.tier, examples=ex, used="无")
    g = G.call(prompt, "demo")
    topic, q, scen = G.parse(g.get("content", ""))
    log["step1"] = {"prompt": prompt, "output": g, "topic": topic, "scenario": scen, "question": q}
    md += ["## 步骤 1　问题生成（DeepSeek-V4.1-Flash，思考强度 high）\n", "**输入提示词：**\n", code(prompt),
           f"\n**模型输出**（思维链 {g.get('reasoning_len')} 字，输出 {(g.get('usage') or {}).get('completion_tokens')} tokens）：\n",
           code(g.get("content")), f"\n**解析结果：** 主题＝{topic}；场景＝{scen}\n\n**学术问题：** {q}\n"]
    print("[1] 问题：", q)

    # ---------------- 步骤 2：被测模型回答
    ans = ask_tested(a.model, q, a.language)
    msgs = messages(q, a.language)
    log["step2"] = {"messages": msgs, **ans}
    u = ans.get("usage") or {}
    md += [f"## 步骤 2　被测模型回答（{a.model}，默认参数，未开检索）\n", "**系统提示词：**\n", code(msgs[0]["content"]),
           "\n**用户提示词：**\n", code(msgs[1]["content"]),
           f"\n**模型回答**（输出 {u.get('completion_tokens')} tokens，其中思考 {(u.get('completion_tokens_details') or {}).get('reasoning_tokens')}；用时 {ans['seconds']} 秒）：\n",
           ans["content"], ""]
    print("[2] 回答长度", len(ans["content"]))

    # ---------------- 步骤 3：阶段一 三元组抽取
    body, tail = V.split_answer(ans["content"])
    refs = V.parse_ref_list(tail)
    parsed = V.parse_refs_llm(refs)
    triples = V.extract_triples(body)
    md += ["## 步骤 3　阶段一：三元组抽取\n", f"正文与参考文献切分后，得到书目 {len(refs)} 条、引用实例（行内标记）{len(triples)} 个。\n",
           "**书目字段解析：**\n", "| 编号 | 首作者 | 年份 | 题名 | 刊物 | DOI |", "|---|---|---|---|---|---|"]
    for n in sorted(refs):
        p = parsed.get(n, {})
        fa = ((p.get("authors") or [{}])[0] or {}).get("family", "")
        md.append(f"| {n} | {cell(fa, 20)} | {p.get('year')} | {cell(p.get('title'), 60)} | {cell(p.get('venue'), 30)} | {p.get('doi') or ''} |")
    md += ["\n**三元组 ⟨s, c, r⟩：**\n", "| # | 声明 s | 标记 c | 书目 r |", "|---|---|---|---|"]
    for k, t in enumerate(triples, 1):
        md.append(f"| {k} | {cell(t['claim'], 90)} | [{t['marker']}] | {cell(refs.get(t['marker'], '∅ 文末无此条'), 50)} |")
    md.append("")

    # ---------------- 步骤 4、5：阶段二 原文检索 + 阶段三 规则判定
    res = V.verify_answer(ans["content"], f"demo_{a.model}")
    log["stage1_3"] = res
    md += ["## 步骤 4　阶段二：原文检索\n", "| 编号 | 检索轨迹（来源：候选数，最高题名相似度） | 命中来源 | 真实题名 |", "|---|---|---|---|"]
    for b in res["bib"]:
        tr = "；".join(f"{t['source']}:{t['n']},{t['sim']}" for t in b["trail"])
        best = max(b["hits"], key=lambda h: h["sim"]) if b["hits"] else {}
        md.append(f"| {b['n']} | {cell(tr, 150)} | {cell(', '.join(dict.fromkeys(h['source'] for h in b['hits'])) or '未命中', 60)} | {cell(best.get('title', '∅'), 70)} |")
    md += ["\n## 步骤 5　阶段三：规则判定\n", f"幽灵参考文献（正文未引用的书目）：{res['ghost_refs'] or '无'}\n",
           "| 编号 | 判定 | 题名 | 作者 | 年份 | 刊物 | DOI |", "|---|---|---|---|---|---|---|"]
    for b in res["bib"]:
        f = b["fields"]
        cols = [cell(f[k][0] + ('：' + f[k][1] if f[k][1] and f[k][0] != '一致' else ''), 70) if k in f else "—" for k in ("题名", "作者", "年份", "刊物", "DOI")]
        md.append(f"| {b['n']} | {b['label']} | " + " | ".join(cols) + " |")
    md.append("")
    print("[3-5] 书目判定：", [(b["n"], b["label"]) for b in res["bib"]])

    # ---------------- 步骤 6：阶段四 大模型判断
    out = J.judge_answer(res)
    log["stage4"] = out
    first = next((r["judge"] for r in out["rows"] if r["judge"]), None)
    md += ["## 步骤 6　阶段四：大模型判断（主判 " + "、".join(j[2] for j in J.JUDGES[:2]) + "，分歧时 " + J.JUDGES[2][2] + " 裁决）\n"]
    if first:
        md += ["**提示词示例（第 1 个核验单元）：**\n", code(J.PROMPT.format(**{k: first[k] for k in ("claim", "marker", "reference", "evidence")}))]
    srcs = {}
    for r in out["rows"]:
        if r["judge"]:
            srcs[r["marker"]] = r["judge"]["abstract_source"]
    md += ["\n**原文证据 d 的摘要来源：** " + "；".join(f"[{m}] {v}" for m, v in sorted(srcs.items())) + "\n"]
    md += ["\n| # | 声明 s（节选） | c | " + " | ".join(j[2] for j in J.JUDGES) + " | 定案方式 | 阶段四结论 |", "|---|---|---|---|---|---|---|---|"]
    for r in out["rows"]:
        j = r["judge"]
        if not j:
            md.append(f"| {r['k']} | {cell(r['claim'], 60)} | [{r['marker']}] | — | — | — | 无书目，不判断 | — |")
            continue
        vs = {v["judge"]: (("、".join(v["parsed"]["types"]) + "：" + v["parsed"]["reason"]) if v["parsed"] else "解析失败") for v in j["votes"]}
        md.append(f"| {r['k']} | {cell(r['claim'], 60)} | [{r['marker']}] | {cell(vs.get(J.JUDGES[0][2]), 80)} | {cell(vs.get(J.JUDGES[1][2]), 80)} | "
                  f"{cell(vs.get(J.JUDGES[2][2], '未调用'), 80)} | {j['rule']} | {'、'.join(j['final'] or ['失败'])} |")

    # ---------------- 步骤 7：汇总
    md += ["\n## 步骤 7　引用实例最终标签与引文幻觉率\n", "| # | 标记 | 阶段三 | 阶段四 | 最终标签 |", "|---|---|---|---|---|"]
    for r in out["rows"]:
        md.append(f"| {r['k']} | [{r['marker']}] | {r['stage3']} | {'、'.join(r['stage4'] or ['—'])} | {'、'.join(r['labels'])} |")
    L = out["by_layer"]
    md += [f"\n**引用实例 {out['n_instances']} 个，存在幻觉 {out['n_hallucinated']} 个，CHR = {out['CHR']:.1%}**\n",
           f"按层分解（同一实例可属多层）：结构对齐 {L['结构对齐']}，书目元数据 {L['书目元数据']}，语义归因 {L['语义归因']}；"
           f"幽灵参考文献 {len(out['ghost_refs'])} 条（单独报告，不计入分母）；原文证据不足、无法判定的实例 {out['n_undetermined']} 个（不计为幻觉）。\n"]
    name = f"全流程示例_{a.model}"
    (OUT / f"{name}.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / f"{name}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("[7] CHR", out["CHR"], L, "\nsaved", OUT / f"{name}.md")


if __name__ == "__main__":
    main()
