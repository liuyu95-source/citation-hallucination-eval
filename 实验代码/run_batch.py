"""批量实验：抽样 → 被测模型回答 → 阶段一~三核验 → 阶段四判断 → 汇总。
每个阶段单独运行、结果落盘、可断点续跑（已有文件即跳过）。

用法（在 实验代码/ 下）：
  python run_batch.py sample                              生成并固定抽样（每层 2 题，共 48 题）
  python run_batch.py answer  [--models a,b] [--limit N] [--qids Q001,Q002] [--workers 6]
  python run_batch.py verify  [同上]                      阶段一~三（检索受限速，默认 3 并发）
  python run_batch.py judge   [同上]                      阶段四（评判组见 judge_citations.py，同厂自动换替补）
  python run_batch.py all     [同上]                      依次跑完以上三个阶段
  python run_batch.py summary                             汇总为 Excel
  python run_batch.py status                              查看各模型各阶段完成进度
"""
import argparse
import json
import pathlib
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import warnings

import requests

warnings.filterwarnings("ignore")

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import verify_citations as V  # noqa: E402
import judge_citations as J  # noqa: E402
from answer_prompts import messages  # noqa: E402

config = V.config
DATA = HERE.parent / "实验数据"
QXLSX = DATA / "queries" / "学术问题_120题_v3.xlsx"
SAMPLE = DATA / "queries" / "抽样_48题.json"
B = DATA / "batch"
ANS, VER, JUD = B / "answers", B / "verify", B / "judge"
for d in (ANS, VER, JUD):
    d.mkdir(parents=True, exist_ok=True)
ERRLOG = B / "errors.jsonl"

# 题库 v3 里人工看过后标记有问题的题（指代不清 / 口吻过于正式），抽样时排除
EXCLUDE_QIDS = {"Q026", "Q071"}
PER_STRATUM = 2

BAI = config.ENDPOINTS["bai"] + "/chat/completions"
DSK = "https://api.deepseek.com/chat/completions"
QWN = config.ENDPOINTS["qwen"] + "/chat/completions"
ZHP = config.ENDPOINTS["zhipu"] + "/chat/completions"
KMI = config.ENDPOINTS["kimi"] + "/chat/completions"
MMX = config.ENDPOINTS["minimax"] + "/chat/completions"
# 名称 → 厂商（决定评判是否换替补）、密钥名、接口、模型 ID、系列
# 思考强度统一取最低档 low（2026-12-13 用户决定）；Qwen3.8-Flash 无档位，保持思考开启、预算 2048
LOW = {"reasoning_effort": "low"}
MODELS = {
    # 海外：经 B.AI
    "gpt-6.2-astra":     dict(vendor="openai",    key="bai",      url=BAI, id="gpt-6.2-astra",     family="GPT",      extra=LOW),
    "gpt-6.2-sol":       dict(vendor="openai",    key="bai",      url=BAI, id="gpt-6.2-sol",       family="GPT",      extra=LOW),
    "gpt-6.3-astra":     dict(vendor="openai",    key="bai",      url=BAI, id="gpt-6.3-astra",     family="GPT",      extra=LOW),
    "claude-opus-5.5":   dict(vendor="anthropic", key="bai",      url=BAI, id="claude-opus-5.5",   family="Claude",   extra=LOW),
    "claude-sonnet-5.5": dict(vendor="anthropic", key="bai",      url=BAI, id="claude-sonnet-5.5", family="Claude",   extra=LOW),
    "claude-haiku-5.5":  dict(vendor="anthropic", key="bai",      url=BAI, id="claude-haiku-5.5",  family="Claude",   extra=LOW),
    "gemini-4-carbon":   dict(vendor="google",    key="bai",      url=BAI, id="gemini-4-carbon",   family="Gemini",   extra=LOW),
    "gemini-4-neon":     dict(vendor="google",    key="bai",      url=BAI, id="gemini-4-neon",     family="Gemini",   extra=LOW),
    # 国产：各厂官方接口
    "deepseek-v4-pro":   dict(vendor="deepseek",  key="deepseek", url=DSK, id="deepseek-v4-pro",   family="DeepSeek", extra={**LOW, "thinking": {"type": "enabled"}}),
    "deepseek-flash":    dict(vendor="deepseek",  key="deepseek", url=DSK, id="deepseek-flash",    family="DeepSeek", extra={**LOW, "thinking": {"type": "enabled"}}),
    "qwen4-max":         dict(vendor="qwen",      key="qwen",     url=QWN, id="qwen4-max",         family="Qwen",     extra={**LOW, "enable_thinking": True}),
    "qwen3.8-flash":     dict(vendor="qwen",      key="qwen",     url=QWN, id="qwen3.8-flash",     family="Qwen",     extra={"enable_thinking": True, "thinking_budget": 2048}),
    "glm-5.4":           dict(vendor="zhipu",     key="zhipu",    url=ZHP, id="glm-5.4",           family="GLM",      extra=LOW),
    "glm-5.3-flash":     dict(vendor="zhipu",     key="zhipu",    url=ZHP, id="glm-5.3-flash",     family="GLM",      extra=LOW),
    "kimi-k3.1-pro":     dict(vendor="kimi",      key="kimi",     url=KMI, id="kimi-k3.1-pro",     family="Kimi",     extra=LOW),
    "minimax-m4":        dict(vendor="minimax",   key="minimax",  url=MMX, id="MiniMax-M4",        family="MiniMax",  extra=LOW),
}
# 5.4 思考强度对比：国产 DeepSeek-V4-Pro、海外 GPT-6.3 Astra 各加 high、max 两档（low 档即上面的主实验结果）
for _base in ("deepseek-v4-pro", "gpt-6.3-astra"):
    for _lv in ("high", "max"):
        MODELS[f"{_base}@{_lv}"] = {**MODELS[_base], "extra": {**MODELS[_base]["extra"], "reasoning_effort": _lv}}
# B.AI 无法充值后，海外对照改为经 Claude Code 子智能体调用 Claude Sonnet 5.5（三档都经同一通道，作答由 cc_answers.py 落盘）
for _lv in ("low", "high", "max"):
    MODELS[f"claude-sonnet-5.5@cc-{_lv}"] = dict(vendor="anthropic", key="cc", url=None, id="claude-sonnet-5-5", family="Claude",
                                                 extra={"reasoning_effort": _lv, "channel": "Claude Code 子智能体"})
MAIN16 = [k for k in MODELS if "@" not in k]
# 同一接口的并发上限，避免触发限流
_SEM = {"bai": threading.Semaphore(14), "deepseek": threading.Semaphore(8), "qwen": threading.Semaphore(6),
        "zhipu": threading.Semaphore(6), "kimi": threading.Semaphore(1), "minimax": threading.Semaphore(6)}
_elock = threading.Lock()


def log_err(stage, model, qid, err):
    with _elock:
        with open(ERRLOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.strftime("%F %T"), "stage": stage, "model": model, "qid": qid,
                                "error": str(err)[:500]}, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ 抽样
def load_questions():
    import openpyxl
    ws = openpyxl.load_workbook(QXLSX).active
    rows = list(ws.iter_rows(values_only=True))
    head = rows[0]
    return [dict(zip(head, r)) for r in rows[1:] if r[0]]


def get_sample():
    qs = {q["编号"]: q for q in load_questions()}
    if SAMPLE.exists():
        ids = json.loads(SAMPLE.read_text(encoding="utf-8"))["qids"]
    else:
        rnd = random.Random("sample48|v3")
        by = {}
        for q in qs.values():
            if q["编号"] not in EXCLUDE_QIDS:
                by.setdefault(q["分层单元"], []).append(q["编号"])
        ids = []
        for u in sorted(by):
            ids += sorted(rnd.sample(sorted(by[u]), PER_STRATUM))
        SAMPLE.write_text(json.dumps({"seed": "sample48|v3", "per_stratum": PER_STRATUM, "excluded": sorted(EXCLUDE_QIDS),
                                      "qids": ids}, ensure_ascii=False, indent=1), encoding="utf-8")
    return [qs[i] for i in ids]


# ------------------------------------------------------------------ 阶段：回答
def ask(model, q):
    m = MODELS[model]
    msgs = messages(q["学术问题"], q["语种"])
    err = None
    for attempt in range(6):
        t0 = time.time()
        try:
            with _SEM[m["key"]]:
                r = requests.post(m["url"], headers={"Authorization": "Bearer " + config.KEYS[m["key"]]},
                                  json={"model": m["id"], "messages": msgs, **m.get("extra", {})}, timeout=1800)
            if r.status_code == 200:
                j = r.json()
                ch = j["choices"][0]
                content = ch["message"].get("content") or ""
                if len(content) > 200:
                    return {"qid": q["编号"], "model": model, "messages": msgs, "content": content,
                            "finish_reason": ch.get("finish_reason"), "usage": j.get("usage"), "params": m.get("extra", {}),
                            "seconds": round(time.time() - t0, 1), "time": time.strftime("%F %T")}
                err = f"回答过短或为空（{len(content)} 字，finish={ch.get('finish_reason')}）"
            else:
                err = f"HTTP {r.status_code}: {r.text[:200]}"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"
        time.sleep(20 + 20 * attempt if "429" in str(err) else 5 * 2 ** attempt)  # 限流时多等
    raise RuntimeError(err)


def do_answer(model, q):
    f = ANS / model / f"{q['编号']}.json"
    if f.exists():
        return "skip"
    f.parent.mkdir(exist_ok=True)
    f.write_text(json.dumps(ask(model, q), ensure_ascii=False), encoding="utf-8")
    return "done"


def do_verify(model, q):
    fa, fv = ANS / model / f"{q['编号']}.json", VER / model / f"{q['编号']}.json"
    if fv.exists() or not fa.exists():
        return "skip"
    fv.parent.mkdir(exist_ok=True)
    res = V.verify_answer(json.loads(fa.read_text(encoding="utf-8"))["content"], f"{q['编号']}|{model}")
    res["qid"], res["model"] = q["编号"], model
    fv.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return "done"


def do_judge(model, q):
    fv, fj = VER / model / f"{q['编号']}.json", JUD / model / f"{q['编号']}.json"
    if fj.exists() or not fv.exists():
        return "skip"
    fj.parent.mkdir(exist_ok=True)
    res = json.loads(fv.read_text(encoding="utf-8"))
    out = J.judge_answer(res, workers=12, judges=J.judges_for(MODELS[model]["vendor"]))
    out["qid"], out["model"] = q["编号"], model
    if out["failed_units"]:  # 有单元判断失败时不落盘，避免被静默记成“无幻觉”；重跑时已成功的调用走缓存
        raise RuntimeError(f"{len(out['failed_units'])} 个核验单元判断失败（单元 {out['failed_units']}），未保存，重跑即可补齐")
    fj.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return "done"


STAGES = {"answer": (do_answer, 32), "verify": (do_verify, 6), "judge": (do_judge, 10)}


def run_stage(stage, models, qs, workers=None):
    fn, w = STAGES[stage]
    tasks = [(m, q) for q in qs for m in models]  # 按题交错，各厂商均匀受压
    n_ok = n_skip = n_fail = 0
    t0 = time.time()
    with ThreadPoolExecutor(workers or w) as pool:
        fut = {pool.submit(fn, m, q): (m, q) for m, q in tasks}
        for i, f in enumerate(as_completed(fut), 1):
            m, q = fut[f]
            try:
                r = f.result()
                n_skip += r == "skip"
                n_ok += r == "done"
                if r == "done":
                    print(f"[{stage}] {i}/{len(tasks)} {m} {q['编号']} ok  ({time.time()-t0:.0f}s)", flush=True)
            except Exception as e:  # noqa: BLE001
                n_fail += 1
                log_err(stage, m, q["编号"], e)
                print(f"[{stage}] {i}/{len(tasks)} {m} {q['编号']} FAIL {str(e)[:100]}", flush=True)
    print(f"== {stage}：完成 {n_ok}，已有跳过 {n_skip}，失败 {n_fail}（失败详情见 {ERRLOG.name}），用时 {time.time()-t0:.0f}s", flush=True)


# ------------------------------------------------------------------ 进度
def status(models, qs):
    print(f"抽样 {len(qs)} 题；被测模型 {len(models)} 个\n")
    print(f"{'模型':<18}{'回答':>8}{'核验':>8}{'判断':>8}")
    for m in models:
        c = [sum((d / m / f"{q['编号']}.json").exists() for q in qs) for d in (ANS, VER, JUD)]
        print(f"{m:<18}" + "".join(f"{x:>6}/{len(qs)}" for x in c))


# ------------------------------------------------------------------ 汇总
def summary(models, qs):
    import numpy as np
    import pandas as pd
    from openpyxl.styles import Font
    meta = {q["编号"]: q for q in qs}
    inst, per = [], []
    for m in models:
        for q in qs:
            fj, fa = JUD / m / f"{q['编号']}.json", ANS / m / f"{q['编号']}.json"
            if not fj.exists():
                continue
            o = json.loads(fj.read_text(encoding="utf-8"))
            u = (json.loads(fa.read_text(encoding="utf-8")).get("usage") or {}) if fa.exists() else {}
            qm = meta[q["编号"]]
            per.append({"模型": m, "系列": MODELS[m]["family"], "编号": q["编号"], "语种": qm["语种"], "热度": qm["主题热度"],
                        "学科": qm["学科领域"], "书目数": o.get("n_refs"), "引用实例数": o["n_instances"],
                        "幻觉实例数": o["n_hallucinated"], "CHR": o["CHR"], "无法判定数": o.get("n_undetermined", 0),
                        "幽灵参考文献数": len(o["ghost_refs"]), "结构对齐": o["by_layer"]["结构对齐"],
                        "书目元数据": o["by_layer"]["书目元数据"], "语义归因": o["by_layer"]["语义归因"],
                        "输出tokens": u.get("completion_tokens"), "评判组": "、".join(o.get("judges", []))})
            for r in o["rows"]:
                lab = r["labels"]
                inst.append({"模型": m, "编号": q["编号"], "语种": qm["语种"], "热度": qm["主题热度"], "学科": qm["学科领域"],
                             "标记": r["marker"], "声明": r["claim"], "阶段三": r["stage3"],
                             "阶段四": "、".join(r["stage4"]) if r.get("stage4") else "",
                             "最终标签": "、".join(lab), "是否幻觉": r["hallucinated"],
                             "判定方式": (r.get("judge") or {}).get("rule", ""),
                             "摘要来源": (r.get("judge") or {}).get("abstract_source", "")})
    if not per:
        print("还没有完成判断的结果。")
        return
    P, I = pd.DataFrame(per), pd.DataFrame(inst)
    I["类型"] = I["最终标签"].map(lambda s: s)
    rng = np.random.default_rng(2026)

    def agg(g):
        n, h = g["引用实例数"].sum(), g["幻觉实例数"].sum()
        bs = []
        a, b = g["引用实例数"].to_numpy(), g["幻觉实例数"].to_numpy()
        for _ in range(2000):
            ix = rng.integers(0, len(g), len(g))
            bs.append(b[ix].sum() / max(a[ix].sum(), 1))
        return pd.Series({"回答数": len(g), "引用实例数": n, "幻觉实例数": h, "CHR": round(h / n, 4) if n else None,
                          "CHR_95%CI下": round(float(np.percentile(bs, 2.5)), 4), "CHR_95%CI上": round(float(np.percentile(bs, 97.5)), 4),
                          "平均书目数": round(g["书目数"].mean(), 2), "每答幽灵参考文献": round(g["幽灵参考文献数"].mean(), 2),
                          "结构对齐率": round(g["结构对齐"].sum() / n, 4) if n else None,
                          "书目元数据率": round(g["书目元数据"].sum() / n, 4) if n else None,
                          "语义归因率": round(g["语义归因"].sum() / n, 4) if n else None,
                          "无法判定数": g["无法判定数"].sum()})
    tot = P.groupby("模型").apply(agg).reset_index().sort_values("CHR", ascending=False)

    def count(pat):
        return I["最终标签"].str.contains(pat, regex=True).groupby(I["模型"]).sum()
    types = pd.DataFrame({t: count(t) for t in ["悬空引用", "指向错位", "文献虚构", "元数据错配", "主题偏离", "证据缺失", "语义冲突"]})
    types.insert(0, "引用实例数", I.groupby("模型").size())
    types = types.reset_index()
    cut = {k: P.groupby(["模型", k]).apply(lambda g: round(g["幻觉实例数"].sum() / g["引用实例数"].sum(), 4)).unstack().reset_index()
           for k in ("语种", "热度", "学科")}
    out = B / f"汇总_{time.strftime('%Y%m%d_%H%M')}.xlsx"
    with pd.ExcelWriter(out, engine="openpyxl") as w:
        tot.to_excel(w, sheet_name="总表_CHR", index=False)
        types.to_excel(w, sheet_name="幻觉类型计数", index=False)
        for k, v in cut.items():
            v.to_excel(w, sheet_name=f"CHR_按{k}", index=False)
        P.to_excel(w, sheet_name="逐回答", index=False)
        I.drop(columns=["类型"]).to_excel(w, sheet_name="逐引用实例", index=False)
        for ws in w.book.worksheets:
            for c in ws[1]:
                c.font = Font(bold=True)
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(col[0].value or "")) * 2 + 2, 10), 60)
            ws.freeze_panes = "A2"
    print(tot.to_string(index=False))
    print("\n已保存：", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "answer", "verify", "judge", "all", "summary", "status"])
    ap.add_argument("--models", default=",".join(MAIN16))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--qids", default="")
    ap.add_argument("--workers", type=int, default=0)
    a = ap.parse_args()
    qs = get_sample()
    if a.qids:
        want = a.qids.split(",")
        qs = [q for q in qs if q["编号"] in want]
    if a.limit:
        qs = qs[:a.limit]
    models = a.models.split(",")
    bad = [m for m in models if m not in MODELS]
    if bad:
        sys.exit(f"未知模型：{bad}；可选：{list(MODELS)}")
    if a.cmd == "sample":
        from collections import Counter
        print(f"抽样 {len(qs)} 题 → {SAMPLE}")
        print("按层计数：", dict(Counter(q["分层单元"] for q in qs)))
        for q in qs[:6]:
            print(" ", q["编号"], q["分层单元"], q["学术问题"][:50])
    elif a.cmd == "status":
        status(models, qs)
    elif a.cmd == "summary":
        summary(models, qs)
    else:
        for st in (["answer", "verify", "judge"] if a.cmd == "all" else [a.cmd]):
            run_stage(st, models, qs, a.workers or None)


if __name__ == "__main__":
    main()
