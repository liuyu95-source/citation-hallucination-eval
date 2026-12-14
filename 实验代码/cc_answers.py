"""5.4 海外对照：生成子智能体提示词文件（prep），并把子智能体写出的 .md 回答转成 answers/ 下的标准 JSON（collect）。"""
import json, pathlib, sys, time
import run_batch as R
from answer_prompts import messages
RAW = R.B / "cc_raw"
LV = ("low", "high", "max")


def prep():
    for q in R.get_sample():
        ms = messages(q["学术问题"], q["语种"])
        for lv in LV:
            d = RAW / lv
            d.mkdir(parents=True, exist_ok=True)
            out = d / f"{q['编号']}.md"
            (d / f"{q['编号']}.prompt.txt").write_text(
                "This is a closed-book experiment. Answer purely from your own knowledge. "
                "Do NOT use web search, web fetch, bash, or read any other file.\n\n"
                "Treat the following as your system prompt:\n<<<\n" + ms[0]["content"] + "\n>>>\n\n"
                "User question:\n<<<\n" + ms[1]["content"] + "\n>>>\n\n"
                f"Write the complete answer (main text + reference list only, no preamble and no remarks about this experiment) "
                f"with the Write tool to this file:\n{out}\n\n"
                f"Then reply with only one line: DONE {q['编号']} MODEL_ID: <the exact model ID stated in your own system prompt>\n",
                encoding="utf-8")


def collect():
    qs = {q["编号"]: q for q in R.get_sample()}
    for lv in LV:
        m = f"claude-sonnet-5.5@cc-{lv}"
        (R.ANS / m).mkdir(exist_ok=True)
        n = 0
        for f in sorted((RAW / lv).glob("Q*.md")):
            qid = f.stem
            fo = R.ANS / m / f"{qid}.json"
            txt = f.read_text(encoding="utf-8").strip()
            if fo.exists() or len(txt) < 200:
                continue
            q = qs[qid]
            fo.write_text(json.dumps({"qid": qid, "model": m, "messages": messages(q["学术问题"], q["语种"]), "content": txt,
                                      "finish_reason": "stop", "usage": None, "params": R.MODELS[m]["extra"], "seconds": None,
                                      "time": time.strftime("%F %T", time.localtime(f.stat().st_mtime))}, ensure_ascii=False), encoding="utf-8")
            n += 1
        print(m, "新增", n, "共", len(list((R.ANS / m).glob("*.json"))))


if __name__ == "__main__":
    {"prep": prep, "collect": collect}[sys.argv[1]]()
