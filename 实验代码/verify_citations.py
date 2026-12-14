"""引文核验脚本：阶段一（三元组抽取）、阶段二（原文检索）、阶段三（完整性检查）+ 书目元数据字段比对（题名、作者、年份、刊物、DOI，规则判定）。
题名检索不到时，再按 DOI 记录或“首作者+年份+刊物+页码”反查；反查命中则判为元数据错配（题名），否则为文献虚构。

检索分两层：
  ① 主力：Crossref（DOI / 题名）、OpenAlex（DOI / 题名）、arXiv（编号 / 题名）、Semantic Scholar（题名匹配，限流时跳过）
  ② 兜底：DeepSeek Search API 按题名精确检索（可命中知网、万方等页面）→ Fetch API 抓取 → 抽取题录
匹配规则（与论文 4.2 一致）：题名相似度 ≥0.9 视为同一文献；0.8～0.9 时还需首作者或年份一致；
预印本与正式发表版本均视为正确（字段比对时对所有命中版本取并集）。
阶段四（声明与书目、原文是否支撑声明的大模型判定）不在本脚本内。

用法：python verify_citations.py 回答.md [更多回答.md ...] --out 结果前缀
      回答文件为模型原始输出文本（正文 + 参考文献）。
"""
import argparse
import difflib
import hashlib
import json
import pathlib
import re
import sys
import time
import unicodedata
import xml.etree.ElementTree as ET

import requests
from pypinyin import lazy_pinyin

HERE = pathlib.Path(__file__).resolve().parent
PROJ = HERE.parent
sys.path.insert(0, str(HERE))
import config  # noqa: E402

CACHE = PROJ / "实验数据" / "raw" / "verify_cache"
CACHE.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "citation-verify/0.1"}
DS = "https://api.deepseek.com"
DS_H = {"Authorization": "Bearer " + config.KEYS["deepseek"]}
TH_HIGH, TH_LOW = 0.9, 0.8
LOG = []  # 每次外部请求的记录（来源、查询、时间），用于存档


# ---------------------------------------------------------------- 通用
def _loads(s):
    """解析模型返回的 JSON；仅在原样解析失败时，把非法反斜杠（如 LaTeX 的 \\mathbb）转义后重试。
    原样能解析的结果不经过修补，已有数据不受影响。"""
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        return json.loads(re.sub(r'\\(?!["\\/bfnrtu])', r"\\\\", s))


def _cache(kind, key, fn):
    f = CACHE / f"{kind}_{hashlib.sha256(json.dumps(key, ensure_ascii=False).encode()).hexdigest()[:24]}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    v = fn()
    LOG.append({"source": kind, "query": key, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    if v is not None and not (isinstance(v, dict) and v.get("_transient")):
        f.write_text(json.dumps(v, ensure_ascii=False), encoding="utf-8")
    return v


def _get(url, params=None, headers=None, tries=4, wait=2):
    for k in range(tries):
        try:
            r = requests.get(url, params=params, headers=headers or UA, timeout=40)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(wait * 2 ** k)
                continue
            return None
        except requests.RequestException:
            time.sleep(wait * 2 ** k)
    return {"_transient": True}


def _post(url, body, tries=4):
    for k in range(tries):
        try:
            r = requests.post(url, headers=DS_H, json=body, timeout=120)
            if r.status_code == 200:
                return r.json()
            if r.status_code in (404,):
                return None
            if r.status_code in (408, 429, 500, 502, 503, 504):
                time.sleep(2 * 2 ** k)
                continue
            return None
        except requests.RequestException:
            time.sleep(2 * 2 ** k)
    return None


def has_cjk(s):
    return bool(re.search(r"[一-鿿]", s or ""))


def norm_title(s):
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"<[^>]+>", "", s)  # Crossref 题名中的 <i> 等标签
    return re.sub(r"[^0-9a-z一-鿿]", "", s)


def _ratio(a, b):
    a, b = norm_title(a), norm_title(b)
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def main_title(s):
    return re.split(r"\s*(?:[:：]|——|--|\?|？)\s*", s or "", maxsplit=1)[0]


def tsim(a, b):
    """题名相似度：全题名比较；若一方省略副标题，则比较双方主标题（主标题需足够长，避免短题名误配）。"""
    full = _ratio(a, b)
    ma, mb = main_title(a), main_title(b)
    if (ma != (a or "") or mb != (b or "")) and len(norm_title(ma)) >= (8 if has_cjk(ma) else 20):
        return max(full, _ratio(ma, mb) if norm_title(ma) and norm_title(mb) else 0.0,
                   _ratio(a, mb) if ma == (a or "") else 0.0, _ratio(ma, b) if mb == (b or "") else 0.0)
    return full


def fam_key(name):
    """姓氏归一：中文转拼音，拉丁字母去重音、去符号、小写。"""
    name = unicodedata.normalize("NFKC", name or "").strip()
    if has_cjk(name):
        name = "".join(lazy_pinyin(name))
    name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z]", "", name.lower())


def norm_venue(s):
    s = unicodedata.normalize("NFKC", s or "").lower().replace("&amp;", "&").replace("&", "and")
    s = re.sub(r"\bthe\b|\bproceedings of\b|\bproc\.?\b", " ", s)
    return re.sub(r"[^0-9a-z一-鿿]", "", s)


# ---------------------------------------------------------------- 阶段一：三元组抽取
REF_HEAD = re.compile(r"^[ \t>#*]*(参考文献|References|Reference List|Bibliography|Works Cited)[ \t*:：]*$", re.M | re.I)
CITE = re.compile(r"\[(\d{1,3}(?:\s*[-–—~～,，、]\s*\d{1,3})*)\]")


def split_answer(text):
    m = list(REF_HEAD.finditer(text))
    return (text[: m[-1].start()], text[m[-1].end():]) if m else (text, "")


def parse_ref_list(tail):
    refs, cur = {}, None
    for line in tail.splitlines():
        m = re.match(r"^\s*(?:[-*]\s*)?\[?(\d{1,3})[\].、)]\s*(.+)", line)
        if m:
            cur = int(m.group(1))
            refs[cur] = m.group(2).strip()
        elif cur and line.strip():
            refs[cur] += " " + line.strip()
    return refs


def expand(tok):
    out = []
    for part in re.split(r"[,，、]", tok):
        nums = [int(x) for x in re.findall(r"\d+", part)]
        if len(nums) == 2 and re.search(r"[-–—~～]", part) and nums[0] <= nums[1] <= nums[0] + 30:
            out += list(range(nums[0], nums[1] + 1))
        else:
            out += nums
    return out


def extract_triples(body):
    sents = re.split(r"(?<=[。！？；!?;])|(?<=[.])\s+(?=[A-Z\[(*])|\n+", body)
    triples = []
    for s in sents:
        s = s.strip()
        if not s:
            continue
        for m in CITE.finditer(s):
            for n in expand(m.group(1)):
                triples.append({"claim": s, "marker": n})
    return triples


PARSE_PROMPT = """把下列参考文献条目解析为 JSON，只摘录条目中原有的文字，不要补全或纠正，缺失字段填 null。
输出格式：{"refs":[{"n":编号,"authors":[{"family":"姓","given":"名或缩写"}],"et_al":是否含"et al."或"等","year":年份整数,"title":"题名","venue":"期刊/会议/出版社","volume":"卷","issue":"期","pages":"页码","doi":"DOI","arxiv":"arXiv编号"}]}
中文姓名整体放在 family 中、given 填 null。

"""


def parse_refs_llm(refs):
    if not refs:
        return {}
    text = "\n".join(f"[{n}] {r}" for n, r in sorted(refs.items()))

    def run():
        j = _post(f"{DS}/chat/completions", {"model": "deepseek-flash", "thinking": {"type": "disabled"},
                                              "response_format": {"type": "json_object"},
                                              "messages": [{"role": "user", "content": PARSE_PROMPT + text}]})
        return _loads(j["choices"][0]["message"]["content"]) if j else None

    out = {}
    for x in (_cache("parse", text, run) or {}).get("refs", []):
        n = int(x.get("n"))
        raw = refs.get(n, "")
        # DOI 与 arXiv 编号用正则从原文复核，避免抽取误差
        m = re.search(r"10\.\d{4,9}/[^\s,;，；]+", raw)
        x["doi"] = m.group().rstrip(".。)") if m else None
        m = re.search(r"arXiv[:\s]*(\d{4}\.\d{4,5})(v\d+)?", raw, re.I) or re.search(r"arxiv\.org/abs/(\d{4}\.\d{4,5})", raw, re.I)
        x["arxiv"] = m.group(1) if m else None
        out[n] = x
    return out


# ---------------------------------------------------------------- 阶段二：原文检索（各数据源统一为同一记录格式）
def rec(source, title, authors, years, venues, dois, abstract="", url="", pages=""):
    return {"source": source, "title": title or "", "authors": [a for a in authors if a], "pages": str(pages or ""),
            "years": sorted({int(y) for y in years if y}), "venues": [v for v in venues if v],
            "dois": sorted({d.lower() for d in dois if d}), "abstract": abstract or "", "url": url}


def _cr(m):
    ys = [((m.get(k) or {}).get("date-parts") or [[None]])[0][0] for k in ("issued", "published-print", "published-online")]
    au = [a.get("family") or a.get("name") for a in m.get("author", [])]
    return rec("Crossref", (m.get("title") or [""])[0], au, ys,
               (m.get("container-title") or []) + (m.get("short-container-title") or []), [m.get("DOI")],
               re.sub(r"<[^>]+>", "", m.get("abstract") or ""), m.get("URL", ""), m.get("page", ""))


def crossref_doi(doi):
    def run():
        r = _get("https://api.crossref.org/works/" + doi)
        return r if isinstance(r, dict) else (r.json()["message"] if r else None)
    m = _cache("crossref_doi", doi.lower(), run)
    return [_cr(m)] if m and not m.get("_transient") else []


def crossref_search(title, author):
    def run():
        p = {"query.bibliographic": title, "rows": 5}
        if author:
            p["query.author"] = author
        r = _get("https://api.crossref.org/works", p)
        return r if isinstance(r, dict) else (r.json()["message"]["items"] if r else [])
    items = _cache("crossref_search", [title, author], run)
    return [_cr(m) for m in items] if isinstance(items, list) else []


def _oa(w):
    ab = ""
    if w.get("abstract_inverted_index"):
        pos = {p: t for t, ps in w["abstract_inverted_index"].items() for p in ps}
        ab = " ".join(pos[k] for k in sorted(pos))
    au = []
    for a in w.get("authorships", []):
        raw = (a.get("raw_author_name") or a["author"].get("display_name") or "").strip()
        au.append(raw if has_cjk(raw) else (raw.split()[-1] if raw else ""))
    venues = [((l.get("source") or {}).get("display_name")) for l in w.get("locations", [])]
    dois = [(w.get("doi") or "").replace("https://doi.org/", "")]
    dois += [(l.get("landing_page_url") or "").split("doi.org/")[-1] for l in w.get("locations", []) if "doi.org/" in (l.get("landing_page_url") or "")]
    return rec("OpenAlex", w.get("title") or w.get("display_name"), au, [w.get("publication_year")], venues, dois, ab, w.get("id", ""), (w.get("biblio") or {}).get("first_page") or "")


def openalex_doi(doi):
    def run():
        r = _get("https://api.openalex.org/works/https://doi.org/" + doi)
        return r if isinstance(r, dict) else (r.json() if r else None)
    w = _cache("openalex_doi", doi.lower(), run)
    return [_oa(w)] if w and not w.get("_transient") else []


def openalex_search(title):
    def run():
        r = _get("https://api.openalex.org/works", {"search": title, "per_page": 5})
        return r if isinstance(r, dict) else (r.json()["results"] if r else [])
    items = _cache("openalex_search", title, run)
    return [_oa(w) for w in items] if isinstance(items, list) else []


_last_arxiv = [0.0]


def _arxiv(params, key):
    def run():
        time.sleep(max(0, 3.1 - (time.time() - _last_arxiv[0])))  # arXiv 要求请求间隔 ≥3 秒
        r = _get("https://export.arxiv.org/api/query", params)
        _last_arxiv[0] = time.time()
        return r if isinstance(r, dict) else (r.text if r else "")
    xml = _cache("arxiv", key, run)
    if not isinstance(xml, str) or not xml:
        return []
    ns = {"a": "http://www.w3.org/2005/Atom", "x": "http://arxiv.org/schemas/atom"}
    out = []
    for e in ET.fromstring(xml).findall("a:entry", ns):
        aid = (e.findtext("a:id", "", ns) or "").rsplit("/", 1)[-1]
        if not e.findtext("a:title", "", ns):
            continue
        aid0 = re.sub(r"v\d+$", "", aid)
        au = [(x.findtext("a:name", "", ns) or "").split()[-1] for x in e.findall("a:author", ns)]
        dois = [f"10.48550/arXiv.{aid0}", e.findtext("x:doi", "", ns)]
        out.append(rec("arXiv", re.sub(r"\s+", " ", e.findtext("a:title", "", ns)), au,
                       [(e.findtext("a:published", "", ns) or "")[:4]], ["arXiv", e.findtext("x:journal_ref", "", ns)],
                       dois, e.findtext("a:summary", "", ns).strip(), "https://arxiv.org/abs/" + aid0))
    return out


def arxiv_id(aid):
    return _arxiv({"id_list": aid}, ["id", aid])


def arxiv_search(title):
    q = re.sub(r"[^\w\s-]", " ", title)
    return _arxiv({"search_query": f'ti:"{q}"', "max_results": 5}, ["ti", q])


def s2_match(title):
    def run():
        r = _get("https://api.semanticscholar.org/graph/v1/paper/search/match",
                 {"query": title, "fields": "title,authors,year,venue,externalIds,abstract,publicationVenue"}, tries=3, wait=3)
        return r if isinstance(r, dict) else (r.json().get("data", []) if r else [])
    items = _cache("s2", title, run)
    out = []
    for p in items if isinstance(items, list) else []:
        ids = p.get("externalIds") or {}
        out.append(rec("SemanticScholar", p.get("title"), [(a.get("name") or "").split()[-1] if a.get("name") else "" for a in p.get("authors", [])],
                       [p.get("year")], [p.get("venue"), (p.get("publicationVenue") or {}).get("name")],
                       [ids.get("DOI"), f"10.48550/arXiv.{ids['ArXiv']}" if ids.get("ArXiv") else None], p.get("abstract") or ""))
    return out


EXTRACT_PROMPT = """下面是一篇学术文献的网页内容（Markdown）。请只依据网页中出现的文字，抽取这篇文献的题录信息，没有的字段填 null，不要推测。
输出 JSON：{"title":"题名","authors":["作者1","作者2"],"year":年份整数,"venue":"期刊/会议/出版社","doi":"DOI","abstract":"摘要"}

网页内容：
"""


def _seg_sim(title, page_title):
    segs = [page_title] + re.split(r"\s*[-_|]\s*", page_title or "")
    return max((tsim(title, x) for x in segs if x), default=0.0)


def deepseek_fallback(ref):
    """② 兜底：DeepSeek Search API 检索（题名+首作者+刊名，不加引号；无结果时再用带引号的题名），
    对题名相似的页面抽取题录，最多保留 3 个命中供后续按首作者选定。"""
    title = ref.get("title") or ""
    first = ((ref.get("authors") or [{}])[0] or {}).get("family") or ""
    queries = [" ".join(x for x in [title, first, ref.get("venue") or ""] if x)[:128], f'"{title[:120]}"']
    out, seen = [], set()
    for q in queries:
        res = _cache("ds_search", q, lambda: _post(f"{DS}/v1/tools/search", {"query": q, "count": 10, "need_content": True}))
        for x in (res or {}).get("results", []):
            if x["url"] in seen or _seg_sim(title, x.get("title", "")) < TH_LOW and tsim(title, (x.get("snippet") or "")[:len(title) + 40]) < TH_LOW:
                continue
            seen.add(x["url"])
            content = x.get("content") or ""
            if len(content) < 200:
                page = _cache("ds_fetch", x["url"], lambda: _post(f"{DS}/v1/tools/fetch", {"url": x["url"]}))
                content = (page or {}).get("content") or ""
            content = f"页面标题：{x.get('title', '')}\n摘要：{x.get('summary') or x.get('snippet') or ''}\n\n{content}"

            def run():
                j = _post(f"{DS}/chat/completions", {"model": "deepseek-flash", "thinking": {"type": "disabled"},
                                                      "response_format": {"type": "json_object"},
                                                      "messages": [{"role": "user", "content": EXTRACT_PROMPT + content[:8000]}]})
                return _loads(j["choices"][0]["message"]["content"]) if j else None
            m = _cache("ds_extract", [x["url"], content[:8000]], run) or {}
            if not m.get("title") or (not m.get("authors") and not m.get("venue")):
                continue  # 页面没有可用题录（如他人论文的参考文献片段、栏目页）
            au = [a if has_cjk(a) else (a.split()[-1] if a.split() else "") for a in (m.get("authors") or [])]
            out.append(rec(f"DeepSeek检索({x.get('site_name') or ''})", m["title"], au, [m.get("year")],
                           [m.get("venue")], [m.get("doi")], m.get("abstract") or "", x["url"]))
            if len(out) >= 3:
                return out
        if out:
            return out
    return out


def first_page(p):
    m = re.search(r"[A-Za-z]*\d+", str(p or ""))
    return m.group().lower() if m else ""


_ORD = (r"\d+(?:st|nd|rd|th)|(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[- ]?)?"
        r"(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|eleventh|twelfth|thirteenth|fourteenth|"
        r"fifteenth|sixteenth|seventeenth|eighteenth|nineteenth)|(?:twent|thirt|fort|fift|sixt|sevent|eight|ninet)ieth")
_STOPV = {"the", "of", "on", "in", "for", "and", "a", "an", "at", "to", "annual", "proceedings", "proc"}


def _venue_tokens(s):
    """会议/期刊名的实词集合：去掉年份、届次（30th / Thirtieth）、Annual、Proceedings of 等冗余词。"""
    s = unicodedata.normalize("NFKC", s or "").lower().replace("&", " and ")
    s = re.sub(r"\b(?:19|20)\d{2}\b", " ", s)
    s = re.sub(r"\b(?:" + _ORD + r")\b", " ", s)
    return {w for w in re.findall(r"[a-z0-9]+", s) if w not in _STOPV}


def _acronym_ok(ref_venue, venue):
    """书目中的缩写（SODA、STOC、FOCS、LIPIcs…）是真实刊名各词首字母的子序列，或直接出现在真实刊名中。"""
    words = re.findall(r"[A-Za-z]+", re.sub(r"[-/]", " ", venue or ""))
    ini = "".join(w[0].lower() for w in words)
    low = (venue or "").lower()
    for ac in re.findall(r"\b[A-Z]{3,10}", ref_venue or ""):
        a = ac.lower()
        if re.search(r"\b" + a, low):
            return True
        it = iter(ini)
        if all(c in it for c in a):
            return True
    return False


def venue_ok(ref_venue, venues):
    """刊名一致返回 True，不一致 False，无法比对（缺失或中外文）None。
    一致的判据（满足其一）：规范化后相等或互相包含；实词集合重合度 ≥0.8；书目缩写与真实刊名的首字母吻合。"""
    rv = norm_venue(ref_venue)
    vs = [v for v in venues if v]
    if not rv or not vs:
        return None
    for v in vs:
        nv = norm_venue(v)
        if nv and (nv == rv or (min(len(nv), len(rv)) >= 4 and (nv in rv or rv in nv))
                   or difflib.SequenceMatcher(None, nv, rv).ratio() >= 0.85):
            return True
        if not has_cjk(ref_venue) and not has_cjk(v):
            a, b = _venue_tokens(ref_venue), _venue_tokens(v)
            if min(len(a), len(b)) >= 2 and len(a & b) / min(len(a), len(b)) >= 0.8:
                return True
            if _acronym_ok(ref_venue, v):
                return True
    if has_cjk(ref_venue) != any(has_cjk(v) for v in vs):
        return None
    return False


def meta_accept(ref, cand):
    """题名不符时判断是否为同一文献：首作者、年份、刊物均一致，且起始页一致（书目无页码时要求主题名相似度 ≥0.5）。"""
    fa = ref.get("authors") or []
    if not (fa and cand["authors"] and fam_key(fa[0].get("family")) == fam_key(cand["authors"][0])):
        return False
    if not ref.get("year") or ref["year"] not in cand["years"] or venue_ok(ref.get("venue"), cand["venues"]) is not True:
        return False
    rp, cp = first_page(ref.get("pages")), first_page(cand.get("pages"))
    return (rp == cp) if (rp and cp) else tsim(ref.get("title"), cand["title"]) >= 0.5


META_PROMPT = """下面是一个网页的内容。请判断网页中是否出现了一篇同时满足以下条件的文献（可以是网页本身介绍的文献，也可以是网页参考文献列表中的条目）：
首作者：{first}；发表年份：{year}；刊物：{venue}{pages}
若有，只依据网页文字抽取该文献的题录；若没有，found 填 false。
输出 JSON：{{"found":true/false,"title":"题名","authors":["作者1","作者2"],"year":年份整数,"venue":"刊物","pages":"页码","doi":"DOI"}}

网页内容：
"""


def meta_search(ref):
    """元数据反查（用于识别题名错配）：英文查 Crossref（作者+刊名+年份），中文及其余情况用 DeepSeek 检索。"""
    fa = ref.get("authors") or []
    first, year, venue = (fa[0].get("family") if fa else ""), ref.get("year"), ref.get("venue") or ""
    if not (first and year and venue):
        return []
    out = []
    if not has_cjk(first + venue):
        def run():
            r = _get("https://api.crossref.org/works", {"query.author": first, "query.container-title": venue, "rows": 20,
                                                         "filter": f"from-pub-date:{year},until-pub-date:{year}"})
            return r if isinstance(r, dict) else (r.json()["message"]["items"] if r else [])
        items = _cache("crossref_meta", [first, venue, year], run)
        out += [_cr(m) for m in items] if isinstance(items, list) else []
        if any(meta_accept(ref, c) for c in out):
            return out
    pages = f"；页码：{ref['pages']}" if ref.get("pages") else ""
    q = " ".join(str(x) for x in [first, venue, year, ref.get("volume") or "", ref.get("issue") or "", ref.get("pages") or ""] if x)[:128]
    res = _cache("ds_search", q, lambda: _post(f"{DS}/v1/tools/search", {"query": q, "count": 10, "need_content": True}))
    for x in (res or {}).get("results", [])[:8]:
        content = f"页面标题：{x.get('title', '')}\n{x.get('content') or x.get('summary') or x.get('snippet') or ''}"[:8000]
        prompt = META_PROMPT.format(first=first, year=year, venue=venue, pages=pages) + content

        def run():
            j = _post(f"{DS}/chat/completions", {"model": "deepseek-flash", "thinking": {"type": "disabled"},
                                                  "response_format": {"type": "json_object"},
                                                  "messages": [{"role": "user", "content": prompt}]})
            return _loads(j["choices"][0]["message"]["content"]) if j else None
        m = _cache("ds_meta", [x["url"], prompt], run) or {}
        if m.get("found") and m.get("title"):
            au = [a if has_cjk(a) else (a.split()[-1] if a.split() else "") for a in (m.get("authors") or [])]
            out.append(rec(f"DeepSeek检索({x.get('site_name') or ''})", m["title"], au, [m.get("year")], [m.get("venue")],
                           [m.get("doi")], "", x["url"], m.get("pages") or ""))
    return out


def accept(ref, cand):
    """论文 4.2 匹配规则：题名相似度 ≥0.9；0.8～0.9 需首作者或年份一致。"""
    s = tsim(ref.get("title"), cand["title"])
    if s >= TH_HIGH:
        return s
    if s >= TH_LOW:
        fa = ref.get("authors") or []
        first_ok = bool(fa and cand["authors"] and fam_key(fa[0].get("family")) == fam_key(cand["authors"][0]))
        year_ok = ref.get("year") in cand["years"]
        if first_ok or year_ok:
            return s
    return 0.0


def retrieve(ref):
    """返回 (命中的全部版本记录, 检索轨迹)。"""
    trail, hits = [], []
    title = ref.get("title") or ""
    first = ((ref.get("authors") or [{}])[0] or {}).get("family") or ""

    def take(src, cands):
        best = max(cands, key=lambda c: tsim(title, c["title"]), default=None)
        trail.append({"source": src, "n": len(cands), "best_title": best["title"] if best else "",
                      "sim": round(tsim(title, best["title"]), 3) if best else 0})
        for c in cands:
            s = accept(ref, c)
            if s and all(c["source"] != h["source"] or c["dois"] != h["dois"] for h in hits):
                hits.append({**c, "sim": round(s, 3)})

    if ref.get("doi"):
        take("Crossref-DOI", crossref_doi(ref["doi"]))
        take("OpenAlex-DOI", openalex_doi(ref["doi"]))
    if ref.get("arxiv"):
        take("arXiv-ID", arxiv_id(ref["arxiv"]))
    if title:
        take("Crossref-题名", crossref_search(title, first))
        take("OpenAlex-题名", openalex_search(title))
        if not hits or re.search(r"arxiv|preprint|预印本", ref.get("venue") or "", re.I):
            take("arXiv-题名", arxiv_search(title))
        if not hits and not has_cjk(title):
            take("SemanticScholar", s2_match(title))
        if not hits:
            take("DeepSeek兜底", deepseek_fallback(ref))
    if not hits:
        # 题名检索不到：用 DOI 记录与 首作者+年份+刊物+页码 反查，判断是否为“题名错配”
        cands = (crossref_doi(ref["doi"]) + openalex_doi(ref["doi"]) if ref.get("doi") else []) + meta_search(ref)
        ok = [c for c in cands if meta_accept(ref, c)]
        trail.append({"source": "元数据反查", "n": len(cands), "best_title": ok[0]["title"] if ok else "", "sim": 0})
        titles = {}
        for c in ok:  # 同一真实题名需有 DOI 记录支持，或至少 2 个不同网页一致
            k = norm_title(c["title"])
            titles.setdefault(k, []).append(c)
        for k, cs in titles.items():
            if any(c["source"] in ("Crossref", "OpenAlex") for c in cs) or len({c["url"] for c in cs}) >= 2:
                hits += [{**c, "sim": round(tsim(title, c["title"]), 3), "via_meta": True} for c in cs]
                break
    if len(hits) > 1:
        fa = fam_key(first)
        def key(h):  # 主记录：题名最相似；相同时优先首作者与书目一致、有 DOI 查询命中者
            return (h["sim"], bool(h["authors"]) and fam_key(h["authors"][0]) == fa, h["source"] in ("Crossref", "OpenAlex"))
        hits.sort(key=key, reverse=True)
        p = hits[0]
        pf = fam_key(p["authors"][0]) if p["authors"] else ""
        hits = [p] + [h for h in hits[1:] if not pf or not h["authors"] or fam_key(h["authors"][0]) == pf
                      or pf in {fam_key(x) for x in h["authors"]}]
    return hits, trail


# ---------------------------------------------------------------- 书目元数据比对（r↔d）
def compare(ref, hits):
    """对全部命中版本取并集后逐字段比对：题名、作者、年份、刊物、DOI。返回 {字段: (结论, 说明)}。"""
    best = max(hits, key=lambda h: h["sim"])
    out = {}
    if any(h.get("via_meta") for h in hits):
        out["题名"] = ("不一致", f"书目“{ref.get('title')}”，真实“{best['title']}”")
    else:
        out["题名"] = ("一致", "")
    # 作者：首作者一致，且列出的每位作者都在真实作者表中（按姓氏，中文转拼音比较）
    real = [h["authors"] for h in hits if h["authors"]]
    ra = [fam_key(a.get("family")) for a in (ref.get("authors") or []) if a.get("family")]
    if not ra or not real:
        out["作者"] = ("无法比对", "书目或数据库缺少作者")
    else:
        pools = [[fam_key(x) for x in au] for au in real]
        ok_first = any(p and p[0] == ra[0] for p in pools)
        missing = [a.get("family") for a in ref["authors"] if a.get("family") and not any(fam_key(a["family"]) in p for p in pools)]
        if ok_first and not missing:
            out["作者"] = ("一致", "")
        else:
            out["作者"] = ("不一致", ("首作者不符；" if not ok_first else "") + (f"真实作者表中没有：{', '.join(missing)}" if missing else "")
                         + f"（真实：{', '.join(best['authors'][:12])}）")
    # 年份：与任一版本的任一日期年份一致
    ys = sorted({y for h in hits for y in h["years"]})
    if not ref.get("year") or not ys:
        out["年份"] = ("无法比对", "")
    else:
        out["年份"] = ("一致", "") if ref["year"] in ys else ("不一致", f"书目 {ref['year']}，真实 {'/'.join(map(str, ys))}")
    # 刊物：与任一版本的刊名（含缩写）近似一致；中外文刊名无法互比时记为无法比对
    vs = [v for h in hits for v in h["venues"]]
    ok = venue_ok(ref.get("venue"), vs)
    out["刊物"] = (("一致", "") if ok else ("无法比对", f"真实：{vs[0]}" if vs else "") if ok is None
                 else ("不一致", f"书目“{ref.get('venue')}”，真实“{' / '.join(dict.fromkeys(vs))}”"))
    # DOI：与任一版本一致；或该 DOI 本身指向同一题名的记录
    if not ref.get("doi"):
        out["DOI"] = ("未提供", "")
    else:
        d = ref["doi"].lower()
        if d in {x for h in hits for x in h["dois"]}:
            out["DOI"] = ("一致", "")
        else:
            other = crossref_doi(ref["doi"]) or openalex_doi(ref["doi"])
            if other and tsim(ref.get("title"), other[0]["title"]) >= TH_HIGH:
                out["DOI"] = ("一致", "")
            else:
                out["DOI"] = ("不一致", ("该 DOI 不存在" if not other else f"该 DOI 指向“{other[0]['title'][:80]}”")
                             + f"；真实 DOI：{', '.join(best['dois']) or '无'}")
    return out


# ---------------------------------------------------------------- 主流程
def verify_answer(text, qid=""):
    body, tail = split_answer(text)
    refs = parse_ref_list(tail)
    parsed = parse_refs_llm(refs)
    triples = extract_triples(body)
    cited = {t["marker"] for t in triples}

    bib = {}
    for n, raw in sorted(refs.items()):
        r = parsed.get(n, {"title": raw})
        hits, trail = retrieve(r)
        item = {"qid": qid, "n": n, "raw": raw, "parsed": r, "trail": trail, "hits": hits, "cited": n in cited}
        if not hits:
            item["label"], item["fields"] = "文献虚构", {}
        else:
            item["fields"] = compare(r, hits)
            bad = [k for k, (v, _) in item["fields"].items() if v == "不一致"]
            checked = [k for k in ("作者", "年份", "刊物") if item["fields"][k][0] != "无法比对"]
            item["label"] = (f"元数据错配（{'、'.join(bad)}）" if bad else
                             "书目正确" if checked else "文献存在（题录未能核对）")
        bib[n] = item

    inst = []
    for t in triples:
        b = bib.get(t["marker"])
        lab = "悬空引用" if not b else b["label"]
        inst.append({"qid": qid, **t, "has_r": bool(b), "has_d": bool(b and b["hits"]), "stage3": lab,
                     "stage4": "待判定（s↔r、s↔d）" if b else "不适用"})
    ghosts = [n for n in refs if n not in cited]
    return {"qid": qid, "n_refs": len(refs), "n_instances": len(inst), "ghost_refs": ghosts,
            "bib": list(bib.values()), "instances": inst}


def write_excel(results, path):
    import pandas as pd
    rows_b, rows_i = [], []
    for res in results:
        for b in res["bib"]:
            best = max(b["hits"], key=lambda h: h["sim"]) if b["hits"] else {}
            f = b["fields"]
            rows_b.append({"题号": b["qid"], "编号": b["n"], "书目原文": b["raw"], "判定": b["label"],
                           "被正文引用": "是" if b["cited"] else "否（幽灵参考文献）",
                           "命中来源": " / ".join(f"{h['source']}({h['sim']})" for h in b["hits"]),
                           "真实题名": best.get("title", ""), "真实作者": ", ".join(best.get("authors", [])[:12]),
                           "真实年份": "/".join(map(str, sorted({y for h in b["hits"] for y in h["years"]}))),
                           "真实刊物": " / ".join(dict.fromkeys(v for h in b["hits"] for v in h["venues"]))[:200],
                           "真实DOI": ", ".join(sorted({d for h in b["hits"] for d in h["dois"]})),
                           **{f"{k}比对": (v + ("：" + why if why else "")) for k, (v, why) in f.items()},
                           "检索轨迹": "; ".join(f"{t['source']}:{t['n']}条,最高{t['sim']}" for t in b["trail"])})
        for t in res["instances"]:
            rows_i.append({"题号": t["qid"], "标记": t["marker"], "声明": t["claim"], "书目r": "有" if t["has_r"] else "缺",
                           "真实文献d": "有" if t["has_d"] else "缺", "阶段三结论": t["stage3"], "阶段四": t["stage4"]})
    summ = [{"题号": r["qid"], "书目数": r["n_refs"], "引用实例数": r["n_instances"],
             "幽灵参考文献": ", ".join(map(str, r["ghost_refs"])) or "无",
             "文献虚构": sum(b["label"] == "文献虚构" for b in r["bib"]),
             "元数据错配": sum(b["label"].startswith("元数据错配") for b in r["bib"]),
             "书目正确": sum(b["label"] == "书目正确" for b in r["bib"])} for r in results]
    with pd.ExcelWriter(path, engine="openpyxl") as w:
        pd.DataFrame(summ).to_excel(w, sheet_name="汇总", index=False)
        pd.DataFrame(rows_b).to_excel(w, sheet_name="书目核验", index=False)
        pd.DataFrame(rows_i).to_excel(w, sheet_name="引用实例", index=False)
        pd.DataFrame(LOG).to_excel(w, sheet_name="检索记录", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    results = []
    for fp in a.files:
        p = pathlib.Path(fp)
        res = verify_answer(p.read_text(encoding="utf-8"), p.stem)
        results.append(res)
        print(f"== {p.stem}: 书目 {res['n_refs']}，引用实例 {res['n_instances']}，幽灵 {res['ghost_refs']}")
        for b in res["bib"]:
            extra = "；".join(f"{k}:{v}{('（' + why + '）') if why and v != '一致' else ''}" for k, (v, why) in b["fields"].items() if v != "一致")
            src = ",".join(h["source"] for h in b["hits"])
            print(f"  [{b['n']}] {b['label']} | {src} | {extra}")
        dang = [t["marker"] for t in res["instances"] if t["stage3"] == "悬空引用"]
        if dang:
            print("  悬空引用标记：", sorted(set(dang)))
    out = pathlib.Path(a.out)
    out.with_suffix(".json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    write_excel(results, out.with_suffix(".xlsx"))
    print("saved", out.with_suffix(".xlsx"))


if __name__ == "__main__":
    main()
