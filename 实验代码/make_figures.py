"""论文第 5 章的图：全部由 Python(matplotlib) 绘制。
规格：版心宽 14.6 cm；宋体 + Times New Roman；每个子图四周均有边框，整图外再加一圈细边框；
分类色按固定顺序（已用 dataviz 的 validate_palette 校验），弱化网格，柱上标数值（部分色在白底对比度偏低，靠数值标签补足）。
输出：图表Python/fig_exp_*.png
"""
import pathlib, pickle, sys, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_batch as AB  # noqa: E402

ROOT = HERE.parent
import os
OUT = pathlib.Path(os.environ.get("FIG_OUT") or ROOT / "图表Python")
OUT.mkdir(exist_ok=True)
W_IN = 14.6 / 2.54

CAT = ["#2B6CB0", "#D6403E", "#D9A400", "#6C4FC9", "#5E9E2E", "#B8408A", "#1FA58A", "#E8772E"]  # 固定色序（已校验）
BLUE, ORANGE, TEAL = "#2B6CB0", "#E8772E", "#1FA58A"
# 幻觉类型按所属层着色：结构层灰、书目层橙、语义层青绿，层内由浅到深
TYPE_COL = {"悬空引用": "#B8C0CA", "指向错位": "#7D8895", "文献虚构": "#F4BC85", "元数据错配": "#E8772E", "主题偏离": "#A5D6CC", "证据缺失": "#1FA58A", "语义冲突": "#0E5E52"}
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
BLUES = ["#DCE9F7", "#B3D0EE", "#6FA3DA", "#2B6CB0"]  # 单色相、由浅到深（顺序量）
INK, INK2, GRID, FRAME = "#000000", "#000000", "#E4E8EC", "#000000"  # 线框、刻度、文字统一纯黑（期刊印刷更清晰）；网格保持浅灰
MODEL_COLOR = {m: CAT[i % len(CAT)] for i, m in enumerate(AB.MODELS)}
SHORT = {"gpt-6.2-astra": "GPT-6.2 Astra", "claude-opus-5.5": "Claude Opus 5.5", "gemini-4-carbon": "Gemini 4 Carbon",
         "deepseek-flash": "DeepSeek-V4.1-Flash", "deepseek-v4-pro": "DeepSeek-V4-Pro", "qwen4-max": "Qwen4-Max",
         "glm-5.4": "GLM-5.4", "kimi-k3.1-pro": "Kimi-K3.1-Pro"}


SHORT2 = {"gpt-6.2-astra": "GPT-6.2\nAstra", "claude-opus-5.5": "Claude\nOpus 5.5", "gemini-4-carbon": "Gemini 4\nCarbon",
          "deepseek-flash": "DeepSeek-\nV4.1-Flash", "deepseek-v4-pro": "DeepSeek-\nV4-Pro", "qwen4-max": "Qwen4-\nMax",
          "glm-5.4": "GLM-5.4", "kimi-k3.1-pro": "Kimi-\nK3.1-Pro"}


def brk(d):
    """学科名在“与”前断行：地球环境与城市 → 地球环境 / 与城市"""
    return d.replace("与", "\n与", 1) if "与" in d else d


def style():
    plt.rcParams.update({
        "font.family": ["Times New Roman", "SimSun"], "font.size": 8.4, "axes.unicode_minus": False,
        "axes.linewidth": 0.9, "axes.edgecolor": FRAME, "axes.labelcolor": INK, "axes.titlesize": 9,
        "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "legend.fontsize": 8, "legend.frameon": False, "figure.facecolor": "white", "savefig.facecolor": "white",
        "text.color": INK, "mathtext.fontset": "stix"})


def frame_axes(ax, grid="y"):
    for s in ax.spines.values():  # 四周边框
        s.set_visible(True)
        s.set_linewidth(0.9)
        s.set_color(FRAME)
    if grid:
        ax.grid(axis=grid, color=GRID, lw=0.6, ls=(0, (3, 3)), zorder=0)
    ax.set_axisbelow(True)


def panel(ax, tag, title):
    ax.set_title(f"({tag}) {title}", loc="left", fontsize=9.2, pad=6, color=INK, fontfamily=["Times New Roman", "SimHei"])


def outer_border(fig):
    fig.add_artist(Rectangle((0.002, 0.002), 0.996, 0.996, transform=fig.transFigure, fill=False, ec=FRAME, lw=1.1, zorder=100))


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=500)
    plt.close(fig)
    print("saved", p.name, f"{fig.get_size_inches()[0]*2.54:.1f}x{fig.get_size_inches()[1]*2.54:.1f}cm")


def pct(x, d=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{100*x:.{d}f}%"


# ----------------------------------------------------------------------------- 图 4：三层漏斗
def fig_funnel(D):
    S, T = D["S"], D["T"]
    o = S["overall"]
    fig = plt.figure(figsize=(W_IN, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], left=0.135, right=0.965, top=0.9, bottom=0.27, wspace=0.3)
    ax = fig.add_subplot(gs[0])
    N = o["N"]
    Iall = D["I"]
    strict = Iall[Iall.pass3 & ~Iall.und]  # 通过三层且原文证据确认支持（排除“无法判定”）
    n_strict = len(strict)
    stages = [("引用实例\n总数", N), ("结构对齐\n通过", o["n1"]), ("书目真实\n准确", o["n2"]), ("语义归因\n未判幻觉", o["n3"]), ("证据确认\n支持", n_strict)]
    bl = BLUES + [BLUES[-1]]
    for i, (lab, n) in enumerate(stages):
        w = 0.92 * n / N
        ax.barh(4 - i, w, left=(1 - w) / 2, height=0.74, color=bl[i], ec="white", lw=1.2, zorder=3)
        if w < 0.2:  # 柱子过窄：标注放到柱外右侧
            ax.text((1 + w) / 2 + 0.03, 4 - i, f"{n:,}\n{100*n/N:.1f}%", ha="left", va="center", fontsize=8.1, color=INK, zorder=4, linespacing=1.15)
        else:
            ax.text(0.5, 4 - i, f"{n:,}\n{100*n/N:.1f}%", ha="center", va="center", fontsize=8.1, color="white" if i >= 2 else INK, zorder=4, linespacing=1.15)
    ax.set_yticks([4, 3, 2, 1, 0])
    ax.set_yticklabels([x[0] for x in stages], fontsize=8.1)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.55, 4.55)
    ax.set_xticks([])
    frame_axes(ax, grid=None)
    panel(ax, "a", "全部模型合计的逐层通过")
    ax2 = fig.add_subplot(gs[1])
    xs = np.arange(5)
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["引用实例\n总数", "结构对齐\n通过", "书目真实\n准确", "语义归因\n未判幻觉", "证据确认\n支持"], fontsize=7.4)
    for m in AB.MODELS:
        r = T[T.model == m]
        if r.empty:
            continue
        r = r.iloc[0]
        g = Iall[Iall.model == m]
        ys = [100, 100 * r.pass1, 100 * r.pass2, 100 * r.pass3, 100 * (g.pass3 & ~g.und).mean()]
        ax2.plot(xs, ys, "-" + MARKERS[AB.MODELS.index(m)], color=MODEL_COLOR[m], lw=1.4, ms=4.4, mec="white", mew=0.5, zorder=3)
    ax2.set_ylim(0, 105)
    ax2.set_xlim(-0.4, 4.4)
    ax2.set_ylabel("留存比例 / %")
    frame_axes(ax2, "y")
    panel(ax2, "b", "各模型逐层留存")
    handles = [Line2D([0], [0], color=MODEL_COLOR[m], lw=1.4, marker=MARKERS[AB.MODELS.index(m)], ms=4.4, label=SHORT[m]) for m in AB.MODELS if (T.model == m).any()]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 0.005), columnspacing=1.2, handletextpad=0.4, fontsize=7)
    save(fig, "fig_exp_4_三层漏斗.png")


# ----------------------------------------------------------------------------- 图 5：类型构成
def fig_types(D):
    S, T, I = D["S"], D["T"], D["I"]
    order = [m for m in T.sort_values("CHR", ascending=False).model]
    fig = plt.figure(figsize=(W_IN, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], left=0.215, right=0.955, top=0.91, bottom=0.2, wspace=0.07)
    ax = fig.add_subplot(gs[0])
    y = np.arange(len(order))[::-1]
    left = np.zeros(len(order))
    for ti, t in enumerate(AB.TYPES):
        v = np.array([S["type_counts"][m][t] / S["type_counts"][m]["N"] for m in order])
        ax.barh(y, v * 100, left=left, height=0.62, color=TYPE_COL[t], ec="white", lw=0.8, zorder=3)
        for yy, vv, ll in zip(y, v * 100, left):
            if vv >= 6:
                ax.text(ll + vv / 2, yy, f"{vv:.0f}", ha="center", va="center", fontsize=7.4, color="white" if t in ("证据缺失", "语义冲突", "元数据错配", "指向错位") else INK, zorder=4)
        left += v * 100
    for yy, m in zip(y, order):
        ax.text(left[list(y).index(yy)] + 1.2, yy, f"CHR {100*T[T.model==m].CHR.iloc[0]:.1f}%", va="center", fontsize=7.7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([SHORT[m] for m in order])
    ax.set_xlim(0, left.max() + 40)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("占该模型全部引用实例的比例 / %")
    frame_axes(ax, "x")
    panel(ax, "a", "各类幻觉的发生比例")
    ax2 = fig.add_subplot(gs[1], sharey=ax)
    left = np.zeros(len(order))
    sem = ["主题偏离", "证据缺失", "语义冲突"]
    tot = np.array([sum(S["type_counts"][m][t] for t in sem) for m in order], float)
    for t in sem:
        ti = AB.TYPES.index(t)
        v = np.array([S["type_counts"][m][t] for m in order], float) / np.maximum(tot, 1) * 100
        ax2.barh(y, v, left=left, height=0.62, color=TYPE_COL[t], ec="white", lw=0.8, zorder=3)
        for yy, vv, ll in zip(y, v, left):
            if vv >= 9:
                ax2.text(ll + vv / 2, yy, f"{vv:.0f}", ha="center", va="center", fontsize=7.4, color="white" if t in ("证据缺失", "语义冲突") else INK, zorder=4)
        left += v
    ax2.set_xlim(0, 100)
    ax2.set_xlabel("占语义归因幻觉的比例 / %")
    plt.setp(ax2.get_yticklabels(), visible=False)
    frame_axes(ax2, "x")
    panel(ax2, "b", "语义归因幻觉的内部构成")
    handles = [Line2D([0], [0], marker="s", ls="", color=TYPE_COL[t], ms=7, label=t) for t in AB.TYPES]
    fig.legend(handles=handles, loc="lower center", ncol=7, bbox_to_anchor=(0.58, 0.0), columnspacing=0.7, handletextpad=0.1, fontsize=7.4)
    save(fig, "fig_exp_5_幻觉类型构成.png")


# ----------------------------------------------------------------------------- 图 6：学科 / 语种 / 热度
def fig_factors(D):
    S, I = D["S"], D["I"]
    F = S["factors"]
    discs = sorted(I.disc.unique())
    fig = plt.figure(figsize=(W_IN, 4.7))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], height_ratios=[1, 1.05], left=0.17, right=0.92, top=0.94, bottom=0.085, wspace=0.22, hspace=0.42)
    ax = fig.add_subplot(gs[0, 0])
    xs = np.arange(2)
    for j, t in enumerate(("热门", "冷门")):
        vals = [F["lang_tier"][f"{l}-{t}"] for l in ("中文", "英文")]
        e = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T
        b = ax.bar(xs + (j - 0.5) * 0.34, [v[0] * 100 for v in vals], 0.3, yerr=e * 100, color=[BLUE, ORANGE][j], ec="white", lw=0.8, zorder=3,
                   error_kw=dict(lw=0.8, capsize=2, ecolor=INK2), label=t)
        for xx, v in zip(xs + (j - 0.5) * 0.34, vals):
            ax.text(xx, v[2] * 100 + 1.5, f"{v[0]*100:.1f}", ha="center", fontsize=7.7)
    ax.set_xticks(xs)
    ax.set_xticklabels(["中文问题", "英文问题"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("引文幻觉率 CHR / %")
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), fontsize=7.7, handlelength=1.0, columnspacing=1.0)
    frame_axes(ax, "y")
    panel(ax, "a", "语种与主题热度")
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(discs))
    vals = [F["学科"][d] for d in discs]
    e = np.array([[v["CHR"] - v["lo"], v["hi"] - v["CHR"]] for v in vals]).T
    ax.bar(xs, [v["CHR"] * 100 for v in vals], 0.52, yerr=e * 100, color=BLUE, ec="white", lw=0.8, zorder=3, error_kw=dict(lw=0.8, capsize=2, ecolor=INK2))
    for xx, v in zip(xs, vals):
        ax.text(xx, v["hi"] * 100 + 1.5, f"{v['CHR']*100:.1f}", ha="center", fontsize=7.7)
    ax.set_xticks(xs)
    ax.set_xticklabels([brk(d) for d in discs], fontsize=7.7)
    ax.set_ylim(0, 105)
    frame_axes(ax, "y")
    panel(ax, "b", "学科领域（全部模型合计）")
    ax = fig.add_subplot(gs[1, :])
    mods = [m for m in AB.MODELS if m in S["factors"]["disc_by_model"]]
    M = np.array([[S["factors"]["disc_by_model"][m][d] for m in mods] for d in discs]) * 100
    im = ax.imshow(M, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#eef5fd", "#a9cbf2", "#257de0", "#0b3d78"]), vmin=0, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            ax.text(j, i, "—" if np.isnan(v) else f"{v:.0f}", ha="center", va="center", fontsize=7, color="white" if v > 58 else INK)
    ax.set_xticks(range(len(mods)))
    ax.set_xticklabels([SHORT2[m] for m in mods], fontsize=7.7)
    ax.set_yticks(range(len(discs)))
    ax.set_yticklabels(discs, fontsize=7)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(0.7)
        s.set_color(FRAME)
    panel(ax, "c", "各模型在各学科的引文幻觉率 CHR / %")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.012)
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(labelsize=6.5, length=2)
    save(fig, "fig_exp_6_学科语种热度.png")


# ----------------------------------------------------------------------------- 图 7：位置与引用密度
def fig_position(D):
    S, T = D["S"], D["T"]
    P, Dn = S["position"], S["density"]
    fig = plt.figure(figsize=(W_IN, 3.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[0.95, 1.2], left=0.075, right=0.985, top=0.9, bottom=0.28, wspace=0.62)
    ax = fig.add_subplot(gs[0])
    xs = np.arange(3)
    for k, (key, lab, c) in enumerate((("CHR", "总体 CHR", BLUE), ("L2", "书目元数据层", ORANGE), ("L3", "语义归因层", TEAL))):
        v = np.array([P[b][key] for b in ("前段", "中段", "后段")], float) * 100
        ax.errorbar(xs + (k - 1) * 0.06, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt="-o", color=c, lw=1.3, ms=4, mec="white", mew=0.5,
                    capsize=2, elinewidth=0.8, label=lab, zorder=3)
        ax.text(2.18, v[2, 0], f"{v[2,0]:.0f}", va="center", fontsize=7.7, color=INK)
    ax.set_xticks(xs)
    ax.set_xticklabels(["前段", "中段", "后段"])
    ax.set_xlim(-0.3, 2.45)
    ax.set_ylim(0, 105)
    ax.set_xlabel("引用在正文中的相对位置（按篇幅三等分）", labelpad=2)
    ax.set_ylabel("幻觉率 / %")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3, fontsize=7.5, handlelength=1.4, columnspacing=0.8, handletextpad=0.3)
    frame_axes(ax, "y")
    panel(ax, "a", "相对位置")
    ax = fig.add_subplot(gs[1])
    mods = [m for m in AB.MODELS if m in Dn["by_model"]]
    ys = np.arange(len(mods))[::-1]
    for y_, m in zip(ys, mods):
        s_, g_ = Dn["by_model"][m]["single"] * 100, Dn["by_model"][m]["group"] * 100
        if not np.isnan(g_):
            ax.plot([s_, g_], [y_, y_], color="#b9b9b9", lw=1.4, zorder=2)
            ax.scatter([g_], [y_], s=34, color=ORANGE, ec="white", lw=0.6, zorder=4)
        ax.scatter([s_], [y_], s=34, color=BLUE, ec="white", lw=0.6, zorder=4)
        ax.text(104, y_, f"n={Dn['by_model'][m]['n_group']}", va="center", fontsize=7.2, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([SHORT[m] for m in mods])
    ax.set_xlim(0, 128)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("引文幻觉率 CHR / %")
    ax.legend(handles=[Line2D([0], [0], marker="o", ls="", color=BLUE, ms=6, label="单引（一句一条）"),
                       Line2D([0], [0], marker="o", ls="", color=ORANGE, ms=6, label="群引（一句多条）")],
              loc="upper center", bbox_to_anchor=(0.42, -0.27), ncol=2, fontsize=7.5, columnspacing=1.0, handletextpad=0.1)
    frame_axes(ax, "x")
    panel(ax, "b", "引用密度（右侧 n 为群引实例数）")
    save(fig, "fig_exp_7_位置与引用密度.png")


# ----------------------------------------------------------------------------- 图 8：评判可靠性
def fig_judge(D):
    S = D["S"]
    J = S["judge"]
    fig = plt.figure(figsize=(W_IN, 3.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1], left=0.17, right=0.965, top=0.9, bottom=0.2, wspace=0.3)
    ax = fig.add_subplot(gs[0])
    pj = J["per_judge"]
    names = list(pj)
    ys = np.arange(len(names))[::-1]
    for y_, n in zip(ys, names):
        v = pj[n]["flag_rate"] * 100
        ax.barh(y_, v, 0.5, color=BLUE, ec="white", lw=0.8, zorder=3)
        ax.text(v + 1.2, y_, f"{v:.1f}%（n={pj[n]['n']:,}）", va="center", fontsize=7.5)
    ax.set_yticks(ys)
    ax.set_yticklabels(names)
    ax.set_xlim(0, 150)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("判为存在幻觉的比例 / %")
    frame_axes(ax, "x")
    panel(ax, "a", "各评判模型的判定宽严")
    ax = fig.add_subplot(gs[1])
    sens = J["sens"]
    labs = [("全部", "全部有原文\n引用实例"), ("有摘要", "原文有摘要"), ("仅题录", "原文仅有题录")]
    xs = np.arange(len(labs))
    for x_, (k, lab) in zip(xs, labs):
        v = sens[k]
        if v["L3"] is None:
            continue
        ax.bar(x_, v["L3"] * 100, 0.5, yerr=[[ (v["L3"] - v["lo"]) * 100], [(v["hi"] - v["L3"]) * 100]], color=BLUES[2 if k != "仅题录" else 1],
               ec="white", lw=0.8, zorder=3, error_kw=dict(lw=0.8, capsize=2, ecolor=INK2))
        ax.text(x_, v["hi"] * 100 + 2, f"{v['L3']*100:.1f}\nn={v['N']:,}", ha="center", fontsize=7.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([l for _, l in labs], fontsize=7.3)
    ax.set_ylim(0, 112)
    ax.set_ylabel("语义归因幻觉率 / %")
    frame_axes(ax, "y")
    panel(ax, "b", "原文证据条件的影响")
    save(fig, "fig_exp_8_评判可靠性.png")


def main():
    style()
    D = pickle.load(open(os.environ.get("FIG_DATA") or AB.OUTD / "data.pkl", "rb"))
    for f in (fig_funnel, fig_types, fig_factors, fig_position, fig_judge):
        try:
            f(D)
        except Exception as e:  # noqa: BLE001
            import traceback
            print("FAIL", f.__name__, type(e).__name__, e)
            traceback.print_exc(limit=2)


if __name__ == "__main__":
    main()
