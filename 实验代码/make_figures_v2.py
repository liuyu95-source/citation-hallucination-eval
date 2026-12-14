"""第 5 章（16 模型 low 档版）的图：
图4 总体与各类幻觉率；图5 思考强度对比；5.3 候选图：问题特征、模型特征。
沿用 make_figures.py 的版式（宋体 + Times New Roman，版心宽 14.6 cm，四周边框）。
子图标签 (a)(b)… 统一放在各子图下方、与子图绘图区水平居中，字号与图内文字相近。"""
import pathlib
import pickle
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze_batch as AB  # noqa: E402
import make_figures as MF  # noqa: E402

W_IN = MF.W_IN
INK, INK2 = MF.INK, MF.INK2
C_OV, C_DM = "#2B6CB0", "#E8772E"  # 海外蓝、国产橙（两类，已校验色对）
# 三个指标：总体、书目元数据、语义归因（validate_palette.js 浅色模式全部通过）
C_ALL, C_L2, C_L3 = "#4C5C9E", "#D08C2B", "#1FA58A"
FS_TICK = 7.2   # 刻度文字
FS_SUB = 7.6    # 子图标签，与图内文字相近
FS_VAL = 6.2    # 数值标注
CI_HANDLE = Line2D([0], [0], color=INK2, lw=0.7, marker="|", ms=5, mew=0.7, label="95% 置信区间")


def origin_col(m):
    return C_OV if m in AB.OVERSEAS else C_DM


def sub_labels(fig, axes, labels, gap_pt=3.5, leg_gap_pt=4.0, top_keep=0.025, bottom_pad=0.012):
    """在每个子图下方、与绘图区水平居中写 (a)(b)…；同一行子图的标签对齐到同一基线。
    若此前调用过 top_legend，则图例统一放在子图标签之下（图的最下方）：
    原先留给顶部图例的空白整体让给底部，绘图区高度不变，图幅不变。"""
    handles = getattr(fig, "_leg_handles", None)
    H = fig.get_size_inches()[1]
    inv = fig.transFigure.inverted()
    gs = axes[0].get_subplotspec().get_gridspec()

    def place_labels():
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        y_disp = min(ax.get_tightbbox(r).y0 for ax in axes)
        y = inv.transform((0, y_disp))[1] - gap_pt / 72 / H
        return [fig.text((ax.get_position().x0 + ax.get_position().x1) / 2, y, lab, ha="center", va="top",
                         fontsize=FS_SUB, color=INK) for ax, lab in zip(axes, labels)]

    if not handles:
        place_labels()
        return
    leg = fig.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 0.5),
                     fontsize=FS_TICK, handlelength=1.4, columnspacing=1.6, frameon=False)
    fig.canvas.draw()
    lh = leg.get_window_extent(fig.canvas.get_renderer()).height / fig.bbox.height
    sp = gs.get_subplot_params(fig)
    shift = max(0.0, (1 - sp.top) - top_keep)          # 顶部图例原占的空白整体让给底部
    gs.update(top=sp.top + shift, bottom=sp.bottom + shift)
    for _ in range(5):
        texts = place_labels()
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        y_lab = min(inv.transform((0, t.get_window_extent(r).y0))[1] for t in texts)
        y_leg = y_lab - leg_gap_pt / 72 / H
        need = bottom_pad - (y_leg - lh)               # 图例下缘若越出图底，则抬高绘图区下沿
        if need <= 0:
            break
        for t in texts:
            t.remove()
        sp = gs.get_subplot_params(fig)
        gs.update(bottom=sp.bottom + need)
    leg.set_bbox_to_anchor((0.5, y_leg), transform=fig.transFigure)


def top_legend(fig, handles, y=0.995, ncol=None):
    """图例统一放到图底部（子图标签之下），实际绘制在 sub_labels 中完成。"""
    fig._leg_handles = handles


# ---------------------------------------------------------------- 图4
def fig_overall(D):
    T = D["T"].sort_values("CHR")
    ms = list(T.model)
    y = np.arange(len(ms))
    fig, axes = plt.subplots(1, 4, figsize=(W_IN, 4.45), sharey=True,
                             gridspec_kw=dict(left=0.205, right=0.985, top=0.935, bottom=0.085, wspace=0.12))
    specs = [("CHR", "(a) 总体引文幻觉率"), ("L1", "(b) 引文结构对齐幻觉率"),
             ("L2", "(c) 书目元数据幻觉率"), ("L3", "(d) 语义归因幻觉率")]
    for ax, (col, _) in zip(axes, specs):
        v = T[col].to_numpy() * 100
        lo, hi = T[col + "_lo"].to_numpy() * 100, T[col + "_hi"].to_numpy() * 100
        ax.barh(y, v, 0.66, color=[origin_col(m) for m in ms], ec="white", lw=0.6, zorder=3)
        ax.errorbar(v, y, xerr=[v - lo, hi - v], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.4, zorder=4)
        xmax = 100 if col != "L1" else 20
        for yy, vv, hh in zip(y, v, hi):
            ax.text(min(hh, xmax) + xmax * 0.025, yy, f"{vv:.1f}", va="center", fontsize=FS_VAL, color=INK)
        ax.set_xlim(0, xmax * 1.22)
        ax.set_xticks([0, 5, 10, 15, 20] if col == "L1" else [0, 25, 50, 75, 100])
        ax.set_ylim(-0.6, len(ms) - 0.4)
        MF.frame_axes(ax, "x")
        ax.tick_params(axis="x", labelsize=FS_TICK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([AB.DISP[m] for m in ms], fontsize=FS_TICK)
    top_legend(fig, [Patch(color=C_OV, label="海外模型"), Patch(color=C_DM, label="国产模型")])
    sub_labels(fig, axes, [s[1] for s in specs])
    MF.save(fig, "fig_v2_4_总体与分类幻觉率.png")


# ---------------------------------------------------------------- 图5
def fig_effort(D):
    """5.4：两个模型 low/high/max 三档的总体、书目元数据、语义归因幻觉率（误差线为 95% CI）。"""
    E = D["S"]["effort"]
    series = [("claude-sonnet-5.5", "Claude Sonnet 5.5（海外）", C_OV, "o"),
              ("deepseek-v4-pro", "DeepSeek-V4-Pro（国产）", C_DM, "s")]
    lvls = ["low", "high", "max"]
    x = np.arange(3)
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 2.45),
                             gridspec_kw=dict(left=0.075, right=0.99, top=0.85, bottom=0.17, wspace=0.28))
    specs = [("CHR", "lo", "hi", "(a) 总体引文幻觉率", (45, 100)),
             ("L2", "L2_lo", "L2_hi", "(b) 书目元数据幻觉率", (0, 60)),
             ("L3", "L3_lo", "L3_hi", "(c) 语义归因幻觉率", (30, 80))]
    for ax, (c, lo, hi, _, yl) in zip(axes, specs):
        vals = {base: np.array([E[base][l][c] for l in lvls]) * 100 for base, *_ in series}
        for j, (base, lab, col, mk) in enumerate(series):
            v = vals[base]
            l_ = np.array([E[base][l][lo] for l in lvls]) * 100
            h_ = np.array([E[base][l][hi] for l in lvls]) * 100
            xx = x + (j - 0.5) * 0.16
            ax.errorbar(xx, v, yerr=[v - l_, h_ - v], color=col, marker=mk, ms=4.2, lw=1.4,
                        elinewidth=0.7, capsize=1.6, mec="white", mew=0.6, zorder=3, label=lab)
            other = vals[series[1 - j][0]]
            for k, (xi, vi) in enumerate(zip(xx, v)):
                # 数值标注放在误差线外侧：同一档位中较高者标在上方、较低者标在下方，避开折线
                up = vi >= other[k]
                ax.text(xi + (-0.05 if j == 0 else 0.05), (h_[k] if up else l_[k]) + (1 if up else -1) * (yl[1] - yl[0]) * 0.025,
                        f"{vi:.1f}", fontsize=FS_VAL, color=INK, ha="right" if j == 0 else "left",
                        va="bottom" if up else "top")
        ax.set_xticks(x)
        ax.set_xticklabels(lvls, fontsize=FS_TICK)
        ax.set_xlim(-0.45, 2.45)
        ax.set_ylim(*yl)
        ax.tick_params(axis="y", labelsize=FS_TICK)
        MF.frame_axes(ax, "y")
    axes[0].set_ylabel("幻觉率 / %", fontsize=FS_TICK)
    h, _ = axes[0].get_legend_handles_labels()
    top_legend(fig, h)
    sub_labels(fig, axes, [s[3] for s in specs])
    MF.save(fig, "fig_v2_5_思考强度对比.png")


# ---------------------------------------------------------------- 5.3 候选图
METRICS = [("hall", "总体引文幻觉率", C_ALL), ("L2", "书目元数据幻觉率", C_L2), ("L3", "语义归因幻觉率", C_L3)]


def _grouped(ax, I, col, groups, labels=None):
    """按 groups 分组画三个指标的竖向分组柱（误差线为以题为单位整群自助 95% CI）。"""
    w = 0.26
    for j, (m, _, c) in enumerate(METRICS):
        est, lo, hi = zip(*[AB.rate_ci(I[I[col] == g], m) for g in groups])
        est, lo, hi = (np.array(a) * 100 for a in (est, lo, hi))
        xx = np.arange(len(groups)) + (j - 1) * w
        ax.bar(xx, est, w * 0.92, color=c, ec="white", lw=0.5, zorder=3)
        ax.errorbar(xx, est, yerr=[est - lo, hi - est], fmt="none", ecolor=INK2, elinewidth=0.6, capsize=1.2, zorder=4)
    ax.set_xticks(np.arange(len(groups)))
    ax.set_xticklabels(labels or groups, fontsize=FS_TICK)
    ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=FS_TICK)
    MF.frame_axes(ax, "y")


def fig_question(D):
    """5.3 段一：学科、语种、主题热度下的三个指标。"""
    I = D["I"]
    disc = ["数理与信息", "生命与医学", "经济与社科", "工程与技术", "人文与艺术", "地球环境与城市"]
    disc_lab = ["数理与\n信息", "生命与\n医学", "经济与\n社科", "工程与\n技术", "人文与\n艺术", "地球环境\n与城市"]
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 2.6), sharey=True,
                             gridspec_kw=dict(width_ratios=[6, 2, 2], left=0.07, right=0.99, top=0.86, bottom=0.25, wspace=0.08))
    _grouped(axes[0], I, "disc", disc, disc_lab)
    _grouped(axes[1], I, "lang", ["中文", "英文"])
    _grouped(axes[2], I, "tier", ["热门", "冷门"])
    axes[0].set_ylabel("幻觉率 / %", fontsize=FS_TICK)
    top_legend(fig, [Patch(color=c, label=n) for _, n, c in METRICS])
    sub_labels(fig, axes, ["(a) 学科领域", "(b) 语种", "(c) 主题热度"])
    MF.save(fig, "fig_v2_5a_问题特征.png")


def fig_model(D):
    """5.3 段二：来源地、参数规模、同系列旗舰与轻量。"""
    I, T = D["I"], D["T"].set_index("model")
    fig, axes = plt.subplots(1, 3, figsize=(W_IN, 2.75),
                             gridspec_kw=dict(width_ratios=[1.5, 2.3, 2.3], left=0.07, right=0.975, top=0.86, bottom=0.2, wspace=0.34))
    # (a) 来源地
    _grouped(axes[0], I, "origin", ["海外", "国产"], ["海外模型", "国产模型"])
    axes[0].set_ylabel("幻觉率 / %", fontsize=FS_TICK)
    # (c) 参数规模与书目元数据幻觉率（公开参数的 8 个国产模型）
    ax = axes[2]
    ms = list(AB.PARAMS_B)
    px = np.array([AB.PARAMS_B[m] for m in ms], float)
    py = np.array([T.loc[m, "L2"] for m in ms]) * 100
    ax.scatter(px, py, s=22, color=C_L2, ec="white", lw=0.6, zorder=3)
    # 标注位置（数据坐标，手工避让）：(x, y, ha)；离点较远的加细引线
    pos = {"qwen3.8-flash": (150, 84.1, "left"), "glm-5.3-flash": (380, 75.5, "left"), "glm-5.4": (830, 69.4, "left"),
           "minimax-m4": (2550, 61, "right"), "deepseek-v4-pro": (1420, 37.3, "right"), "deepseek-flash": (520, 22, "center"),
           "kimi-k3.1-pro": (3300, 6, "right"), "qwen4-max": (1500, 14, "right")}
    for m, xv, yv in zip(ms, px, py):
        tx, ty, ha = pos[m]
        far = abs(ty - yv) > 5
        ax.annotate(AB.DISP[m], (xv, yv), xytext=(tx, ty), textcoords="data", fontsize=FS_VAL, ha=ha, va="center",
                    color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5, shrinkA=1, shrinkB=3) if far else None)
    k, b = np.polyfit(np.log10(px), py, 1)
    xs = np.logspace(np.log10(100), np.log10(3200), 50)
    ax.plot(xs, k * np.log10(xs) + b, color=C_L2, lw=0.9, ls=(0, (4, 2)), zorder=2)
    sp = D["S"]["size"]["spearman_params_L2"]
    ax.text(0.97, 0.95, f"Spearman ρ = {sp['rho']:.2f}，p = {sp['p']:.3f}".replace("-", "−"), transform=ax.transAxes,
            ha="right", va="top", fontsize=FS_VAL, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(90, 4000)
    ax.set_xticks([100, 300, 1000, 3000])
    ax.set_xticklabels(["100B", "300B", "1T", "3T"], fontsize=FS_TICK)
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.tick_params(axis="y", labelsize=FS_TICK)
    ax.set_ylabel("书目元数据幻觉率 / %", fontsize=FS_TICK)
    MF.frame_axes(ax, "both")
    # (b) 同系列旗舰与轻量模型的总体引文幻觉率
    ax = axes[1]
    pairs = [("gpt-6.2-astra", "gpt-6.2-sol", "GPT"), ("claude-opus-5.5", "claude-haiku-5.5", "Claude"),
             ("gemini-4-carbon", "gemini-4-neon", "Gemini"), ("deepseek-v4-pro", "deepseek-flash", "DeepSeek"),
             ("qwen4-max", "qwen3.8-flash", "Qwen"), ("glm-5.4", "glm-5.3-flash", "GLM")]
    yy = np.arange(len(pairs))[::-1]
    for yi, (a, b_, fam) in zip(yy, pairs):
        va, vb = T.loc[a, "CHR"] * 100, T.loc[b_, "CHR"] * 100
        col = C_ALL
        ax.plot([va, vb], [yi, yi], color=INK2, lw=0.8, zorder=2)
        ax.scatter([va], [yi], s=24, color=col, ec=col, zorder=3)
        ax.scatter([vb], [yi], s=24, color="white", ec=col, lw=1.0, zorder=3)
    ax.set_yticks(yy)
    ax.set_yticklabels([p[2] for p in pairs], fontsize=FS_TICK)
    ax.set_xlim(60, 100)
    ax.set_xticks([60, 70, 80, 90, 100])
    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.set_ylim(-0.6, len(pairs) - 0.4)
    ax.set_xlabel("总体引文幻觉率 / %", fontsize=FS_TICK)
    MF.frame_axes(ax, "x")
    leg = [Patch(color=c, label=n) for _, n, c in METRICS] + [
           Line2D([0], [0], marker="o", ls="", color=C_ALL, ms=4.5, label="旗舰"),
           Line2D([0], [0], marker="o", ls="", mfc="white", mec=C_ALL, mew=1.0, ms=4.5, label="轻量")]
    top_legend(fig, leg)
    sub_labels(fig, axes, ["(a) 来源地", "(b) 同系列旗舰与轻量模型", "(c) 参数规模（国产模型）"])
    MF.save(fig, "fig_v2_5b_模型特征.png")


def main():
    MF.style()
    D = pickle.load(open(AB.OUTD / "data.pkl", "rb"))
    fig_overall(D)
    fig_effort(D)
    fig_question(D)
    fig_model(D)


if __name__ == "__main__":
    main()
