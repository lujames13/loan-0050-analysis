"""產生報告用的靜態圖（淺色底）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
FIG = ROOT / "figures"

for f in ("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",):
    if Path(f).exists():
        font_manager.fontManager.addfont(f)
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=f).get_name()

plt.rcParams["axes.unicode_minus"] = False
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"
S1, S2, S3 = "#257de0", "#f47230", "#00b894"
MUTED = "#c4c4c4"

KEY = ["N0 不借，每月全買0050", "N2 不借，一成買正二", "借・一次全押・繳滿", "借・一次全押・第25期起提前還",
       "借・分24月・繳滿", "借・分24月・第25期起提前還"]


def _style(ax, axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paths_chart():
    p = pd.read_csv(RES / "scenario_paths.csv", index_col="month") * 89.95
    hi = {"1990 台股泡沫（加權 -78%）": (S2, "1990 台股泡沫"),
          "1997 亞洲金融風暴（加權）": (S3, "1997 亞洲金融風暴"),
          "2008 金融海嘯（0050）": (S1, "2008 金融海嘯")}
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for c in p.columns:
        if c not in hi:
            ax.plot(p.index, p[c], color=MUTED, linewidth=1)
    dy = {"1990 台股泡沫（加權 -78%）": 6, "1997 亞洲金融風暴（加權）": -6}
    for c, (col, short) in hi.items():
        ax.plot(p.index, p[c], color=col, linewidth=2)
        ax.annotate(short, (p.index[-1], p[c].iloc[-1]), xytext=(6, dy.get(c, 0)),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axhline(89.95, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("今日入場 89.95", (0, 89.95), xytext=(2, 5), textcoords="offset points",
                fontsize=9, color=TEXT2)
    _style(ax)
    ax.set_xlim(0, 84)
    ax.set_ylim(0, 360)
    ax.set_xlabel("入場後月數（信貸第 t 期）", color=TEXT2, fontsize=9)
    ax.set_ylabel("0050 價格（元，未含息）", color=TEXT2, fontsize=9)
    ax.set_title("假設大跌從今天開始：各情境的 0050 價格路徑（灰線＝其他歷史重演與壓力測試）",
                 color=TEXT, fontsize=11, loc="left")
    fig.subplots_adjust(right=0.82)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "scenario_paths.png", bbox_inches="tight")
    plt.close(fig)


def failure_chart():
    """三種失敗機率 × 主要策略，條件樣本與蒙地卡羅並排。"""
    s = pd.read_csv(RES / "prob_summary.csv")
    samples = ["條件：已跌≥20%進場", "蒙地卡羅（區塊抽樣）"]
    metrics = [("p_loss_7y", "7 年後淨損益 < 0", S1),
               ("p_worse_than_no_loan", "輸給不借錢", S2),
               ("p_loan_negative_6m", "借款部位倒欠 ≥ 6 個月", S3)]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), dpi=150, sharey=True)
    for ax, sample in zip(axes, samples):
        sub = s[s["sample"] == sample].set_index("strategy").loc[KEY]
        y = np.arange(len(KEY))
        h = 0.26
        for k, (col, label, color) in enumerate(metrics):
            vals = sub[col].to_numpy() * 100
            yy = y + (k - 1) * h
            ax.barh(yy, vals, height=h - 0.03, color=color, label=label)
            for yi, v in zip(yy, vals):
                ax.annotate(f"{v:.0f}%", (v, yi), xytext=(3, 0), textcoords="offset points",
                            va="center", fontsize=7.5, color=TEXT)
        ax.set_yticks(y)
        ax.set_yticklabels(KEY, fontsize=9, color=TEXT)
        ax.set_xlim(0, 100)
        ax.set_title(f"{sample}（n={int(sub.n.iloc[0]):,}）", fontsize=10, color=TEXT, loc="left")
        _style(ax, "x")
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower right", fontsize=8.5, frameon=False)
    fig.suptitle("三種「失敗」的機率（每月預算 4.5 萬、既有 0050 30 萬＋現金 20 萬）",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "failure_probability.png", bbox_inches="tight")
    plt.close(fig)


def vs_no_loan_chart():
    """蒙地卡羅：借 vs 不借，7 年後淨資產差距的分布（累積機率）。"""
    d = pd.read_csv(RES / "prob_蒙地卡羅.csv")
    picks = [("借・一次全押・繳滿", S1, "一次全押・繳滿"), ("借・分24月・繳滿", S2, "分 24 月・繳滿"),
             ("借・分24月・第25期起提前還", S3, "分 24 月・第 25 期起提前還")]
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    for name, color, label in picks:
        v = np.sort(d.loc[d.strategy == name, "vs_no_loan"].to_numpy() / 1e4)
        q = np.arange(1, len(v) + 1) / len(v)
        ax.plot(v, q * 100, color=color, linewidth=2, label=label)
    ax.axvline(0, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("左邊＝借了反而比不借少", (0, 92), xytext=(-6, 0), textcoords="offset points",
                ha="right", fontsize=9, color=TEXT2)
    ax.set_xlim(-200, 300)
    ax.set_xlabel("7 年後淨資產：借 減 不借（萬元）", color=TEXT2, fontsize=9)
    ax.set_ylabel("累積機率（%）", color=TEXT2, fontsize=9)
    ax.legend(loc="lower right", fontsize=9, frameon=False)
    _style(ax)
    ax.set_title("蒙地卡羅 10,000 條路徑：借錢比不借多（或少）多少", color=TEXT, fontsize=11, loc="left")
    fig.savefig(FIG / "vs_no_loan_cdf.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    paths_chart()
    failure_chart()
    vs_no_loan_chart()
    print("ok")
