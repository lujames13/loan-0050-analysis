"""產生報告用的靜態圖（淺色底）。"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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


def _style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def paths_chart():
    p = pd.read_csv(RES / "scenario_paths.csv", index_col="month") * 89.95
    hi = {
        "2008 金融海嘯": S1,
        "台股 1990 型：-80%，8 個月見底，7 年後仍 -50%": S2,
        "日本失落型：-60%，30 個月見底，7 年後仍 -50%": S3,
    }
    short = {
        "2008 金融海嘯": "2008 金融海嘯重演",
        "台股 1990 型：-80%，8 個月見底，7 年後仍 -50%": "台股 1990 型",
        "日本失落型：-60%，30 個月見底，7 年後仍 -50%": "日本失落型",
    }
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for c in p.columns:
        if c not in hi:
            ax.plot(p.index, p[c], color=MUTED, linewidth=1)
    dy = {"台股 1990 型：-80%，8 個月見底，7 年後仍 -50%": -7,
          "日本失落型：-60%，30 個月見底，7 年後仍 -50%": 7}
    for c, col in hi.items():
        ax.plot(p.index, p[c], color=col, linewidth=2)
        ax.annotate(short[c], (p.index[-1], p[c].iloc[-1]), xytext=(6, dy.get(c, 0)),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.axhline(89.95, color=TEXT2, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("今日入場 89.95", (0, 89.95), xytext=(2, 5), textcoords="offset points",
                fontsize=9, color=TEXT2)
    _style(ax)
    ax.set_xlim(0, 84)
    ax.set_xlabel("入場後月數（信貸第 t 期）", color=TEXT2, fontsize=9)
    ax.set_ylabel("0050 價格（元，未含息）", color=TEXT2, fontsize=9)
    ax.set_title("假設大跌從今天開始：各情境的 0050 價格路徑（灰線＝其他歷史重演）",
                 color=TEXT, fontsize=11, loc="left")
    fig.subplots_adjust(right=0.82)
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "scenario_paths.png", bbox_inches="tight")
    plt.close(fig)


def worst_equity_chart():
    d = pd.read_csv(RES / "scenarios_div2.5.csv")
    picks = ["2008 金融海嘯", "台股 1990 型：-80%，8 個月見底，7 年後仍 -50%"]
    titles = ["2008 金融海嘯重演", "台股 1990 型（-80%）"]
    strat = [s for s in d.strategy.unique() if not s.startswith("S6")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=150, sharey=True)
    for ax, sc, title in zip(axes, picks, titles):
        sub = d[d.scenario == sc].set_index("strategy").loc[strat]
        vals = sub.worst_equity / 1e4
        y = range(len(strat))
        ax.barh(list(y), vals, color=S1, height=0.6)
        for yi, v in zip(y, vals):
            ax.annotate(f"{v:,.0f} 萬", (v, yi), xytext=(-4, 0), textcoords="offset points",
                        ha="right", va="center", fontsize=9, color=TEXT)
        ax.axvline(0, color=TEXT2, linewidth=1)
        ax.set_yticks(list(y))
        ax.set_yticklabels(strat, fontsize=9, color=TEXT)
        if ax is axes[0]:
            ax.invert_yaxis()
        ax.set_title(title, fontsize=10, color=TEXT, loc="left")
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(colors=TEXT2, labelsize=9)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_xlim(-150, 5)
    fig.suptitle("最糟時點全部賣掉並還清貸款（含違約金）後的淨值：負數＝還倒欠多少（萬元）",
                 fontsize=11, color=TEXT, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / "worst_equity.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    paths_chart()
    worst_equity_chart()
    print("ok")
