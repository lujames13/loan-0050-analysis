"""一次全押深入研究：大跌後進場 vs 隨機起點，差距從哪裡來、現在適用哪一組。

輸出 results/allin_windows.csv（每個歷史起點一列）與 results/allin_study.csv（各樣本 × 投入方式的摘要）。
重跑：cd src && python3 allin_study.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import returns
import simulate as S

W = 1e4
PLANS = {"lump": "借・一次全押・繳滿", "pre": "借・一次全押・第25期起提前還",
         "d12": "借・分12月・繳滿", "d24": "借・分24月・繳滿"}
N0 = "N0 不借，每月全買0050"


def windows(t: pd.DataFrame) -> pd.DataFrame:
    peak12 = t.close.rolling(12, min_periods=1).max()
    dd12 = t.close / peak12 - 1
    rows = []
    for i in range(len(t) - S.N):
        w = t.close.iloc[max(0, i - 11): i + 1].to_numpy()
        pa = S.window(t, i, t.index[i].strftime("%Y-%m"), "")
        base = S.run(N0, pa, keep_path=True)
        r = dict(entry=pa.name, dd12=dd12.iloc[i], since_peak=len(w) - 1 - int(w.argmax()),
                 fwd_min=pa.p.min() - 1, fwd_7y=pa.p[-1] - 1, n0_gain=base.net_gain)
        for k, s in PLANS.items():
            x = S.run(s, pa, keep_path=True)
            r[f"{k}_gain"] = x.net_gain
            r[f"{k}_vs"] = x.final_equity - base.final_equity
            r[f"{k}_negm"] = x.loan_neg_streak
            r[f"{k}_owe"] = x.worst_loan_equity
            r[f"{k}_vs24"] = x.equity_path[24] - base.equity_path[24]
        rows.append(r)
    df = pd.DataFrame(rows)
    d = pd.to_datetime(df.entry)
    cond = df.dd12 <= -0.20
    ep = (d[cond].diff().dt.days > 200).cumsum()
    df["episode"] = np.nan
    df.loc[cond, "episode"] = ep
    return df


def stats(g: pd.DataFrame, k: str) -> dict:
    v = g[f"{k}_vs"]
    return dict(n=len(g), 贏過不借=(v > 0).mean(), 比不借多_中位數=v.median() / W,
                比不借多_最差5pct=v.quantile(0.05) / W, 比不借多_最差=v.min() / W,
                七年後虧錢=(g[f"{k}_gain"] < 0).mean(), 借款倒欠6月以上=(g[f"{k}_negm"] >= 6).mean(),
                最多倒欠=g[f"{k}_owe"].min() / W, 第24期落後不借=(g[f"{k}_vs24"] < 0).mean())


def main():
    t = returns.taiex_monthly()
    df = windows(t)
    df.to_csv(S.OUT / "allin_windows.csv", index=False)
    c = df[df.dd12 <= -0.20]
    first = c.groupby("episode").head(1)
    samples = {
        "全部起點": df,
        "已跌≥20%（全部）": c,
        "已跌20–30%": c[c.dd12 > -0.30],
        "已跌≥30%": c[c.dd12 <= -0.30],
        "各次大跌第一次跌破20%（像現在）": first,
        "高點後≤3個月就跌破20%（像現在）": c[c.since_peak <= 3],
        "高點當月進場": df[df.dd12 >= 0],
    }
    rows = []
    for name, g in samples.items():
        for k in PLANS:
            rows.append(dict(sample=name, plan=PLANS[k], **stats(g, k)))
    out = pd.DataFrame(rows)
    out.to_csv(S.OUT / "allin_study.csv", index=False)

    # 以「次」為單位重抽（條件樣本 96 個起點只來自 10 次大跌）
    rng = np.random.default_rng(1)
    eps = c.episode.unique()
    res = []
    for _ in range(5000):
        s = pd.concat([c[c.episode == e] for e in rng.choice(eps, len(eps))])
        res.append((s.lump_vs.median() / W, s.lump_vs.quantile(0.05) / W))
    res = np.array(res)
    print("條件樣本 全押 中位數 90% 區間", np.percentile(res[:, 0], [5, 95]).round(),
          "最差5% 90% 區間", np.percentile(res[:, 1], [5, 95]).round())
    print(first[["entry", "dd12", "fwd_min", "fwd_7y", "lump_vs", "d12_vs", "d24_vs", "lump_owe", "lump_negm"]]
          .round(2).to_string(index=False))
    pd.set_option("display.width", 250)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
