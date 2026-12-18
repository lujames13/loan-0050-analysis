"""用他國股市歷史回測同一套信貸策略：如果台股接下來 7 年走得像南非、阿根廷、日本、歐洲、美國的某段歷史？

每個國家、每個歷史月份當起點（後面要有完整 84 個月），用 intl_data 換算好的「搬到台灣的實質含息報酬」取代 0050，
跑跟台股一樣的三種做法：不借（每月 4.5 萬定額）、借 164 萬一次全押、借 164 萬分 12 個月投入（都繳滿 84 期）。
其餘條件（已持有 0050 30 萬、預備金 20 萬、月付 22,326 從預算先扣）與 simulate.py 完全相同。

輸出
- results/intl_windows.csv：每個國家 × 起點一列
- results/intl_summary.csv：各國 × 樣本 × 做法的摘要
- results/intl_first20.csv：各國每次「第一次跌破 12 個月高點 20%」那個月進場的結果（像現在）
重跑：cd src && python3 intl_study.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import intl_data
import returns
import simulate as S

W = 1e4
N0 = "N0 不借，每月全買0050"
PLANS = {"lump": "借・一次全押・繳滿", "d12": "借・分12月・繳滿"}
PLAN_ZH = {"lump": "一次全押", "d12": "分12月"}
NAMES = {"TW": "台灣（加權指數）", **{k: v[0] for k, v in intl_data.COUNTRIES.items()}}


def windows(code: str, t: pd.DataFrame) -> pd.DataFrame:
    dd12 = t.close / t.close.rolling(12, min_periods=1).max() - 1
    rows = []
    for i in range(len(t) - S.N):
        pa = S.window(t, i, t.index[i].strftime("%Y-%m"), code)
        base = S.run(N0, pa)
        tr7 = pa.p[-1] * np.prod(1 + pa.d[1:])
        r = dict(country=code, entry=pa.name, dd12=dd12.iloc[i], fwd_min=pa.p.min() - 1,
                 fwd_7y_tr=tr7 - 1, n0_gain=base.net_gain)
        for k, s in PLANS.items():
            x = S.run(s, pa)
            r[f"{k}_gain"] = x.net_gain
            r[f"{k}_vs"] = x.final_equity - base.final_equity
            r[f"{k}_negm"] = x.loan_neg_streak
            r[f"{k}_owe"] = x.worst_loan_equity
        rows.append(r)
    df = pd.DataFrame(rows)
    # 「第一次跌破 20%」：距 12 個月高點 ≤ −20% 的月份中，與前一個同類月份相隔超過 200 天者（同 allin_study）
    d = pd.to_datetime(df.entry)
    cond = df.dd12 <= -0.20
    df["episode"] = np.nan
    df.loc[cond, "episode"] = (d[cond].diff().dt.days > 200).cumsum()
    df["first20"] = False
    df.loc[df[cond].groupby("episode").head(1).index, "first20"] = True
    return df


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for code, g0 in df.groupby("country", sort=False):
        for sample, g in (("全部起點", g0), ("已跌≥20%", g0[g0.dd12 <= -0.2]), ("剛跌破20%（像現在）", g0[g0.first20])):
            if len(g) == 0:
                continue
            for k in PLANS:
                v = g[f"{k}_vs"]
                out.append(dict(國家=NAMES[code], code=code, 樣本=sample, 做法=PLAN_ZH[k], n=len(g),
                                起點=f"{g.entry.iloc[0]}–{g.entry.iloc[-1]}",
                                贏過不借=(v > 0).mean(), 比不借多_中位數=v.median() / W,
                                最差5pct=v.quantile(0.05) / W, 最差=v.min() / W, 最差起點=g.entry.iloc[int(v.argmin())],
                                不借也虧錢=(g.n0_gain < 0).mean(), 借了虧錢=(g[f"{k}_gain"] < 0).mean(),
                                借款倒欠6月以上=(g[f"{k}_negm"] >= 6).mean(), 最多倒欠=g[f"{k}_owe"].min() / W))
    return pd.DataFrame(out)


def main():
    frames = [windows("TW", returns.taiex_monthly())]
    for code in intl_data.COUNTRIES:
        frames.append(windows(code, intl_data.load(code)))
        print(code, len(frames[-1]))
    df = pd.concat(frames, ignore_index=True)
    df.to_csv(S.OUT / "intl_windows.csv", index=False)
    s = summarize(df)
    s.round(3).to_csv(S.OUT / "intl_summary.csv", index=False)
    f = df[df.first20].copy()
    f["國家"] = f.country.map(NAMES)
    cols = ["國家", "entry", "dd12", "fwd_min", "fwd_7y_tr", "lump_vs", "d12_vs", "lump_owe", "lump_negm", "n0_gain"]
    f = f[cols]
    for c in ("lump_vs", "d12_vs", "lump_owe", "n0_gain"):
        f[c] = (f[c] / W).round(1)
    f.round(3).to_csv(S.OUT / "intl_first20.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    print(s[s.樣本 == "全部起點"].drop(columns=["code", "樣本"]).round(2).to_string(index=False))
    print(s[s.樣本 == "剛跌破20%（像現在）"].drop(columns=["code", "樣本"]).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
