"""月報酬序列：價格報酬 + 配息殖利率。

兩個來源：
1. 加權指數月收盤 1987/1–2026/12（data/taiex_monthly_close.csv，Goodinfo 各月份漲跌統計表抄錄，
   與證交所 Fact Book 月均價表交叉核對過）。用來當 0050 的長期代理，涵蓋 1990、2000 兩次大崩盤。
2. 0050 實際配息（data/0050_dividends.csv，Goodinfo 股利政策表）：每次配息的殖利率 = 現金股利 / 除息前股價，
   落在除息月份。2005 年以前（0050 尚未配息、或只有加權指數）用年殖利率 PRE_2005_YIELD 平均攤到每月。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PRE_2005_YIELD = 0.025     # 1987–2004 大盤殖利率的粗估
FUTURE_YIELD = 0.025       # 合成壓力情境、或歷史資料用完之後的假設殖利率


def dividend_yield_by_month() -> pd.Series:
    d = pd.read_csv(ROOT / "data" / "0050_dividends.csv")
    d["y"] = d.cash_dividend / d.price_before_ex
    d["date"] = pd.to_datetime(dict(year=d.ex_year, month=d.ex_month, day=1))
    return d.groupby("date").y.sum()


def taiex_monthly() -> pd.DataFrame:
    """index=月份，欄位 close、r（當月價格報酬）、d（當月配息殖利率）。第一列 r、d 為 NaN。"""
    t = pd.read_csv(ROOT / "data" / "taiex_monthly_close.csv")
    t["date"] = pd.to_datetime(dict(year=t.year, month=t.month, day=1))
    t = t.set_index("date")[["close"]]
    t["r"] = t.close.pct_change()
    divs = dividend_yield_by_month()
    t["d"] = 0.0
    t.loc[t.index < "2005-01-01", "d"] = PRE_2005_YIELD / 12
    for dt, y in divs.items():
        if dt in t.index:
            t.loc[dt, "d"] = y
    t.iloc[0, t.columns.get_loc("d")] = np.nan
    return t


def dividends_for_dates(dates: pd.DatetimeIndex) -> np.ndarray:
    """0050 歷史重演用：給一串月份，回傳每月配息殖利率（2005 前用 PRE_2005_YIELD/12）。"""
    divs = dividend_yield_by_month()
    out = np.zeros(len(dates))
    for i, dt in enumerate(dates):
        if dt < pd.Timestamp("2005-01-01"):
            out[i] = PRE_2005_YIELD / 12
        else:
            out[i] = divs.get(dt, 0.0)
    return out


if __name__ == "__main__":
    t = taiex_monthly()
    print(t.tail())
    print("年化價格報酬", (t.close.iloc[-1] / t.close.iloc[0]) ** (12 / (len(t) - 1)) - 1)
    print("平均年殖利率", t.d.mean() * 12)
