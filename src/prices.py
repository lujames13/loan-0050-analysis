"""讀取證交所 0050 月資料並做分割還原。

- 資料來源：證交所 FMSRFK（個股月成交資訊：月最高、最低、加權平均價），2003/6 起。
- 0050 於 2025/6 進行 1 拆 4 分割：2025/6 以前的價格全部 ÷4。
  2025/6 當月混合分割前後價格，最高價 ÷4，最低價為分割後價格，平均價以 (高+低)/2 近似。
- 2026/12 只到 12/17，平均價用當月收盤價平均，今天收盤 89.95 作為「現在」的入場價。
- 價格未含息（證交所原始價）。配息另以固定年殖利率參數處理。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SPLIT = 4
TODAY_CLOSE = 89.95


def load_monthly() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "0050_monthly_twse.csv")
    pre = (df.year < 2025) | ((df.year == 2025) & (df.month < 6))
    df.loc[pre, ["high", "low", "avg"]] /= SPLIT
    jun = (df.year == 2025) & (df.month == 6)
    df.loc[jun, "high"] /= SPLIT
    df.loc[jun, "avg"] = (df.loc[jun, "high"] + df.loc[jun, "low"]) / 2

    daily = pd.read_csv(ROOT / "data" / "0050_daily_2026-12.csv")
    dec = pd.DataFrame([{
        "year": 2026, "month": 12,
        "high": daily.high.max(), "low": daily.low.min(), "avg": daily.close.mean(),
    }])
    df = pd.concat([df, dec], ignore_index=True)
    df["date"] = pd.to_datetime(dict(year=df.year, month=df.month, day=1))
    return df.set_index("date")[["high", "low", "avg"]]


def drawdown_episodes(df: pd.DataFrame, min_dd: float = 0.15) -> pd.DataFrame:
    """以月高/月低找出歷次跌幅 >= min_dd 的修正：高點→最低點、回到前高所需月數。"""
    rows = []
    peak_val, peak_date = df.high.iloc[0], df.index[0]
    trough_val, trough_date = peak_val, peak_date
    in_dd = False
    for date, r in df.iterrows():
        if r.high > peak_val:
            if in_dd and 1 - trough_val / peak_val >= min_dd:
                rows.append((peak_date, peak_val, trough_date, trough_val, date))
            peak_val, peak_date = r.high, date
            trough_val, trough_date = r.high, date
            in_dd = False
            continue
        if r.low < trough_val:
            trough_val, trough_date = r.low, date
            in_dd = True
    if in_dd and 1 - trough_val / peak_val >= min_dd:
        rows.append((peak_date, peak_val, trough_date, trough_val, None))
    out = pd.DataFrame(rows, columns=["peak_date", "peak", "trough_date", "trough", "recovered_date"])
    out["drawdown"] = out.trough / out.peak - 1
    out["months_to_trough"] = [
        (t.year - p.year) * 12 + t.month - p.month for p, t in zip(out.peak_date, out.trough_date)
    ]
    out["months_to_recover"] = [
        None if r is None or pd.isna(r) else (r.year - p.year) * 12 + r.month - p.month
        for p, r in zip(out.peak_date, out.recovered_date)
    ]
    return out


if __name__ == "__main__":
    m = load_monthly()
    print(m.tail(3))
    print(drawdown_episodes(m).to_string())
