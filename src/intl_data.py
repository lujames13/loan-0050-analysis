"""他國股市月資料：換算成「搬到台灣的實質含息報酬」，讓同一套信貸模擬可以直接套用。

為什麼要換算
- 信貸是新台幣 3.88% 固定利率、薪水也是新台幣。南非長年通膨 5–10%、阿根廷動輒每年 50% 以上、日本長期通縮，
  直接拿當地幣別的名目報酬去跟 3.88% 比，會把「通膨」誤當成「股市賺錢」（阿根廷名目報酬幾千倍）。
- 做法：先算各國股市的「實質」報酬（扣掉當地通膨），再加回台灣的通膨 TW_INFLATION。
  意思是「如果台股未來 7 年的實質表現跟某國某段歷史一樣，換成新台幣會是多少」。
- 阿根廷官方 CPI 2007–2015 被竄改、外匯管制期間官方匯率失真，所以改走美元：
  Merval（披索）÷ 美元匯率（管制期間用黑市「藍色美元」），再用美國 CPI 扣通膨。

輸出格式與 returns.taiex_monthly() 相同：index=月份，欄位 close（價格指數）、d（當月配息殖利率）。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
D = ROOT / "data" / "intl"
TW_INFLATION = 0.015          # 台灣 1987–2025 CPI 年增率平均約 1.3–1.5%

# JST 資料到 2020；2021 起用各國年均 CPI 年增率（%，2026 為估計）
CPI_AFTER_2020 = {
    "Japan":   [-0.2, 2.5, 3.2, 2.7, 3.0, 2.0],
    "Germany": [3.1, 6.9, 5.9, 2.2, 2.2, 2.0],
    "France":  [1.6, 5.2, 4.9, 2.0, 1.0, 1.2],
    "Italy":   [1.9, 8.1, 5.7, 1.0, 1.6, 1.5],
    "Spain":   [3.1, 8.4, 3.5, 2.8, 2.7, 2.5],
    "UK":      [2.6, 9.1, 7.3, 2.5, 3.4, 3.0],
}
ZA_DIV_YIELD = 0.035          # 南非大盤長期殖利率粗估（3–4%）
AR_DIV_YIELD = 0.02           # Merval 殖利率粗估
ZA_CPI_AFTER_2025 = 0.035

COUNTRIES = {
    # key: (中文名, 資料說明)
    "US": ("美國", "S&P 500（Shiller 月資料，1871 起，含實際股利與 CPI）"),
    "JP": ("日本", "OECD 日本股價指數（1959 起）＋JST 年殖利率與 CPI"),
    "DE": ("德國", "OECD 德國股價指數（1960 起）＋JST"),
    "FR": ("法國", "OECD 法國股價指數（1955 起）＋JST"),
    "IT": ("義大利", "OECD 義大利股價指數（1957 起）＋JST"),
    "ES": ("西班牙", "OECD 西班牙股價指數（1985 起）＋JST"),
    "GB": ("英國", "OECD 英國股價指數（1957 起）＋JST"),
    "ZA": ("南非", "OECD 南非股價指數（1960 起）＋南非 CPI，殖利率假設 3.5%"),
    "AR": ("阿根廷", "Merval（1996/10 起）換成美元（管制期用藍色美元）、扣美國 CPI，殖利率假設 2%"),
}
JST_NAME = {"JP": "Japan", "DE": "Germany", "FR": "France", "IT": "Italy", "ES": "Spain", "GB": "UK"}


def _monthly_from_annual(years: pd.Series, values: pd.Series, idx: pd.DatetimeIndex, log: bool) -> np.ndarray:
    """年資料（視為年中 7 月的值）內插成月資料，頭尾延伸。"""
    x = pd.to_datetime(dict(year=years.astype(int), month=7, day=1)).map(pd.Timestamp.toordinal).to_numpy()
    y = np.log(values.to_numpy()) if log else values.to_numpy()
    out = np.interp(idx.map(pd.Timestamp.toordinal).to_numpy(), x, y)
    return np.exp(out) if log else out


def _jst(country: str) -> pd.DataFrame:
    j = pd.read_csv(D / "jst_r6_subset.csv")
    j = j[j.country == country].sort_values("year")[["year", "cpi", "eq_dp"]].dropna(subset=["cpi"])
    last = j.iloc[-1]
    rows, cpi = [], last.cpi
    for k, infl in enumerate(CPI_AFTER_2020[country]):
        cpi *= 1 + infl / 100
        rows.append(dict(year=int(last.year) + 1 + k, cpi=cpi, eq_dp=np.nan))
    j = pd.concat([j, pd.DataFrame(rows)], ignore_index=True)
    recent = j.eq_dp.dropna().tail(5).mean()
    j["eq_dp"] = j.eq_dp.fillna(recent)
    return j


def _finish(price: pd.Series, cpi_local: pd.Series, div_yield_annual: pd.Series | float) -> pd.DataFrame:
    """price、cpi_local 為同一月份 index 的序列。回傳 close（搬到台灣的實質價格指數）、d（每月殖利率）。"""
    months = np.arange(len(price))
    tw = (1 + TW_INFLATION) ** (months / 12)
    close = price / cpi_local * cpi_local.iloc[0] * tw
    t = pd.DataFrame({"close": close.to_numpy()}, index=price.index)
    t["d"] = (div_yield_annual if np.isscalar(div_yield_annual) else div_yield_annual.to_numpy()) / 12
    t["r"] = t.close.pct_change()
    t.iloc[0, t.columns.get_loc("d")] = np.nan
    return t


def us() -> pd.DataFrame:
    s = pd.read_csv(D / "us_shiller_monthly.csv", parse_dates=["Date"]).set_index("Date")
    s = s[["SP500", "Dividend", "Consumer Price Index"]].dropna(subset=["SP500", "Consumer Price Index"])
    dy = (s.Dividend / s.SP500).ffill()
    return _finish(s.SP500, s["Consumer Price Index"], dy)


def oecd(code: str) -> pd.DataFrame:
    p = pd.read_csv(D / f"oecd_share_price_{code}.csv", parse_dates=["date"]).set_index("date").iloc[:, 0]
    p = p.dropna()
    j = _jst(JST_NAME[code])
    cpi = pd.Series(_monthly_from_annual(j.year, j.cpi, p.index, log=True), index=p.index)
    dy = pd.Series(_monthly_from_annual(j.year, j.eq_dp, p.index, log=False), index=p.index)
    return _finish(p, cpi, dy)


def za() -> pd.DataFrame:
    p = pd.read_csv(D / "za_share_price_oecd.csv", parse_dates=["date"]).set_index("date").iloc[:, 0]
    # 1965/9 單月 −22% 隔月全數彈回，是資料錯誤：用前後月平均取代
    p.loc["1965-09-01"] = (p.loc["1965-08-01"] + p.loc["1965-10-01"]) / 2
    c = pd.read_csv(D / "za_cpi_semiannual.csv", parse_dates=["date"]).set_index("date").iloc[:, 0]
    last = c.index[-1]
    ext = pd.date_range(last + pd.DateOffset(months=6), p.index[-1] + pd.DateOffset(months=6), freq="6MS")
    c = pd.concat([c, pd.Series(c.iloc[-1] * (1 + ZA_CPI_AFTER_2025) ** (((ext - last).days / 365.25).to_numpy()), index=ext)])
    x = c.index.map(pd.Timestamp.toordinal).to_numpy()
    cpi = pd.Series(np.exp(np.interp(p.index.map(pd.Timestamp.toordinal).to_numpy(), x, np.log(c.to_numpy()))), index=p.index)
    return _finish(p, cpi, ZA_DIV_YIELD)


def ar_usd_fx() -> pd.Series:
    """每月月底美元匯率：官方匯率；外匯管制期間（2011/11–2015/12、2019/9–2025/4）用藍色美元。"""
    off = pd.read_csv(D / "ar_fx_official_bcra.csv")
    off = pd.Series(off.tipo_cambio.to_numpy(), index=pd.to_datetime(off.mes + "-01"))
    blue = pd.read_csv(D / "ar_fx_blue_daily.csv", parse_dates=["fecha"]).set_index("fecha").tipo_cambio
    blue = blue.groupby(blue.index.to_period("M")).last()
    blue.index = blue.index.to_timestamp()
    fx = off.copy()
    for a, b in (("2011-11-01", "2015-12-01"), ("2019-09-01", "2025-04-01")):
        m = (fx.index >= a) & (fx.index <= b)
        fx[m] = blue.reindex(fx.index[m]).to_numpy()
    for dt in blue.index.difference(fx.index):        # 官方資料沒有的最新月份
        fx[dt] = blue[dt]
    return fx.sort_index()


def ar() -> pd.DataFrame:
    m = pd.read_csv(D / "ar_merval_monthly.csv", parse_dates=["fecha"])
    m.index = m.fecha.dt.to_period("M").dt.to_timestamp()
    m = m.cierre
    fx = ar_usd_fx().reindex(m.index)
    usd = (m / fx).dropna()
    s = pd.read_csv(D / "us_shiller_monthly.csv", parse_dates=["Date"]).set_index("Date")["Consumer Price Index"]
    s = s.reindex(usd.index).ffill()
    return _finish(usd, s, AR_DIV_YIELD)


LOADERS = {"US": us, "JP": lambda: oecd("JP"), "DE": lambda: oecd("DE"), "FR": lambda: oecd("FR"),
           "IT": lambda: oecd("IT"), "ES": lambda: oecd("ES"), "GB": lambda: oecd("GB"), "ZA": za, "AR": ar}


def load(code: str) -> pd.DataFrame:
    return LOADERS[code]()


if __name__ == "__main__":
    for k in LOADERS:
        t = load(k)
        yrs = (len(t) - 1) / 12
        tr = (t.close.iloc[-1] / t.close.iloc[0] * np.prod(1 + t.d.fillna(0))) ** (1 / yrs) - 1
        dd = (t.close / t.close.cummax() - 1).min()
        print(f"{k} {t.index[0]:%Y-%m}–{t.index[-1]:%Y-%m} 換算新台幣含息年化 {tr:.1%}，最大跌幅 {dd:.0%}，平均殖利率 {t.d.mean()*12:.1%}")
