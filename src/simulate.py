"""信貸 164 萬投入 0050：各種資金操作 × 各種大跌情境的模擬。

時間軸：t=0 為現在（2026/12，入場價 = 今日收盤 89.95），t=1..84 每月繳款。
價格路徑以「相對 t=0 的倍數」表示，所以歷史情境都假設「完整的一次大跌從今天才開始」，
不扣除 0050 從 10 月高點已跌的 23%（這是使用者要求的最差假設）。

月付金一律由薪水支付（外部現金流），不從投資部位扣；除了「失業」壓力測試。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

import loan
from prices import TODAY_CLOSE, drawdown_episodes, load_monthly

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

N = loan.TERM_MONTHS
NET_CASH = loan.PRINCIPAL - loan.FEE      # 撥款實拿 1,631,000
BUY_COST = 0.001425                        # 券商手續費（未折扣，保守）
SELL_COST = 0.001425 + 0.001               # 手續費 + ETF 證交稅
DEPOSIT_RATE = 0.015                       # 閒置現金活存/定存年利率
RESERVE_MONTHS = 12


# ---------------------------------------------------------------- 價格情境
@dataclass
class Scenario:
    name: str
    group: str
    path: np.ndarray            # 長度 N+1，path[0] = 1


def _extend(rel: np.ndarray) -> np.ndarray:
    """歷史資料不足 84 個月時，之後假設價格持平（不漲）。"""
    if len(rel) >= N + 1:
        return rel[: N + 1]
    return np.concatenate([rel, np.full(N + 1 - len(rel), rel[-1])])


def historical_replays(m: pd.DataFrame) -> list[Scenario]:
    """從每個歷史高點開始重演（用月均價），把它當成從今天開始。"""
    eps = drawdown_episodes(m, 0.15)
    out = []
    labels = {
        "2004-03": "2004 選舉/升息", "2006-05": "2006 修正", "2007-07": "2007 次貸初跌",
        "2007-10": "2008 金融海嘯", "2015-04": "2015 股災", "2018-01": "2018 貿易戰",
        "2020-01": "2020 新冠", "2021-01": "2021 疫情升溫", "2022-01": "2022 升息熊市",
        "2024-07": "2024 AI 修正", "2025-01": "2025 關稅", "2026-06": "2026 本波（再跌約19%後持平）",
    }
    for _, e in eps.iterrows():
        key = e.peak_date.strftime("%Y-%m")
        if key not in labels:
            continue
        seg = m.loc[e.peak_date:, "avg"].to_numpy()
        # 用月均價會低估跌幅：把谷底那個月換成月最低價，路徑才能反映真正的最深點
        seg = seg.copy()
        ti = (e.trough_date.year - e.peak_date.year) * 12 + e.trough_date.month - e.peak_date.month
        seg[ti] = m.loc[e.trough_date, "low"]
        rel = seg / m.loc[e.peak_date, "high"]
        rel = np.concatenate([[1.0], rel[1:]])
        out.append(Scenario(labels[key], "歷史重演", _extend(rel)))
    return out


def synthetic(name: str, depth: float, months_down: int, final: float) -> Scenario:
    """先以等比速度跌到 1+depth（months_down 個月），再等比回升到第 84 個月的 1+final。"""
    p = np.empty(N + 1)
    lo = 1 + depth
    for t in range(N + 1):
        if t <= months_down:
            p[t] = lo ** (t / months_down)
        else:
            k = (t - months_down) / (N - months_down)
            p[t] = lo * ((1 + final) / lo) ** k
    return Scenario(name, "壓力測試", p)


def stress_scenarios() -> list[Scenario]:
    return [
        synthetic("台股 1990 型：-80%，8 個月見底，7 年後仍 -50%", -0.80, 8, -0.50),
        synthetic("台股 2000 型：-67%，20 個月見底，7 年後 -30%", -0.67, 20, -0.30),
        synthetic("日本失落型：-60%，30 個月見底，7 年後仍 -50%", -0.60, 30, -0.50),
        synthetic("腰斬不回：-50%，12 個月見底，7 年後仍 -40%", -0.50, 12, -0.40),
        synthetic("慢牛：從今天起年化 +6%", 0.0, 1, 1.06 ** 7 - 1),
    ]


def rolling_windows(m: pd.DataFrame) -> list[Scenario]:
    """所有可取得完整 84 個月的起點（2003/6～2019/11），以月均價計。"""
    avg = m["avg"].to_numpy()
    out = []
    for s in range(len(avg) - N):
        out.append(Scenario(m.index[s].strftime("%Y-%m"), "滾動視窗", avg[s : s + N + 1] / avg[s]))
    return out


# ---------------------------------------------------------------- 資金操作
@dataclass
class Result:
    strategy: str
    scenario: str
    group: str
    final_value: float          # 第 84 期（貸款已還完）持有的 0050 + 現金
    net_gain: float             # final_value − 自掏腰包總額
    worst_equity: float         # 任一時點「全部賣掉並清償貸款（含違約金）」後的淨值最小值
    worst_equity_month: int
    worst_paper_loss_pct: float # 持股市值相對投入成本的最大跌幅
    equity_m25: float           # 第 25 期（綁約結束）賣掉還清後淨值
    jobloss_final: float = math.nan     # 在谷底失業 12 個月（月付金改由投資部位支付）
    jobloss_forced_sell: float = 0.0    # 失業期間被迫在低檔賣出的金額
    invested_frac: list = field(default_factory=list)


STRATEGIES = {
    "S1 一次全押": "lump",
    "S2 留12期預備金其餘全押": "reserve",
    "S3 分12個月投入": "dca12",
    "S4 分24個月投入": "dca24",
    "S5 跌深加碼(1/3、-20%、-40%)": "pyramid",
    "S6 不借錢，每月定額22,326": "noloan",
}


def run(strategy: str, sc: Scenario, sched: loan.Schedule, div_yield: float = 0.0,
        jobloss_at: int | None = None) -> Result:
    kind = STRATEGIES[strategy]
    price = sc.path * TODAY_CLOSE
    pay = sched.payments
    bal = sched.balance
    dep_m = (1 + DEPOSIT_RATE) ** (1 / 12) - 1
    div_m = div_yield / 12

    shares = 0.0
    cost = 0.0
    is_loan = kind != "noloan"
    cash = NET_CASH if is_loan else 0.0
    out_of_pocket = 0.0
    forced = 0.0
    pyramid_left = 3
    equities = []
    paper = []

    def buy(amount: float, t: int):
        nonlocal shares, cash, cost
        amount = min(amount, cash)
        if amount <= 0:
            return
        shares += amount * (1 - BUY_COST) / price[t]
        cost += amount
        cash -= amount

    for t in range(N + 1):
        div_cash = 0.0
        if t > 0:
            cash *= 1 + dep_m
            div_cash = shares * price[t] * div_m     # 配息，於本月投入規則後全數再投入
            cash += div_cash
            # 月付金
            if is_loan:
                need = pay[t - 1]
                jobless = jobloss_at is not None and jobloss_at <= t < jobloss_at + 12
                if jobless:
                    use = min(cash, need)
                    cash -= use
                    short = need - use
                    if short > 0:
                        sell_sh = short / (price[t] * (1 - SELL_COST))
                        sell_sh = min(sell_sh, shares)
                        if shares > 0:
                            cost *= 1 - sell_sh / shares
                        shares -= sell_sh
                        forced += short
                else:
                    out_of_pocket += need
            else:
                out_of_pocket += loan.QUOTED_PAYMENT
                cash += loan.QUOTED_PAYMENT

        # 投入規則
        if kind == "lump" and t == 0:
            buy(cash, t)
        elif kind == "reserve" and t == 0:
            buy(cash - RESERVE_MONTHS * pay[0], t)
        elif kind == "dca12" and t < 12:
            buy(NET_CASH / 12, t)
        elif kind == "dca24" and t < 24:
            buy(NET_CASH / 24, t)
        elif kind == "pyramid":
            tranche = NET_CASH / 3
            if t == 0:
                buy(tranche, t); pyramid_left = 2
            if pyramid_left == 2 and price[t] <= 0.8 * TODAY_CLOSE:
                buy(tranche, t); pyramid_left = 1
            if pyramid_left == 1 and price[t] <= 0.6 * TODAY_CLOSE:
                buy(cash, t); pyramid_left = 0
            if t == 24 and pyramid_left > 0:
                buy(cash, t); pyramid_left = 0
        elif kind == "noloan" and t > 0:
            buy(cash, t)
        if t > 0 and div_m > 0:
            buy(div_cash, t)

        mv = shares * price[t]
        if is_loan:
            debt = bal[t] * (1 + loan.prepay_penalty_rate(t + 1)) if t < N else 0.0
        else:
            debt = 0.0
        equities.append(mv * (1 - SELL_COST) + cash - debt)
        paper.append(mv / cost - 1 if cost > 0 else 0.0)

    eq = np.array(equities)
    wm = int(eq.argmin())
    return Result(
        strategy, sc.name, sc.group,
        final_value=eq[-1], net_gain=eq[-1] - out_of_pocket,
        worst_equity=eq[wm], worst_equity_month=wm,
        worst_paper_loss_pct=min(paper), equity_m25=eq[25],
        jobloss_forced_sell=forced,
    )


def simulate_all(scenarios, sched, div_yield=0.0) -> pd.DataFrame:
    rows = []
    for sc in scenarios:
        trough = int(np.argmin(sc.path))
        for s in STRATEGIES:
            r = run(s, sc, sched, div_yield)
            if STRATEGIES[s] != "noloan":
                j = run(s, sc, sched, div_yield, jobloss_at=max(trough, 1))
                r.jobloss_final = j.final_value
                r.jobloss_forced_sell = j.jobloss_forced_sell
            rows.append(r.__dict__)
    df = pd.DataFrame(rows).drop(columns=["invested_frac"])
    return df


def main():
    OUT.mkdir(exist_ok=True)
    m = load_monthly()
    sched = loan.schedule()

    # 1. 歷史大跌表
    eps = drawdown_episodes(m, 0.15)
    eps.to_csv(OUT / "drawdown_episodes.csv", index=False)

    # 2. 利率上升敏感度
    rows = []
    for shock in (0, 0.005, 0.01, 0.02):
        s = loan.schedule(loan.rate_shock_path(shock))
        rows.append(dict(rate=loan.ANNUAL_RATE + shock, payment_after=s.payments[-1],
                         total_interest=sum(s.interest)))
    pd.DataFrame(rows).to_csv(OUT / "rate_shock.csv", index=False)

    # 3. 情境模擬
    scen = historical_replays(m) + stress_scenarios()
    for dy, tag in ((0.0, "nodiv"), (0.025, "div2.5")):
        simulate_all(scen, sched, dy).to_csv(OUT / f"scenarios_{tag}.csv", index=False)
        simulate_all(rolling_windows(m), sched, dy).to_csv(OUT / f"rolling_{tag}.csv", index=False)

    # 4. 情境路徑
    pd.DataFrame({sc.name: sc.path for sc in scen}).to_csv(OUT / "scenario_paths.csv", index_label="month")
    print("done")


if __name__ == "__main__":
    main()
