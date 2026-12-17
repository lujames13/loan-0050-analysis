"""台新信貸本利平均攤還模型。

條件（使用者 2026-12-17 提供）：
- 本金 1,640,000，年利率 3.88%（固定 2.14% + 浮動 1.74%，每年 3/6/9 月 22 日調整）
- 月繳 22,326 → 回推期數 84 期（7 年）
- 手續費 9,000（從撥款扣除）
- 綁約 24 個月：1–12 月提前清償違約金 3%，13–24 月 2.75%（以本金計）
"""
from __future__ import annotations

from dataclasses import dataclass

PRINCIPAL = 1_640_000
ANNUAL_RATE = 0.0388
FIXED_PART = 0.0214
FLOAT_PART = 0.0174
TERM_MONTHS = 84
FEE = 9_000
QUOTED_PAYMENT = 22_326


def payment(principal: float, annual_rate: float, n: int) -> float:
    r = annual_rate / 12
    if r == 0:
        return principal / n
    return principal * r / (1 - (1 + r) ** -n)


def prepay_penalty_rate(month: int) -> float:
    """month = 已繳期數後要結清的那個月（1 起算）。"""
    if month <= 12:
        return 0.03
    if month <= 24:
        return 0.0275
    return 0.0


@dataclass
class Schedule:
    payments: list[float]          # 第 t 期月付金 (t=1..84)
    interest: list[float]
    principal_paid: list[float]
    balance: list[float]           # 第 t 期繳完後剩餘本金；balance[0] = 初始本金


def schedule(rate_path: list[float] | None = None) -> Schedule:
    """rate_path[t-1] = 第 t 期適用的年利率。利率變動時以剩餘期數重新攤還（銀行常見做法）。"""
    if rate_path is None:
        rate_path = [ANNUAL_RATE] * TERM_MONTHS
    bal = float(PRINCIPAL)
    pays, ints, prins, bals = [], [], [], [bal]
    cur_rate = None
    pay = 0.0
    for t in range(1, TERM_MONTHS + 1):
        rate = rate_path[t - 1]
        if rate != cur_rate:
            cur_rate = rate
            pay = payment(bal, rate, TERM_MONTHS - t + 1)
        i = bal * rate / 12
        p = pay - i
        bal -= p
        pays.append(pay)
        ints.append(i)
        prins.append(p)
        bals.append(max(bal, 0.0))
    return Schedule(pays, ints, prins, bals)


def rate_shock_path(shock: float, first_reset_month: int = 4) -> list[float]:
    """浮動部分在第一次調整日（2027/3/22 約為第 4 期）起上升 shock。"""
    return [ANNUAL_RATE + (shock if t >= first_reset_month else 0) for t in range(1, TERM_MONTHS + 1)]


if __name__ == "__main__":
    s = schedule()
    print(f"月付金 {s.payments[0]:,.0f}（銀行報 {QUOTED_PAYMENT:,}）")
    for t in range(3):
        print(f"第{t+1}期 利息 {s.interest[t]:,.0f} 本金 {s.principal_paid[t]:,.0f}")
    print(f"總利息 {sum(s.interest):,.0f}，加手續費總成本 {sum(s.interest)+FEE:,.0f}")
    for m in (12, 24, 36, 60):
        print(f"第{m}期後剩餘本金 {s.balance[m]:,.0f}")
