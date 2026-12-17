"""要不要借信貸 164 萬投入 0050：用使用者實際現金流模擬「借」與「不借」。

時間軸：t=0 為現在（2026/12，0050 收盤 89.95），t=1..84 為每月。
每條價格路徑以「相對 t=0 的倍數」表示：歷史重演都假設「完整的一次大跌從今天才開始」。

使用者條件（2026-12-17 提供）
- 已持有 0050 約 30 萬、現金 20 萬（當預備金，活存利率 DEPOSIT_RATE）。
- 每月可投資 MONTHLY_BUDGET（4–5 萬，取 4.5 萬）。借錢時月付金 22,326 從這筆預算先扣，剩下的才定額。
- 失業測試：12 個月沒收入，生活費 LIVING_COST 與月付金先動用現金、不夠才賣股。

策略
- N0 不借：每月預算全部定額 0050。
- N2 不借＋正二：每月預算九成 0050、一成 0050 正二。
- 借款 × 投入方式（一次全押／分 12 月／分 24 月）× 第 25 期後的走法：
  hold 繳滿 84 期；exit 第 25 期若 0050 低於進場價就賣股結清貸款（第 25 期起免違約金）；
  prepay 第 25 期起每月餘錢優先提前還本金，還清後全部回到定額。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import loan
import returns
from prices import TODAY_CLOSE, drawdown_episodes, load_monthly

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results"

N = loan.TERM_MONTHS
NET_CASH = loan.PRINCIPAL - loan.FEE      # 撥款實拿 1,631,000
BUY_COST = 0.001425
SELL_COST = 0.001425 + 0.001
DEPOSIT_RATE = 0.015
MONTHLY_BUDGET = 45_000
EXISTING_0050 = 300_000
EXISTING_CASH = 200_000
LIVING_COST = 10_000
L2_FRACTION = 0.10
L2_FEE = 0.01               # 正二每年內扣費用＋期貨轉倉成本的粗估
L2_BASE_VAR = 0.20 ** 2 / 12  # 正二每日再平衡耗損：月變異數下限（年化波動 20%）
PAY = loan.payment(loan.PRINCIPAL, loan.ANNUAL_RATE, N)


@dataclass
class Path_:
    name: str
    group: str
    p: np.ndarray       # 0050 相對價格，長度 N+1，p[0]=1
    d: np.ndarray       # 每月配息殖利率，長度 N+1，d[0]=0
    _l2: np.ndarray | None = None

    @property
    def l2(self) -> np.ndarray:
        if self._l2 is None:
            self._l2 = l2_path(self.p)
        return self._l2


def l2_path(p: np.ndarray) -> np.ndarray:
    """0050 正二相對價格：每月 2 倍對數報酬，扣每日再平衡耗損與費用。
    耗損 ≈ 月內日報酬變異數；用 max(基準, 0.5×當月報酬²) 近似大跌月份的高波動。"""
    out = np.empty_like(p)
    out[0] = 1.0
    for t in range(1, len(p)):
        r = p[t] / p[t - 1] - 1
        var = max(L2_BASE_VAR, 0.5 * r * r)
        lr = 2 * math.log(max(1 + r, 1e-6)) - var - L2_FEE / 12
        out[t] = out[t - 1] * math.exp(lr)
    return out


STRATEGIES = {
    "N0 不借，每月全買0050": dict(loan=False, l2=0.0),
    "N2 不借，一成買正二": dict(loan=False, l2=L2_FRACTION),
}
for dep_key, dep_name in (("lump", "一次全押"), ("dca12", "分12月"), ("dca24", "分24月")):
    for post, post_name in (("hold", "繳滿"), ("exit", "第25期跌就結清"), ("prepay", "第25期起提前還")):
        STRATEGIES[f"借・{dep_name}・{post_name}"] = dict(loan=True, l2=0.0, deploy=dep_key, post=post)


@dataclass
class Result:
    strategy: str
    path: str
    group: str
    final_equity: float     # 第 84 期淨資產（全部賣掉、還清貸款後）
    contributed: float      # 自己投入的錢：50 萬起始資產 + 每月預算累計
    net_gain: float
    worst_equity_gap: float  # 期間「淨資產 − 已投入」的最小值（帳面最慘時虧多少）
    worst_month: int
    max_under_streak: int    # 淨資產低於已投入的最長連續月數
    worst_loan_equity: float  # 借款部位最低淨值：借來買的股票市值＋未投入貸款現金－剩餘本金（不含違約金）
    loan_neg_streak: int      # 借款部位倒欠（上式 < 0）的最長連續月數
    loan_paid_off_month: int  # 貸款結清的月份（沒借為 0）
    forced_sell: float = 0.0
    equity_path: np.ndarray | None = None


def run(strategy: str, path: Path_, jobloss_at: int | None = None,
        budget: float = MONTHLY_BUDGET, keep_path: bool = False) -> Result:
    cfg = STRATEGIES[strategy]
    p = path.p * TODAY_CLOSE
    lp = path.l2 * 10.0          # 正二價格水準不重要，用 10 起算
    dep_m = (1 + DEPOSIT_RATE) ** (1 / 12) - 1
    r_m = loan.ANNUAL_RATE / 12

    sh = EXISTING_0050 / p[0]            # 既有 0050（不計買進成本）
    sh_loan = 0.0                         # 其中用貸款買的股數
    l2 = 0.0
    reserve = float(EXISTING_CASH)
    loan_cash = NET_CASH if cfg["loan"] else 0.0
    bal = float(loan.PRINCIPAL) if cfg["loan"] else 0.0
    contributed = EXISTING_0050 + EXISTING_CASH
    forced = 0.0
    paid_off = 0
    eq_gap, streak, max_streak = [], 0, 0
    loan_eq, lstreak, max_lstreak = [], 0, 0

    def buy(amount: float, t: int, frac_l2: float = 0.0, from_loan: bool = False):
        nonlocal sh, l2, sh_loan
        if amount <= 0:
            return
        a2 = amount * frac_l2
        q = (amount - a2) * (1 - BUY_COST) / p[t]
        sh += q
        if from_loan:
            sh_loan += q
        l2 += a2 * (1 - BUY_COST) / lp[t]

    def sell_0050(amount: float, t: int) -> float:
        """賣出換得 amount 現金（不夠就全賣，先賣 0050 再賣正二），回傳實得現金。"""
        nonlocal sh, l2, sh_loan
        got = 0.0
        need_sh = amount / (p[t] * (1 - SELL_COST))
        s = min(need_sh, sh)
        if sh > 0:
            sh_loan *= 1 - s / sh
        sh -= s
        got += s * p[t] * (1 - SELL_COST)
        if got < amount - 1e-6 and l2 > 0:
            need = (amount - got) / (lp[t] * (1 - SELL_COST))
            s2 = min(need, l2)
            l2 -= s2
            got += s2 * lp[t] * (1 - SELL_COST)
        return got

    deploy = cfg.get("deploy")
    post = cfg.get("post")
    if deploy == "lump":
        buy(loan_cash, 0, from_loan=True); loan_cash = 0.0

    for t in range(0, N + 1):
        if t > 0:
            reserve *= 1 + dep_m
            loan_cash *= 1 + dep_m
            div = sh * p[t] * path.d[t]
            div_loan = sh_loan * p[t] * path.d[t]
            jobless = jobloss_at is not None and jobloss_at <= t < jobloss_at + 12
            income = 0.0 if jobless else budget
            contributed += income
            need = LIVING_COST if jobless else 0.0
            pay = 0.0
            if bal > 0:
                interest = bal * r_m
                pay = min(PAY, bal + interest)
                bal = bal + interest - pay
                if bal < 1:
                    bal = 0.0
                    paid_off = paid_off or t
            surplus = income - pay - need
            if surplus < 0:                       # 失業：先用預備金，再用還沒投入的貸款現金，最後賣股
                use = min(reserve, -surplus); reserve -= use; surplus += use
                use = min(loan_cash, -surplus); loan_cash -= use; surplus += use
                if surplus < 0:
                    got = sell_0050(-surplus, t); forced += got; surplus += got
                surplus = max(surplus, 0.0)
            # 第 25 期後的走法
            if t == 25 and post == "exit" and bal > 0 and p[t] < p[0]:
                payoff = bal
                use = min(loan_cash, payoff); loan_cash -= use; payoff -= use
                if payoff > 0:
                    payoff -= sell_0050(payoff, t)
                if payoff > 0:                    # 股票不夠：用預備金
                    use = min(reserve, payoff); reserve -= use; payoff -= use
                bal = max(payoff, 0.0)
                if bal == 0:
                    paid_off = t
            if t >= 25 and post == "prepay" and bal > 0 and surplus > 0:
                extra = min(surplus, bal); bal -= extra; surplus -= extra
                if bal < 1:
                    bal = 0.0; paid_off = t
            buy(surplus, t, cfg["l2"])
            buy(div - div_loan, t)                # 配息再投入 0050
            buy(div_loan, t, from_loan=True)
        # 貸款現金分批投入
        if deploy in ("dca12", "dca24"):
            k = 12 if deploy == "dca12" else 24
            if t < k:
                amt = min(NET_CASH / k, loan_cash)
                buy(amt, t, from_loan=True); loan_cash -= amt
            elif t == k and loan_cash > 0:      # 利息累積的零頭
                buy(loan_cash, t, from_loan=True); loan_cash = 0.0

        penalty = loan.prepay_penalty_rate(t + 1) if t < 24 else 0.0
        equity = (sh * p[t] + l2 * lp[t]) * (1 - SELL_COST) + reserve + loan_cash - bal * (1 + penalty)
        gap = equity - contributed
        eq_gap.append(gap)
        streak = streak + 1 if gap < 0 else 0
        max_streak = max(max_streak, streak)
        if cfg["loan"]:
            le = sh_loan * p[t] * (1 - SELL_COST) + loan_cash - bal
            loan_eq.append(le)
            lstreak = lstreak + 1 if le < 0 else 0
            max_lstreak = max(max_lstreak, lstreak)

    g = np.array(eq_gap)
    wm = int(g.argmin())
    final_eq = g[-1] + contributed
    return Result(strategy, path.name, path.group, final_eq, contributed, g[-1], g[wm], wm,
                  max_streak, min(loan_eq) if loan_eq else 0.0, max_lstreak,
                  paid_off, forced, g if keep_path else None)


# ---------------------------------------------------------------- 價格路徑
def _extend(rel: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """歷史資料不足 84 個月時，之後價格持平、配息用 FUTURE_YIELD。"""
    if len(rel) >= N + 1:
        return rel[: N + 1], d[: N + 1]
    k = N + 1 - len(rel)
    return (np.concatenate([rel, np.full(k, rel[-1])]),
            np.concatenate([d, np.full(k, returns.FUTURE_YIELD / 12)]))


def replays_0050(m: pd.DataFrame) -> list[Path_]:
    """0050 本身的歷次大跌（2003 起，月均價，谷底月換成月最低價），從高點那個月開始重演。"""
    eps = drawdown_episodes(m, 0.15)
    labels = {
        "2007-10": "2008 金融海嘯（0050）", "2015-04": "2015 股災", "2018-01": "2018 貿易戰",
        "2020-01": "2020 新冠", "2022-01": "2022 升息熊市", "2025-01": "2025 關稅",
        "2026-06": "2026 本波（再跌約19%後持平）",
    }
    out = []
    for _, e in eps.iterrows():
        key = e.peak_date.strftime("%Y-%m")
        if key not in labels:
            continue
        seg = m.loc[e.peak_date:, "avg"].to_numpy().copy()
        ti = (e.trough_date.year - e.peak_date.year) * 12 + e.trough_date.month - e.peak_date.month
        seg[ti] = m.loc[e.trough_date, "low"]
        rel = seg / m.loc[e.peak_date, "high"]
        rel = np.concatenate([[1.0], rel[1:]])
        dates = m.loc[e.peak_date:].index
        d = returns.dividends_for_dates(dates)
        d[0] = 0.0
        rel, d = _extend(rel, d)
        out.append(Path_(labels[key], "歷史重演", rel, d))
    return out


def replays_taiex(t: pd.DataFrame) -> list[Path_]:
    """加權指數的大崩盤（0050 成立前），從高點月收盤開始重演。"""
    picks = {"1990-01": "1990 台股泡沫（加權 -78%）", "1997-07": "1997 亞洲金融風暴（加權）",
             "2000-02": "2000 網路泡沫（加權 -66%）"}
    out = []
    for start, name in picks.items():
        seg = t.loc[start:]
        rel = (seg.close / seg.close.iloc[0]).to_numpy()
        d = seg.d.to_numpy().copy(); d[0] = 0.0
        rel, d = _extend(rel, d)
        out.append(Path_(name, "歷史重演", rel, d))
    return out


def synthetic(name: str, depth: float, months_down: int, final: float) -> Path_:
    p = np.empty(N + 1)
    lo = 1 + depth
    for t in range(N + 1):
        if t <= months_down:
            p[t] = lo ** (t / months_down)
        else:
            k = (t - months_down) / (N - months_down)
            p[t] = lo * ((1 + final) / lo) ** k
    d = np.full(N + 1, returns.FUTURE_YIELD / 12); d[0] = 0.0
    return Path_(name, "壓力測試", p, d)


def stress_paths() -> list[Path_]:
    return [
        synthetic("日本失落型：-60%，30 個月見底，7 年後仍 -50%", -0.60, 30, -0.50),
        synthetic("腰斬不回：-50%，12 個月見底，7 年後仍 -40%", -0.50, 12, -0.40),
        synthetic("慢牛：年化 +6%", 0.0, 1, 1.06 ** 7 - 1),
    ]


def window(t: pd.DataFrame, i: int, name: str, group: str) -> Path_:
    seg = t.iloc[i: i + N + 1]
    rel = (seg.close / seg.close.iloc[0]).to_numpy()
    d = seg.d.to_numpy().copy(); d[0] = 0.0
    return Path_(name, group, rel, d)


def conditional_windows(t: pd.DataFrame, dd: float = 0.20, lookback: int = 12) -> list[Path_]:
    """條件樣本：月收盤已比「過去 lookback 個月最高收盤」低 dd 以上的月份進場（且後面還有完整 84 個月）。
    用近 12 個月高點而不是歷史最高，因為加權指數 1990 的高點到 2017 年才收復，用歷史最高會把 27 年都算成「大跌中」。
    這比較接近現在的處境：0050 兩個月內從高點跌了兩成多。"""
    peak = t.close.rolling(lookback, min_periods=1).max()
    under = t.close / peak - 1
    out = []
    for i in range(len(t) - N):
        if under.iloc[i] <= -dd:
            out.append(window(t, i, t.index[i].strftime("%Y-%m"), f"條件：已跌≥{int(dd*100)}%進場"))
    return out


def all_windows(t: pd.DataFrame) -> list[Path_]:
    return [window(t, i, t.index[i].strftime("%Y-%m"), "全部歷史起點") for i in range(len(t) - N)]


def bootstrap_paths(t: pd.DataFrame, n: int = 10_000, block: int = 12, seed: int = 7) -> list[Path_]:
    """區塊抽樣蒙地卡羅：每次抽連續 12 個月的（價格報酬、配息）接起來，共 84 個月。"""
    r = t.r.to_numpy()[1:]
    d = t.d.to_numpy()[1:]
    L = len(r)
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        idx = []
        while len(idx) < N:
            s = rng.integers(0, L)
            idx.extend(((s + np.arange(block)) % L).tolist())
        idx = np.array(idx[:N])
        p = np.concatenate([[1.0], np.cumprod(1 + r[idx])])
        dd_ = np.concatenate([[0.0], d[idx]])
        out.append(Path_(f"bs{k}", "蒙地卡羅", p, dd_))
    return out


# ---------------------------------------------------------------- 彙整
def simulate(paths: list[Path_], jobloss: bool = False, budget: float = MONTHLY_BUDGET) -> pd.DataFrame:
    rows = []
    for path in paths:
        trough = max(int(np.argmin(path.p)), 1)
        base = run("N0 不借，每月全買0050", path, budget=budget)
        for s in STRATEGIES:
            r = run(s, path, budget=budget)
            row = {k: v for k, v in r.__dict__.items() if k != "equity_path"}
            row["vs_no_loan"] = r.final_equity - base.final_equity
            if jobloss:
                j = run(s, path, jobloss_at=trough, budget=budget)
                row["jobloss_net_gain"] = j.net_gain
                row["jobloss_forced_sell"] = j.forced_sell
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, label: str) -> pd.DataFrame:
    g = df.groupby("strategy", sort=False)
    out = pd.DataFrame({
        "sample": label,
        "n": g.size(),
        "p_loss_7y": g.net_gain.apply(lambda x: (x < 0).mean()),
        "p_worse_than_no_loan": g.vs_no_loan.apply(lambda x: (x < -1).mean()),
        "p_underwater_6m": g.max_under_streak.apply(lambda x: (x >= 6).mean()),
        "p_loan_negative_6m": g.loan_neg_streak.apply(lambda x: (x >= 6).mean()),
        "median_worst_loan_equity": g.worst_loan_equity.median(),
        "p5_worst_loan_equity": g.worst_loan_equity.quantile(0.05),
        "median_net_gain": g.net_gain.median(),
        "p5_net_gain": g.net_gain.quantile(0.05),
        "median_vs_no_loan": g.vs_no_loan.median(),
        "p5_vs_no_loan": g.vs_no_loan.quantile(0.05),
        "worst_gap": g.worst_equity_gap.min(),
    })
    return out.reset_index()


def main():
    OUT.mkdir(exist_ok=True)
    m = load_monthly()
    t = returns.taiex_monthly()

    drawdown_episodes(m, 0.15).to_csv(OUT / "drawdown_episodes.csv", index=False)
    rows = []
    for shock in (0, 0.005, 0.01, 0.02):
        s = loan.schedule(loan.rate_shock_path(shock))
        rows.append(dict(rate=loan.ANNUAL_RATE + shock, payment_after=s.payments[-1],
                         total_interest=sum(s.interest)))
    pd.DataFrame(rows).to_csv(OUT / "rate_shock.csv", index=False)

    # 1. 情境（確定性路徑），含失業測試
    scen = replays_taiex(t) + replays_0050(m) + stress_paths()
    simulate(scen, jobloss=True).to_csv(OUT / "scenarios.csv", index=False)
    pd.DataFrame({sc.name: sc.p for sc in scen}).to_csv(OUT / "scenario_paths.csv", index_label="month")

    # 2. 機率：條件樣本、全部歷史起點、蒙地卡羅
    cond = conditional_windows(t, 0.20)
    allw = all_windows(t)
    boot = bootstrap_paths(t)
    parts = []
    for paths, label in ((cond, "條件：已跌≥20%進場"), (allw, "全部歷史起點"), (boot, "蒙地卡羅（區塊抽樣）")):
        df = simulate(paths)
        df.to_csv(OUT / f"prob_{label.split('：')[0].split('（')[0]}.csv", index=False)
        parts.append(summarize(df, label))
    pd.concat(parts).to_csv(OUT / "prob_summary.csv", index=False)

    starts = [p.name for p in cond]
    pd.Series(starts, name="entry_month").to_csv(OUT / "conditional_entries.csv", index=False)
    print("條件樣本進場月數", len(cond), "首尾", starts[0], starts[-1])
    print("done")


if __name__ == "__main__":
    main()
