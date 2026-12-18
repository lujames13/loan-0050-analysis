"""分批投入方式比較＋歷史上跌破 20%／30% 的頻率。需先跑 allin_study.py。重跑：cd src && python3 staging_study.py"""

import numpy as np, pandas as pd
import simulate as S, loan, returns
from prices import TODAY_CLOSE
N=S.N; W=1e4
def sim(path, plan):
    """plan(t, rel, remaining_frac_of_tranches_state) -> fraction of NET_CASH to invest this month. hold to 84."""
    p=path.p*TODAY_CLOSE; dep_m=(1+S.DEPOSIT_RATE)**(1/12)-1; r_m=loan.ANNUAL_RATE/12
    sh=S.EXISTING_0050/p[0]; sh_loan=0.; reserve=float(S.EXISTING_CASH)
    loan_cash=float(S.NET_CASH) if plan else 0.; bal=float(loan.PRINCIPAL) if plan else 0.
    contributed=S.EXISTING_0050+S.EXISTING_CASH; st={'inv':0.}; gaps=[]; le=[]; ls=0; mls=0
    def buy(a,t,fl=False):
        nonlocal sh,sh_loan
        if a<=0: return
        q=a*(1-S.BUY_COST)/p[t]; sh+=q
        if fl: sh_loan+=q
    for t in range(N+1):
        if t>0:
            reserve*=1+dep_m; loan_cash*=1+dep_m
            div=sh*p[t]*path.d[t]; dl=sh_loan*p[t]*path.d[t]
            contributed+=S.MONTHLY_BUDGET; pay=0.
            if bal>0:
                i=bal*r_m; pay=min(S.PAY,bal+i); bal=bal+i-pay
                if bal<1: bal=0.
            buy(S.MONTHLY_BUDGET-pay,t); buy(div-dl,t); buy(dl,t,True)
        if plan and loan_cash>0:
            f=plan(t,path.p[:t+1],st)            # target cumulative fraction invested
            amt=min(loan_cash,max(0.,f*S.NET_CASH-st['inv']))
            if f>=1: amt=loan_cash
            buy(amt,t,True); loan_cash-=amt; st['inv']+=amt
        pen=loan.prepay_penalty_rate(t+1) if t<24 else 0.
        eq=sh*p[t]*(1-S.SELL_COST)+reserve+loan_cash-bal*(1+pen); gaps.append(eq-contributed)
        if plan:
            v=sh_loan*p[t]*(1-S.SELL_COST)+loan_cash-bal; le.append(v); ls=ls+1 if v<0 else 0; mls=max(mls,ls)
    return np.array(gaps), (min(le) if le else 0.), mls
# plans return cumulative target fraction
def dca(k): return lambda t,rel,st: min(1.,(t+1)/k)
def front(f0,k):  # f0 now, rest evenly over next k months
    return lambda t,rel,st: 1. if k==0 else min(1., f0+(1-f0)*t/k)
def dip(step, n, deadline, base=0.):
    """base now; remaining split into n tranches, one each time price hits -step, -2step,... below today's; all remaining evenly from deadline-? -> at deadline invest everything left."""
    def f(t,rel,st):
        if t>=deadline: return 1.
        low=rel.min(); k=min(n,int(np.floor((1-low)/step+1e-9)))
        return base+(1-base)*k/n
    return f
def dip_dca(step,n,k,base=0.):  # dca over k months as floor, accelerate on dips
    def f(t,rel,st):
        low=rel.min(); d=min(n,int(np.floor((1-low)/step+1e-9)))
        return max(min(1.,(t+1)/k), base+(1-base)*d/n)
    return f
PLANS={'一次全押':dca(1)}
for k in (3,6,9,12,18,24,36): PLANS[f'分{k}月']=dca(k)
for f0 in (.25,.5):
    for k in (12,24): PLANS[f'先{int(f0*100)}%＋其餘分{k}月']=front(f0,k)
for step in (.1,.15):
    for dl in (12,24):
        PLANS[f'跌每{int(step*100)}%買1/4（{dl}月後補齊）']=dip(step,4,dl,0)  # first tranche needs dip... base 0 -> wait; add base
        PLANS[f'先1/4＋跌每{int(step*100)}%再1/4（{dl}月後補齊）']=dip(step,3,dl,.25)
for step in (.1,.15):
    for k in (12,24):
        PLANS[f'分{k}月，跌每{int(step*100)}%加速1/4']=dip_dca(step,4,k)


def drawdown_frequency(t):
    c = t.close
    dd12 = c / c.rolling(12, min_periods=1).max() - 1
    ath = c / c.cummax() - 1
    lines = [f"月收盤創歷史新高的月份比例 {(ath >= 0).mean():.1%}"]
    for th in (-0.2, -0.3, -0.4):
        lines.append(f"距 12 個月高點 ≤{th:.0%} 的月份比例 {(dd12 <= th).mean():.1%}；距歷史高點 {(ath <= th).mean():.1%}")
    for th in (-0.2, -0.3, -0.4):
        eps, armed = [], True
        for d, v in dd12.items():
            if armed and v <= th:
                eps.append(d); armed = False
            elif not armed and v > -0.10:
                armed = True
        gaps = np.diff([x.year * 12 + x.month for x in eps]) / 12
        lines.append(f"第一次跌破 {th:.0%}：{len(eps)} 次 {[x.strftime('%Y-%m') for x in eps]}，間隔中位數 {np.median(gaps):.1f} 年、最長 {gaps.max():.1f} 年")
    return "\n".join(lines)


def main():
    t = returns.taiex_monthly()
    (S.OUT / "drawdown_frequency.txt").write_text(drawdown_frequency(t) + "\n")
    w = pd.read_csv(S.OUT / "allin_windows.csv")
    cond = w[w.dd12 <= -0.2]
    samples = {"全部起點": set(w.entry), "已跌≥20%": set(cond.entry),
               "剛跌破20%（像現在）": set(cond.groupby("episode").head(1).entry)}
    rows = []
    for i in range(len(t) - N):
        pa = S.window(t, i, t.index[i].strftime("%Y-%m"), "")
        base, _, _ = sim(pa, None)
        for name, pl in PLANS.items():
            g, owe, neg = sim(pa, pl)
            rows.append(dict(entry=pa.name, plan=name, vs=g[-1] - base[-1], gain=g[-1], owe=owe, negm=neg))
    df = pd.DataFrame(rows)
    out = []
    for sn, es in samples.items():
        for name, g in df[df.entry.isin(es)].groupby("plan", sort=False):
            out.append(dict(sample=sn, plan=name, n=len(g), 贏過不借=(g.vs > 0).mean(),
                            比不借多_中位數=g.vs.median() / W, 最差5pct=g.vs.quantile(0.05) / W, 最差=g.vs.min() / W,
                            七年後虧錢=(g.gain < 0).mean(), 借款倒欠6月以上=(g.negm >= 6).mean(), 最多倒欠=g.owe.min() / W))
    pd.DataFrame(out).round(3).to_csv(S.OUT / "staging_study.csv", index=False)
    print((S.OUT / "drawdown_frequency.txt").read_text())


if __name__ == "__main__":
    main()
