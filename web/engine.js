// 與 src/simulate.py 的 run() 同一套規則（JS 版，給互動網頁用）
const E = (() => {
  const N = 84, PRINCIPAL = 1640000, FEE = 9000, RATE = 0.0388, TODAY = 89.95;
  const NET_CASH = PRINCIPAL - FEE, BUY = 0.001425, SELL = 0.002425, DEP = 0.015;
  const L2_FEE = 0.01, L2_BASE_VAR = 0.04 / 12;
  const r_m = RATE / 12;
  const PAY = PRINCIPAL * r_m / (1 - (1 + r_m) ** -N);
  const penalty = m => (m <= 12 ? 0.03 : m <= 24 ? 0.0275 : 0);

  function l2path(p) {
    const o = [1];
    for (let t = 1; t < p.length; t++) {
      const r = p[t] / p[t - 1] - 1;
      const v = Math.max(L2_BASE_VAR, 0.5 * r * r);
      o.push(o[t - 1] * Math.exp(2 * Math.log(Math.max(1 + r, 1e-6)) - v - L2_FEE / 12));
    }
    return o;
  }

  // cfg: {loan, l2, deploy:'lump'|'dca12'|'dca24', post:'hold'|'exit'|'prepay'}
  // opt: {budget, own0050, cash, living, joblossAt}
  function run(cfg, path, opt) {
    const p = path.p.map(x => x * TODAY);
    const lp = (path._l2 ||= l2path(path.p)).map(x => x * 10);
    const dep = (1 + DEP) ** (1 / 12) - 1;
    let sh = opt.own0050 / p[0], shL = 0, l2 = 0, reserve = opt.cash;
    let loanCash = cfg.loan ? NET_CASH : 0, bal = cfg.loan ? PRINCIPAL : 0;
    let contributed = opt.own0050 + opt.cash, forced = 0, paidOff = 0;
    let streak = 0, maxStreak = 0, lstreak = 0, maxL = 0, worstLoan = Infinity, worstGap = Infinity;
    const gaps = [];
    const buy = (a, t, f = 0, fromLoan = false) => {
      if (a <= 0) return;
      const a2 = a * f, q = (a - a2) * (1 - BUY) / p[t];
      sh += q; if (fromLoan) shL += q;
      l2 += a2 * (1 - BUY) / lp[t];
    };
    const sell = (a, t) => {
      let got = 0;
      const s = Math.min(a / (p[t] * (1 - SELL)), sh);
      if (sh > 0) shL *= 1 - s / sh;
      sh -= s; got += s * p[t] * (1 - SELL);
      if (got < a - 1e-6 && l2 > 0) {
        const s2 = Math.min((a - got) / (lp[t] * (1 - SELL)), l2);
        l2 -= s2; got += s2 * lp[t] * (1 - SELL);
      }
      return got;
    };
    if (cfg.deploy === 'lump') { buy(loanCash, 0, 0, true); loanCash = 0; }
    for (let t = 0; t <= N; t++) {
      if (t > 0) {
        reserve *= 1 + dep; loanCash *= 1 + dep;
        const div = sh * p[t] * path.d[t], divL = shL * p[t] * path.d[t];
        const jobless = opt.joblossAt != null && opt.joblossAt <= t && t < opt.joblossAt + 12;
        const income = jobless ? 0 : opt.budget;
        contributed += income;
        const need = jobless ? opt.living : 0;
        let pay = 0;
        if (bal > 0) {
          const i = bal * r_m;
          pay = Math.min(PAY, bal + i);
          bal = bal + i - pay;
          if (bal < 1) { bal = 0; paidOff ||= t; }
        }
        let s = income - pay - need;
        if (s < 0) {
          let u = Math.min(reserve, -s); reserve -= u; s += u;
          u = Math.min(loanCash, -s); loanCash -= u; s += u;
          if (s < 0) { const g = sell(-s, t); forced += g; s += g; }
          s = Math.max(s, 0);
        }
        if (t === 25 && cfg.post === 'exit' && bal > 0 && p[t] < p[0]) {
          let po = bal, u = Math.min(loanCash, po); loanCash -= u; po -= u;
          if (po > 0) po -= sell(po, t);
          if (po > 0) { u = Math.min(reserve, po); reserve -= u; po -= u; }
          bal = Math.max(po, 0); if (bal === 0) paidOff = t;
        }
        if (t >= 25 && cfg.post === 'prepay' && bal > 0 && s > 0) {
          const x = Math.min(s, bal); bal -= x; s -= x;
          if (bal < 1) { bal = 0; paidOff = t; }
        }
        buy(s, t, cfg.l2);
        buy(div - divL, t);
        buy(divL, t, 0, true);
      }
      if (cfg.deploy === 'dca12' || cfg.deploy === 'dca24') {
        const k = cfg.deploy === 'dca12' ? 12 : 24;
        if (t < k) { const a = Math.min(NET_CASH / k, loanCash); buy(a, t, 0, true); loanCash -= a; }
        else if (t === k && loanCash > 0) { buy(loanCash, t, 0, true); loanCash = 0; }
      }
      const pen = t < 24 ? penalty(t + 1) : 0;
      const eq = (sh * p[t] + l2 * lp[t]) * (1 - SELL) + reserve + loanCash - bal * (1 + pen);
      const gap = eq - contributed;
      gaps.push(gap);
      worstGap = Math.min(worstGap, gap);
      streak = gap < 0 ? streak + 1 : 0; maxStreak = Math.max(maxStreak, streak);
      if (cfg.loan) {
        const le = shL * p[t] * (1 - SELL) + loanCash - bal;
        worstLoan = Math.min(worstLoan, le);
        lstreak = le < 0 ? lstreak + 1 : 0; maxL = Math.max(maxL, lstreak);
      }
    }
    const net = gaps[N];
    return { finalEq: net + contributed, net, worstGap, maxStreak, worstLoan: cfg.loan ? worstLoan : 0,
             loanNeg: maxL, paidOff, forced, gaps };
  }

  function window_(D, i, name) {
    const p = [], d = [0];
    for (let k = 0; k <= N; k++) p.push(D.close[i + k] / D.close[i]);
    for (let k = 1; k <= N; k++) d.push(D.d[i + k]);
    return { name, p, d };
  }

  function conditional(D, dd, lookback = 12) {
    const out = [];
    for (let i = 0; i < D.close.length - N; i++) {
      let pk = 0;
      for (let k = Math.max(0, i - lookback + 1); k <= i; k++) pk = Math.max(pk, D.close[k]);
      if (D.close[i] / pk - 1 <= -dd) out.push(window_(D, i, D.months[i]));
    }
    return out;
  }

  const all = D => Array.from({ length: D.close.length - N }, (_, i) => window_(D, i, D.months[i]));

  function bootstrap(D, n, block = 12, seed = 7) {
    let s = seed >>> 0;
    const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
    const r = [], d = [];
    for (let i = 1; i < D.close.length; i++) { r.push(D.close[i] / D.close[i - 1] - 1); d.push(D.d[i]); }
    const L = r.length, out = [];
    for (let k = 0; k < n; k++) {
      const idx = [];
      while (idx.length < N) { const st = Math.floor(rnd() * L); for (let b = 0; b < block; b++) idx.push((st + b) % L); }
      const p = [1], dd = [0];
      for (let j = 0; j < N; j++) { p.push(p[j] * (1 + r[idx[j]])); dd.push(d[idx[j]]); }
      out.push({ name: 'bs' + k, p, d: dd });
    }
    return out;
  }

  return { run, conditional, all, bootstrap, N, PAY, NET_CASH };
})();
if (typeof module !== 'undefined') module.exports = E;
