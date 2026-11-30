# %% [markdown]
# ## Phase G — Portfolio construction and back-testing
# **Assumptions (all stated explicitly)**
#
# | Item | Assumption |
# |---|---|
# | Universe | the 8 stocks; **long-only**, **no leverage, no short-selling** |
# | Initial capital | ₹ 10,00,000 |
# | Rebalancing | **monthly**, at the close of the last trading day of each month; trades executed at that close |
# | Constraints | weights ≥ 0, Σ = 1 (fully invested, **cash treated as 0 %**), **max 30 % per stock** |
# | Information set at each rebalance | only data up to and including the rebalance date: trailing **252-day** window; covariance = Ledoit-Wolf shrinkage; expected returns = trailing mean shrunk 50 % toward the cross-sectional mean (raw sample means are far too noisy) |
# | Out-of-sample window | **2025-01-01 → 2026-11-25** (same untouched period as Phase C/E). First allocation on 2024-12-31 uses only earlier data |
# | Costs | **10 bps** brokerage/STT/charges + **5 bps** slippage = **15 bps on every rupee traded** (buys and sells). **Taxes and market-impact are excluded** (liquid large-caps, small capital) |
# | Risk-free rate | **6.5 % p.a.** (approximate Indian T-bill / short-term G-sec level), constant |
# | Benchmark | NIFTY 50 index (`^NSEI`, price index — excludes ~1.2 % p.a. dividends, whereas our stocks use dividend-adjusted prices; this slightly favours the portfolios) |
#
# **Strategies:** (1) Equal-weight · (2) Minimum-variance (long-only, ≤ 30 %) · (3) Max-Sharpe (long-only, ≤ 30 %) ·
# (4) **Model-informed Min-variance**: same optimiser, but the covariance matrix is rebuilt as `D·Corr·D` where `D` is the **GJR-GARCH
# one-day-ahead volatility forecast** from Phase F (forecast made at the rebalance date) and `Corr` is the shrunk historical correlation.
# Point *return* forecasts are deliberately not used as optimiser inputs because Phase F showed they carry no out-of-sample skill.

# %%
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf
RF_ANN, INIT_CAP, MAX_W, COST_BPS, SLIP_BPS, LOOKBACK = 0.065, 1_000_000, 0.30, 10, 5, 252
COST = (COST_BPS + SLIP_BPS) / 1e4
px = panel.pivot(index="Date", columns="Ticker", values="AdjClose")[TICKERS].sort_index()
assert px.isna().sum().sum() == 0, "price matrix has gaps"        # all rows are already on the NIFTY calendar (non-trading days removed in Phase A)
rets = px.pct_change().dropna(); bret = bench.ret.reindex(rets.index)
month_end = rets.index.to_series().groupby([rets.index.year, rets.index.month]).last()
REB = [d for d in month_end if d >= VAL_END and d < pd.Timestamp("2026-11-01")]          # 2024-12-31 … 2026-10-30
print(f"{len(REB)} rebalance dates, from {REB[0].date()} to {REB[-1].date()}; holding period {rets.index[rets.index > REB[0]][0].date()} → {rets.index[-1].date()}")

def estimates(d):
    """mu (annual, shrunk), Sigma (annual, Ledoit-Wolf) and sample correlation, from data up to and including date d."""
    w = rets.loc[:d].tail(LOOKBACK); lw = LedoitWolf().fit(w.values); cov = lw.covariance_ * 252
    mu = w.mean().values * 252; mu = .5 * mu + .5 * mu.mean(); sd = np.sqrt(np.diag(cov)); return mu, cov, cov / np.outer(sd, sd)

N = len(TICKERS); BND = [(0, MAX_W)] * N; CON = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
def opt(fun, jac=None):
    r = minimize(fun, np.ones(N) / N, jac=jac, bounds=BND, constraints=CON, method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    return r.x if r.success else np.ones(N) / N
def w_equal(mu, cov, d=None): return np.ones(N) / N
def w_minvar(mu, cov, d=None): return opt(lambda w: w @ cov @ w, lambda w: 2 * cov @ w)
def w_maxsharpe(mu, cov, d=None): return opt(lambda w: -(w @ mu - RF_ANN) / np.sqrt(w @ cov @ w))
GJR_NEXT = {t: VOL_FC[t]["GJR-GARCH(1,1)"] for t in TICKERS}
def w_minvar_garch(mu, cov, d):
    vol = np.array([GJR_NEXT[t][GJR_NEXT[t].index > d].iloc[0] for t in TICKERS]) / 100 * np.sqrt(252)   # forecast made AT d for the next session
    sd = np.sqrt(np.diag(cov)); corr = cov / np.outer(sd, sd); c2 = corr * np.outer(vol, vol)
    return opt(lambda w: w @ c2 @ w, lambda w: 2 * c2 @ w)
STRATS = {"Equal-weight": w_equal, "Min-variance": w_minvar, "Max-Sharpe": w_maxsharpe, "Min-variance (GJR-vol forecast)": w_minvar_garch}

TARGETS = {n: {} for n in STRATS}
for d in REB:
    mu, cov, _ = estimates(d)
    for n, f in STRATS.items(): TARGETS[n][d] = f(mu, cov, d)
for n in STRATS: assert all(abs(w.sum() - 1) < 1e-6 and w.max() <= MAX_W + 1e-6 and w.min() >= -1e-9 for w in TARGETS[n].values()), n
print("All target weights satisfy: long-only, fully invested, max weight ≤ 30 %.")

# %%
def simulate(W, cost=COST, capital=INIT_CAP):
    """Daily net returns with drifting weights; costs charged on traded notional at each rebalance (incl. the initial purchase)."""
    d0 = REB[0]; w = W[d0].copy(); value = capital * (1 - cost * np.abs(w).sum()); eq = {d0: value}
    costs, turns, wts = capital * cost * np.abs(w).sum(), [(d0, .5 * np.abs(w).sum())], {d0: w.copy()}
    for d in rets.index[rets.index > d0]:
        r = rets.loc[d].values; g = w @ r; value *= 1 + g; w = w * (1 + r) / (1 + g)
        if d in W and d != d0:                                       # rebalance at this close
            tgt = W[d]; tv = np.abs(tgt - w).sum(); c = value * cost * tv; value -= c; costs += c; turns.append((d, .5 * tv)); wts[d] = tgt.copy(); w = tgt.copy()
        eq[d] = value
    eq = pd.Series(eq); return eq, pd.Series(dict(turns)), costs, pd.DataFrame(wts, index=TICKERS).T

def perf(eq, rf=RF_ANN):
    r = eq.pct_change().dropna(); n = len(r); ex = r - rf / 252; dd = eq / eq.cummax() - 1; ann = (eq.iloc[-1] / eq.iloc[0]) ** (252 / n) - 1
    dsd = np.sqrt((np.minimum(ex, 0) ** 2).mean())
    return {"cum_return_%": (eq.iloc[-1] / eq.iloc[0] - 1) * 100, "ann_return_%": ann * 100, "ann_vol_%": r.std() * np.sqrt(252) * 100,
            f"Sharpe(rf={RF_ANN:.1%})": ex.mean() / r.std() * np.sqrt(252), "Sortino": ex.mean() / dsd * np.sqrt(252), "max_drawdown_%": dd.min() * 100,
            "Calmar": ann / abs(dd.min()), "worst_day_%": r.min() * 100}

SIM = {n: simulate(W) for n, W in TARGETS.items()}
bench_eq = (1 + bret.loc[rets.index > REB[0]].reindex(rets.index[rets.index > REB[0]])).cumprod() * INIT_CAP; bench_eq.loc[REB[0]] = INIT_CAP; bench_eq = bench_eq.sort_index()
EQ = {n: s[0] for n, s in SIM.items()}; EQ["NIFTY 50 (benchmark)"] = bench_eq
PERF = pd.DataFrame({n: perf(e) for n, e in EQ.items()}).T
extra = pd.DataFrame({n: {"avg_one-way_turnover_per_rebalance_%": s[1].iloc[1:].mean() * 100, "total_costs_₹": s[2], "costs_%_of_capital": s[2] / INIT_CAP * 100,
                          "final_value_₹": s[0].iloc[-1]} for n, s in SIM.items()}).T
extra.loc["NIFTY 50 (benchmark)"] = [np.nan, 0.0, 0.0, bench_eq.iloc[-1]]
PERF = PERF.join(extra); PERF.to_csv(TAB / "G1_portfolio_performance.csv")
print(f"Out-of-sample back-test, {bench_eq.index[0].date()} → {bench_eq.index[-1].date()}  |  initial capital ₹{INIT_CAP:,.0f}  |  costs {COST_BPS + SLIP_BPS} bps per rupee traded  |  rf {RF_ANN:.1%}")
PERF.round(3)

# %%
fig, ax = plt.subplots(2, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
colors = {"Equal-weight": "#2a9d8f", "Min-variance": "#1f4e79", "Max-Sharpe": "#e76f51", "Min-variance (GJR-vol forecast)": "#8338ec", "NIFTY 50 (benchmark)": "k"}
for n, e in EQ.items():
    ax[0].plot(e / 1e5, label=n, color=colors[n], lw=2 if "NIFTY" in n else 1.4, ls="--" if "NIFTY" in n else "-"); ax[1].plot((e / e.cummax() - 1) * 100, color=colors[n], lw=1.2, ls="--" if "NIFTY" in n else "-")
for d in REB: ax[0].axvline(d, color="grey", lw=.3, alpha=.4)
ax[0].set_ylabel("Portfolio value (₹ lakh)"); ax[0].legend(ncol=3, fontsize=8); ax[0].set_title("Out-of-sample equity curves, net of costs (grey lines = monthly rebalances)")
ax[1].set_ylabel("Drawdown %"); ax[1].set_title("Drawdowns"); fig.savefig(FIG / "G1_equity_drawdown.png", dpi=110); plt.show()

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6), sharey=True)
for ax_, n in zip(axes, ["Min-variance", "Max-Sharpe", "Min-variance (GJR-vol forecast)"]):
    SIM[n][3].plot.area(ax=ax_, stacked=True, colormap="tab20", legend=False, lw=0); ax_.set_title(n + " — weights at each rebalance"); ax_.set_ylim(0, 1)
axes[0].legend(fontsize=7, loc="upper left", ncol=2); fig.savefig(FIG / "G2_weights.png", dpi=110); plt.show()
fig, ax = plt.subplots(figsize=(12, 3.4))
pd.DataFrame({n: SIM[n][1].iloc[1:] * 100 for n in STRATS}).plot.bar(ax=ax, width=.85, color=[colors[n] for n in STRATS]); ax.set_ylabel("one-way turnover %"); ax.set_title("Turnover at each monthly rebalance")
ax.set_xticklabels([d.strftime("%y-%m") for d in SIM["Equal-weight"][1].index[1:]], rotation=60, fontsize=7); ax.legend(fontsize=7, ncol=4); plt.show()

# %% [markdown]
# ### G.1 Portfolio weights at each rebalance date (complete table) and cost sensitivity

# %%
wtab = pd.concat({n: SIM[n][3].round(3) for n in ["Min-variance", "Max-Sharpe", "Min-variance (GJR-vol forecast)"]}, names=["strategy", "rebalance date"])
wtab.to_csv(TAB / "G2_weights_by_rebalance.csv"); display(wtab.groupby(level=0).tail(3))        # last three rebalances per strategy shown; full table is in outputs/tables/G2_weights_by_rebalance.csv
sens = pd.DataFrame({n: {f"{c} bps": perf(simulate(TARGETS[n], cost=c / 1e4)[0])[f"Sharpe(rf={RF_ANN:.1%})"] for c in (0, 15, 30, 60)} for n in STRATS}).T
print("Sharpe ratio vs round-trip cost assumption (per-side bps charged on traded notional):"); sens.round(3)

# %% [markdown]
# **Reading Phase G.** Compare the systematic strategies with the equal-weight benchmark on *risk-adjusted* terms and on
# *drawdown*, not only on cumulative return: minimum-variance typically trades return for a shallower drawdown; max-Sharpe can
# concentrate at the 30 % cap and is more sensitive to noisy return estimates; the volatility-forecast variant tests whether the
# Phase F model adds value beyond a trailing covariance. With a single ~23-month out-of-sample window these differences are
# **suggestive, not statistically conclusive**.

# %% [markdown]
# ## Phase H — Stock recommendation engine (transparent, rule-based, research prototype)
# `recommend(profile, horizon_months, max_drawdown, universe)` returns a ranked watchlist, suggested weights, a risk summary,
# key indicators, the model date and a **reason for every inclusion/exclusion**.
#
# **Stock-level inputs (as of the latest data date):** P(UP) from the frozen Phase C/D model refitted on all labelled history ·
# **model confidence** = agreement across the six conventional classifiers (1 − dispersion of their probabilities) · 1-day return forecast
# (Phase F) · **forecast volatility** (GJR-GARCH, 21-day annualised) · momentum over a horizon-dependent window · liquidity proxy
# (median 60-day traded value, ₹ crore) · trailing-1-year maximum drawdown.
#
# **Risk filters (stock is excluded and the reason is shown):** forecast volatility above the profile cap · 1-year drawdown deeper than the
# investor's maximum acceptable drawdown · liquidity below ₹ 100 cr/day · data-quality flag (> 5 missing NIFTY sessions or OHLC violations).
#
# **Ranking:** documented weighted sum of cross-sectional z-scores; weights depend on the risk profile (table below).
# **Honesty mechanism:** the three *model-derived* components (P(UP), confidence, return forecast) are multiplied by a **skill factor**
# `clip((AUC_lower95 − 0.5) / 0.05, 0, 1)`, where `AUC_lower95` is the **lower 95 % confidence bound** of the out-of-sample test AUC. A model whose edge
# is not statistically distinguishable from a coin-flip therefore gets (almost) no say in the ranking, and the engine states this, instead of
# presenting noise as a prediction.

# %%
def fit_production():
    """Refit the frozen feature set + validated hyper-parameters on ALL labelled rows; score the latest session."""
    lr_ = latest_rows.copy(); assert lr_[SELECTED].notna().all().all(), "latest features incomplete"
    models = {n: MODEL_GRID[n][0](**best_sel[n]).fit(data[SELECTED], data.y) for n in MODEL_GRID if n != "Majority (prior)"}
    P = pd.DataFrame({n: m.predict_proba(lr_[SELECTED])[:, 1] for n, m in models.items()}, index=lr_.Ticker.values)
    p_up = P[BEST_CONV]; conf = 1 - (P.std(axis=1) / .25).clip(0, 1)                # 0.25 ≈ max plausible dispersion for probabilities
    ver = hashlib.sha1((",".join(SELECTED) + BEST_CONV + str(best_sel[BEST_CONV]) + str(data.Date.max())).encode()).hexdigest()[:10]
    return {"models": models, "P": P, "p_up": p_up, "confidence": conf, "asof": pd.Timestamp(lr_.Date.max()), "version": ver, "latest": lr_.set_index("Ticker")}
PROD = fit_production()
AUC_TEST = float(res_static_sel.loc[BEST_CONV, "roc_auc"])
AUC_SE = 0.2887 * np.sqrt(1 / int(te.y.sum()) + 1 / int((1 - te.y).sum()))          # s.e. of AUC when there is no skill (Mann-Whitney), ≈ 0.01 for ~3,700 test rows
AUC_LCB = AUC_TEST - 1.645 * AUC_SE                                                   # lower 95 % confidence bound on skill
SKILL = float(np.clip((AUC_LCB - .5) / .05, 0, 1))
print(f"Production model: {BEST_CONV} on {len(SELECTED)} frozen indicators · version {PROD['version']} · data as of {PROD['asof'].date()}")
print(f"Out-of-sample test AUC of that model = {AUC_TEST:.3f} (s.e. under no-skill ≈ {AUC_SE:.3f}; lower 95 % bound {AUC_LCB:.3f})  →  skill factor applied to model-derived scores = {SKILL:.2f}  (1 = trust fully, 0 = ignore)")
display(pd.DataFrame({"P(UP) next session": PROD["p_up"], "model confidence": PROD["confidence"]}).round(3))

# %%
PROFILES = {   # weights sum to 1; z-scores: higher = more attractive
    "conservative": {"max_vol": .30, "default_dd": .20, "w": {"low_vol": .30, "low_dd": .20, "liquidity": .15, "momentum": .10, "p_up": .10, "confidence": .05, "fc_ret": .10}},
    "balanced":     {"max_vol": .38, "default_dd": .30, "w": {"low_vol": .20, "low_dd": .15, "liquidity": .10, "momentum": .20, "p_up": .15, "confidence": .10, "fc_ret": .10}},
    "growth":       {"max_vol": .50, "default_dd": .40, "w": {"low_vol": .05, "low_dd": .05, "liquidity": .10, "momentum": .35, "p_up": .20, "confidence": .10, "fc_ret": .15}}}
MODEL_COMPONENTS = ("p_up", "confidence", "fc_ret"); MIN_LIQ_CR = 100
z = lambda s: (s - s.mean()) / (s.std(ddof=0) if s.std(ddof=0) > 0 else 1)

def stock_table(horizon_months):
    mwin = 21 if horizon_months <= 1 else 63 if horizon_months <= 3 else 126 if horizon_months <= 12 else 252
    cl = frames
    t = pd.DataFrame(index=TICKERS)
    t["sector"] = pd.Series(UNIVERSE); t["p_up"] = PROD["p_up"]; t["confidence"] = PROD["confidence"]
    t["fc_ret_%"] = FCAST_LATEST["fc_ret_1d_%"]; t["vol_21d_ann"] = FCAST_LATEST["vol_21d_ann_%"] / 100
    t["momentum"] = [px[k].iloc[-1] / px[k].iloc[-1 - mwin] - 1 for k in TICKERS]; t["mom_window_d"] = mwin
    t["mdd_1y"] = [(px[k].tail(252) / px[k].tail(252).cummax() - 1).min() for k in TICKERS]
    t["liquidity_cr"] = [(frames[k].Close * frames[k].Volume).tail(60).median() / 1e7 for k in TICKERS]
    t["dq_flag"] = [(dq.loc[k, "missing_vs_nifty_calendar"] > 5) or (dq.loc[k, "ohlc_violations"] > 0) for k in TICKERS]
    return t

def cap_weights(w, cap=MAX_W):
    w = w / w.sum()
    for _ in range(50):
        over = w > cap + 1e-12
        if not over.any(): break
        ex = (w[over] - cap).sum(); w[over] = cap; free = ~over & (w > 0); w[free] += ex * w[free] / w[free].sum()
    return w

def recommend(profile="balanced", horizon_months=12, max_drawdown=None, universe=None, verbose=True):
    P = PROFILES[profile]; dd_lim = max_drawdown if max_drawdown is not None else P["default_dd"]; uni = universe or TICKERS
    t = stock_table(horizon_months).loc[uni]
    comp = pd.DataFrame({"low_vol": -z(t.vol_21d_ann), "low_dd": z(t.mdd_1y), "liquidity": z(np.log(t.liquidity_cr)), "momentum": z(t.momentum),
                         "p_up": z(t.p_up), "confidence": z(t.confidence), "fc_ret": z(t["fc_ret_%"])})
    eff = {k: v * (SKILL if k in MODEL_COMPONENTS else 1) for k, v in P["w"].items()}; eff = {k: v / sum(eff.values()) for k, v in eff.items()}   # re-normalise after down-weighting
    contrib = comp * pd.Series(eff); t["score"] = contrib.sum(axis=1)
    reasons_out, elig = {}, {}
    for k in t.index:
        why = []
        if t.at[k, "vol_21d_ann"] > P["max_vol"]: why.append(f"forecast vol {t.at[k, 'vol_21d_ann']:.0%} > {P['max_vol']:.0%} cap")
        if -t.at[k, "mdd_1y"] > dd_lim: why.append(f"1y max drawdown {-t.at[k, 'mdd_1y']:.0%} > your limit {dd_lim:.0%}")
        if t.at[k, "liquidity_cr"] < MIN_LIQ_CR: why.append(f"liquidity ₹{t.at[k, 'liquidity_cr']:.0f} cr < ₹{MIN_LIQ_CR} cr")
        if t.at[k, "dq_flag"]: why.append("data-quality flag")
        elig[k] = not why; reasons_out[k] = why
    t["eligible"] = pd.Series(elig)
    pos = contrib.loc[:, :].apply(lambda r: ", ".join(f"{c.replace('_', ' ')} (+{v:.2f})" for c, v in r.sort_values(ascending=False).head(2).items() if v > 0), axis=1)
    neg = contrib.apply(lambda r: ", ".join(f"{c.replace('_', ' ')} ({v:.2f})" for c, v in r.sort_values().head(1).items() if v < 0), axis=1)
    t["reason"] = [("INCLUDED — strengths: " + pos[k] + ("; drags: " + neg[k] if neg[k] else "")) if t.at[k, "eligible"] else "EXCLUDED — " + "; ".join(reasons_out[k]) for k in t.index]
    t = t.sort_values(["eligible", "score"], ascending=[False, False]); t.insert(0, "rank", range(1, len(t) + 1))
    el = t[t.eligible]
    if len(el):
        raw = pd.Series(np.exp(.5 * el.score) / el.vol_21d_ann, index=el.index); w = cap_weights(raw)
        if len(el) * MAX_W < 1: w = w / w.sum()                                             # fewer than 4 eligible names → cap cannot bind; flag below
        wv = rets[w.index].tail(252); pr = wv @ w.values; eqc = (1 + pr).cumprod()
        risk = {"names": len(w), "ann_vol_(250d hist, current weights)": pr.std() * np.sqrt(252), "1y_max_drawdown_(hist, current weights)": (eqc / eqc.cummax() - 1).min(),
                "effective_N (1/HHI)": 1 / (w ** 2).sum(), "weighted_forecast_vol": float((w * el.vol_21d_ann).sum()), "within_your_drawdown_limit": bool(-(eqc / eqc.cummax() - 1).min() <= dd_lim)}
        if len(el) * MAX_W < 1 - 1e-9: risk["note"] = f"only {len(el)} eligible stock(s): the {MAX_W:.0%} single-stock cap cannot be satisfied, so weights are concentrated — consider relaxing the drawdown limit"
    else: w, risk = pd.Series(dtype=float), {"names": 0}
    drivers = {}
    try:
        mdl = PROD["models"][BEST_CONV]; ex_ = shap.TreeExplainer(mdl[-1]); Xl = pd.DataFrame(mdl[:-1].transform(PROD["latest"].loc[t.index, SELECTED]), index=t.index, columns=SELECTED)
        sv_ = ex_.shap_values(Xl); sv_ = sv_[1] if isinstance(sv_, list) else (sv_[..., 1] if np.ndim(sv_) == 3 else sv_)
        for i, k in enumerate(t.index): o = np.argsort(-np.abs(sv_[i]))[:3]; drivers[k] = ", ".join(f"{SELECTED[j]} ({'↑' if sv_[i][j] > 0 else '↓'})" for j in o)
    except Exception:
        for k in t.index: x = PROD["latest"].loc[k, SELECTED]; zz = ((x - tr[SELECTED].mean()) / tr[SELECTED].std()).abs().sort_values(ascending=False).head(3); drivers[k] = ", ".join(zz.index)
    t["key_indicators_today"] = pd.Series(drivers)
    out = {"profile": profile, "horizon_months": horizon_months, "max_drawdown": dd_lim, "model_date": PROD["asof"].date(), "model_version": PROD["version"], "skill_factor": SKILL,
           "effective_weights": eff, "watchlist": t, "weights": w, "risk_summary": risk, "global_key_indicators": SELECTED[:5],
           "disclaimer": "Research prototype — NOT personalised financial advice. Forecasts are uncertain and historical patterns may not persist; users must independently assess suitability."}
    if verbose:
        print(f"\n{'=' * 100}\nPROFILE: {profile.upper()} | horizon {horizon_months} m | max drawdown {dd_lim:.0%} | model date {out['model_date']} | model {BEST_CONV} v{PROD['version']} | skill factor {SKILL:.2f}")
        print("Effective score weights:", {k: round(v, 3) for k, v in eff.items()})
        cols = ["rank", "score", "eligible", "p_up", "confidence", "fc_ret_%", "vol_21d_ann", "momentum", "mdd_1y", "liquidity_cr"]
        display(t[cols].round(3)); display(t[["reason", "key_indicators_today"]])
        print("Suggested weights:", {k: f"{v:.1%}" for k, v in w.items()} if len(w) else "none — no stock passes the filters (relax drawdown limit / choose a different profile)")
        print("Risk summary:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in risk.items()})
        print("Key model indicators (Phase D):", SELECTED[:5]); print(out["disclaimer"])
    return out

RECS = {p: recommend(p, 12) for p in PROFILES}

# %% [markdown]
# ### H.1 Sensitivity: how the answer changes with horizon and drawdown tolerance
# The same engine can be queried with any investor inputs; the table shows the top-3 names for a few combinations.

# %%
rows = []
for prof in PROFILES:
    for hz, dd_ in ((1, .15), (12, .25), (36, .40)):
        o = recommend(prof, hz, dd_, verbose=False); top = o["watchlist"][o["watchlist"].eligible].head(3).index.tolist()
        rows.append({"profile": prof, "horizon_m": hz, "max_DD": dd_, "top_3": ", ".join(k.replace(".NS", "") for k in top) or "— (none eligible)", "n_eligible": int(o["watchlist"].eligible.sum())})
pd.DataFrame(rows)
