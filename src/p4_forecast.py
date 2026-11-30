# %% [markdown]
# ## Phase F — Time-series forecasting
# **Forecast targets and horizon (declared up-front)**
#
# | Target | Models | Horizon | Evaluation |
# |---|---|---|---|
# | **Daily log-return** (in %) | ARIMA(p,0,q); SARIMAX = ARIMA + 3 lagged technical indicators as exogenous regressors | **1 trading day ahead** | rolling-origin, MAE / RMSE vs zero-return and expanding-mean baselines, DM test, 95 % interval coverage |
# | **Daily conditional volatility** | GARCH(1,1)-t and asymmetric GJR-GARCH(1,1)-t | **1 day ahead** (and 21-day for risk reporting) | QLIKE vs squared-return proxy; RMSE vs Parkinson high-low realised-volatility proxy; vs EWMA(0.94) & 20-day rolling baselines |
#
# We forecast **returns, not price levels**: a price-level model looks accurate (tomorrow ≈ today) while carrying no investable
# information. **Rolling-origin protocol:** parameters are re-estimated every 21 trading days on data *before* the block only;
# inside the block the filter is updated daily with **fixed** parameters, so each forecast uses information up to *t − 1* — no
# in-sample fit is ever reported as forecast accuracy. SARIMAX exogenous values for day *t* are the indicators **as of the
# close of t − 1** (known at the forecast origin). An LSTM/GRU alternative was already evaluated in Phase E on the same
# indicators; for return *levels* it is not repeated here.

# %%
import statsmodels.api as sm
warnings.filterwarnings("ignore")
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from arch import arch_model
REF = "RELIANCE.NS"                              # stock used for illustrative plots
EXOG_COLS = SELECTED[:3]                         # three top-ranked, non-redundant indicators from Phase D
print("Exogenous indicators for SARIMAX (lagged one day):", EXOG_COLS)

def prep_series(t):
    x1 = feat[t][EXOG_COLS].shift(1)             # value known at close of t-1, used to forecast day t
    r = (frames[t].logret * 100).dropna()
    ok = x1.dropna().index.intersection(r.index); r, x1 = r.loc[ok[0]:], x1.loc[ok[0]:]
    mu, sd = x1.loc[:VAL_END].mean(), x1.loc[:VAL_END].std()                   # scale with PRE-TEST statistics only
    return r, (x1 - mu) / sd
SERIES = {t: prep_series(t) for t in TICKERS}
r0, _ = SERIES[REF]; print(f"Forecast sample: {r0.index[0].date()} → {r0.index[-1].date()}  ({len(r0)} obs); test targets start {r0.index[r0.index > VAL_END][0].date()}")
T_IDX = lambda r: np.where(r.index > VAL_END)[0]
BLK21 = lambda r: [T_IDX(r)[i:i + 21] for i in range(0, len(T_IDX(r)), 21)]

# %% [markdown]
# ### F.1 Stationarity and ACF/PACF diagnostics (pre-test data only)

# %%
rows = []
for t in TICKERS:
    r, _ = SERIES[t]; pre = r.loc[:VAL_END]; lp = np.log(frames[t].AdjClose).loc[pre.index[0]:VAL_END]
    k = kpss(pre, regression="c", nlags="auto")
    rows.append({"ticker": t, "ADF p (log price)": adfuller(lp)[1], "ADF p (returns)": adfuller(pre)[1], "KPSS stat (returns)": k[0], "KPSS p (returns)": k[1],
                 "Ljung-Box p (returns, lag10)": sm.stats.acorr_ljungbox(pre, lags=[10]).lb_pvalue.iloc[0],
                 "Ljung-Box p (squared, lag10)": sm.stats.acorr_ljungbox(pre ** 2, lags=[10]).lb_pvalue.iloc[0]})
diag = pd.DataFrame(rows).set_index("ticker"); diag.to_csv(TAB / "F1_stationarity_diagnostics.csv"); print(diag.round(4).to_string())
fig, ax = plt.subplots(1, 3, figsize=(16, 3.8)); pre = SERIES[REF][0].loc[:VAL_END]
plot_acf(pre, lags=30, ax=ax[0], title=f"ACF returns — {REF}"); plot_pacf(pre, lags=30, ax=ax[1], title="PACF returns", method="ywm"); plot_acf(pre ** 2, lags=30, ax=ax[2], title="ACF squared returns (vol clustering)")
fig.savefig(FIG / "F1_acf_pacf.png", dpi=110); plt.show()

# %% [markdown]
# **Reading the diagnostics.** Log-prices are non-stationary (ADF cannot reject a unit root) while returns are stationary
# (ADF rejects, KPSS does not) → model **returns**. Returns show little or no linear autocorrelation but **squared returns are
# strongly autocorrelated** (Ljung-Box on squares) → volatility is forecastable even if the mean is not; that motivates the GARCH stage.

# %%
def select_order(r):
    pre = r.loc[:VAL_END]; best = (np.inf, None)
    for p in range(3):
        for q in range(3):
            if p == q == 0: continue                      # exclude the trivial constant-mean model (that *is* the baseline)
            try: a = sm.tsa.SARIMAX(pre, order=(p, 0, q), trend="c").fit(disp=False, maxiter=100).aic
            except Exception: continue
            best = min(best, (a, (p, 0, q)), key=lambda z: z[0])
    return best[1]
ORDERS = {t: select_order(SERIES[t][0]) for t in TICKERS}; print("ARIMA orders chosen by AIC on pre-test data (non-trivial):", ORDERS)

def wf_mean_model(t, use_exog):
    r, X = SERIES[t]; order = ORDERS[t]; out = []
    for blk in BLK21(r):
        i0, i1 = blk[0], blk[-1]
        mod = sm.tsa.SARIMAX(r.iloc[:i0], exog=X.iloc[:i0] if use_exog else None, order=order, trend="c")
        res = mod.fit(disp=False, maxiter=200)
        ext = res.apply(r.iloc[:i1 + 1], exog=X.iloc[:i1 + 1] if use_exog else None)           # fixed parameters, filter on data to i1
        pr = ext.get_prediction(start=i0, end=i1); ci = pr.conf_int(alpha=.05)
        out.append(pd.DataFrame({"fc": pr.predicted_mean.values, "lo": ci.iloc[:, 0].values, "hi": ci.iloc[:, 1].values}, index=r.index[i0:i1 + 1]))
    return pd.concat(out)

def dm_test(e_base, e_model):
    d = e_base ** 2 - e_model ** 2; t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d))); return t, 1 - stats.norm.cdf(t)     # H1: model better than baseline

MEAN_FC, rows = {}, []
for t in TICKERS:
    r, _ = SERIES[t]; ia = wf_mean_model(t, False); sx = wf_mean_model(t, True); MEAN_FC[t] = (ia, sx)
    act = r.loc[ia.index]; hist_mean = r.expanding().mean().shift(1).loc[ia.index]; zero = pd.Series(0.0, index=ia.index)
    for nm, f in (("ARIMA", ia.fc), ("SARIMAX+indicators", sx.fc), ("Zero-return baseline", zero), ("Expanding-mean baseline", hist_mean)):
        e = act - f; row = {"ticker": t, "model": nm, "MAE": e.abs().mean(), "RMSE": np.sqrt((e ** 2).mean()),
                            "dir_acc": ((np.sign(f) == np.sign(act)).mean() if nm in ("ARIMA", "SARIMAX+indicators", "Expanding-mean baseline") else np.nan)}
        if nm in ("ARIMA", "SARIMAX+indicators"):
            ci = ia if nm == "ARIMA" else sx; row["PI95_coverage"] = ((act >= ci.lo) & (act <= ci.hi)).mean()
            row["DM_p_vs_zero"] = dm_test(act - zero, e)[1]
        rows.append(row)
ret_tab = pd.DataFrame(rows); ret_tab.to_csv(TAB / "F2_return_forecast_metrics.csv")
avg = ret_tab.groupby("model")[["MAE", "RMSE", "dir_acc", "PI95_coverage", "DM_p_vs_zero"]].mean().loc[["ARIMA", "SARIMAX+indicators", "Zero-return baseline", "Expanding-mean baseline"]]
print("Average over the 8 stocks, 1-day-ahead return forecasts, test period (RMSE/MAE in % points):"); print(avg.round(4).to_string())
ret_tab.pivot(index="ticker", columns="model", values="RMSE").round(4)

# %%
ia, sx = MEAN_FC[REF]; r, _ = SERIES[REF]; act = r.loc[ia.index]; sl = slice(-90, None)
fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=False)
ax[0].plot(act.index[sl], act.values[sl], "k.-", lw=.8, ms=4, label="Actual daily return"); ax[0].plot(ia.index[sl], ia.fc.values[sl], color="#e76f51", label="ARIMA forecast")
ax[0].plot(sx.index[sl], sx.fc.values[sl], color="#1f4e79", label="SARIMAX forecast"); ax[0].fill_between(sx.index[sl], sx.lo.values[sl], sx.hi.values[sl], color="#1f4e79", alpha=.12, label="95 % prediction interval")
ax[0].set_title(f"{REF}: actual vs 1-day-ahead return forecasts — last 90 test days"); ax[0].set_ylabel("%"); ax[0].legend(ncol=4, fontsize=8)
ax[1].plot(ia.index, ia.fc, color="#e76f51", lw=.8, label="ARIMA forecast (full test)"); ax[1].plot(act.index, act.rolling(21).mean(), color="grey", lw=.8, label="21d mean of actual returns")
ax[1].set_title("Forecasts are tiny and flat compared with realised returns — returns are close to unpredictable"); ax[1].legend(); ax[1].set_ylabel("%")
fig.savefig(FIG / "F2_return_forecast_vs_actual.png", dpi=110); plt.show()

# %% [markdown]
# ### F.2 Volatility forecasting — GARCH(1,1) and GJR-GARCH(1,1) (Student-t innovations)
# `arch` conditional volatility at *t* is the forecast made at *t − 1*. Realised-volatility proxies: squared return
# (unbiased but noisy) and the **Parkinson high-low estimator** `(ln H/L)² / (4 ln 2)` (efficient, uses intraday range).
# QLIKE is the loss recommended for volatility ranking because it is robust to proxy noise (lower is better).

# %%
def wf_garch(r, gjr):
    out = []
    for blk in BLK21(r):
        i0, i1 = blk[0], blk[-1]; kw = dict(mean="Constant", vol="GARCH", p=1, o=1 if gjr else 0, q=1, dist="t", rescale=False)
        fit = arch_model(r.iloc[:i0], **kw).fit(disp="off", options={"maxiter": 400}); ext = arch_model(r.iloc[:i1 + 1], **kw).fix(fit.params)
        out.append(ext.conditional_volatility.iloc[i0:i1 + 1])
    return pd.concat(out)

def ewma_vol(r, lam=.94):
    v = np.empty(len(r)); v[0] = r.iloc[:60].var(); x = r.values
    for i in range(1, len(r)): v[i] = lam * v[i - 1] + (1 - lam) * x[i - 1] ** 2        # uses r up to t-1
    return pd.Series(np.sqrt(v), index=r.index)

VOL_FC, rows = {}, []
for t in TICKERS:
    r, _ = SERIES[t]; ix = r.index[T_IDX(r)]
    f = {"GARCH(1,1)": wf_garch(r, False), "GJR-GARCH(1,1)": wf_garch(r, True), "EWMA(0.94)": ewma_vol(r).loc[ix], "Rolling-20d": r.rolling(20).std().shift(1).loc[ix]}
    VOL_FC[t] = pd.DataFrame(f)
    park = (np.log(frames[t].AdjHigh / frames[t].AdjLow) ** 2 / (4 * np.log(2))).loc[ix] * 1e4; sq = r.loc[ix] ** 2          # %² proxies
    for nm, s in f.items():
        h = s.loc[ix] ** 2
        rows.append({"ticker": t, "model": nm, "QLIKE(r²)": (np.log(h) + sq / h).mean(), "RMSE σ vs Parkinson (%)": np.sqrt(((s - np.sqrt(park)) ** 2).mean()),
                     "corr(σ̂, |r|)": np.corrcoef(s, r.loc[ix].abs())[0, 1]})
vol_tab = pd.DataFrame(rows); vol_tab.to_csv(TAB / "F3_volatility_forecast_metrics.csv")
vavg = vol_tab.groupby("model")[["QLIKE(r²)", "RMSE σ vs Parkinson (%)", "corr(σ̂, |r|)"]].mean().loc[["GARCH(1,1)", "GJR-GARCH(1,1)", "EWMA(0.94)", "Rolling-20d"]]
print("Average over the 8 stocks, 1-day-ahead volatility forecasts, test period:"); print(vavg.round(4).to_string())

# %%
v = VOL_FC[REF]; ix = v.index; park = np.sqrt((np.log(frames[REF].AdjHigh / frames[REF].AdjLow) ** 2 / (4 * np.log(2))).loc[ix]) * 100
fig, ax = plt.subplots(figsize=(14, 4.5)); ax.plot(ix, SERIES[REF][0].loc[ix].abs(), color="#ccc", lw=.7, label="|return| (noisy proxy)"); ax.plot(ix, park, color="#9ec1e0", lw=.9, label="Parkinson daily σ proxy")
ax.plot(ix, v["GJR-GARCH(1,1)"], color="#e76f51", lw=1.6, label="GJR-GARCH forecast"); ax.plot(ix, v["EWMA(0.94)"], color="#1f4e79", lw=1, ls="--", label="EWMA(0.94)")
ax.set_title(f"{REF}: 1-day-ahead conditional volatility forecast vs realised proxies (test period)"); ax.set_ylabel("daily σ, %"); ax.legend(ncol=4, fontsize=8)
fig.savefig(FIG / "F3_vol_forecast_vs_realised.png", dpi=110); plt.show()

# %% [markdown]
# ### F.3 Latest forecasts (origin = last observation) — outputs used by Phases G–H
# Models are re-fitted on **all** data and produce the next-day return forecast (with 95 % interval) and next-day plus 21-day
# annualised volatility. **How the forecasts are used downstream:** the *volatility* forecasts feed the recommendation engine's risk
# filter/score (Phase H); the *return* forecasts are shown but receive only a token weight because they are statistically
# indistinguishable from zero — the portfolio stage (Phase G) therefore uses an estimated covariance matrix and
# shrunk historical means, **not** point return forecasts, which would add estimation noise rather than information.

# %%
def latest_forecast(t):
    """Re-fit on ALL data and forecast beyond the last observation (used by Phase H and by the Forecasting Agent)."""
    r, X = SERIES[t]; rr = r.reset_index(drop=True)                                  # plain integer index: only the out-of-sample step is needed
    arima = sm.tsa.SARIMAX(rr, order=ORDERS[t], trend="c").fit(disp=False, maxiter=200); fc = arima.get_forecast(1); ci = fc.conf_int(alpha=.05)
    gjr = arch_model(rr, mean="Constant", vol="GARCH", p=1, o=1, q=1, dist="t", rescale=False).fit(disp="off", options={"maxiter": 400})
    f1 = gjr.forecast(horizon=21, reindex=False).variance.values[-1]                 # %² per day, h = 1..21
    return {"Ticker": t, "forecast_date": (r.index[-1] + pd.offsets.BDay(1)).date(), "fc_ret_1d_%": float(fc.predicted_mean.iloc[0]),
            "fc_ret_lo95_%": float(ci.iloc[0, 0]), "fc_ret_hi95_%": float(ci.iloc[0, 1]), "vol_1d_%": float(np.sqrt(f1[0])),
            "vol_1d_ann_%": float(np.sqrt(f1[0] * 252)), "vol_21d_ann_%": float(np.sqrt(f1.mean() * 252)),
            "gjr_asym_gamma": float(gjr.params.get("gamma[1]", np.nan)), "gjr_persistence": float(gjr.params["alpha[1]"] + gjr.params["beta[1]"] + .5 * gjr.params.get("gamma[1]", 0))}

FCAST_LATEST = pd.DataFrame([latest_forecast(t) for t in TICKERS]).set_index("Ticker"); FCAST_LATEST.to_csv(TAB / "F4_latest_forecasts.csv"); FCAST_LATEST.round(3)
