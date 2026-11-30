# %% [markdown]
# # IIQF Capstone Project — Market-Direction, Forecasting, Portfolio & Recommendation Pipeline
# **PGPAT 2025 · Batch II** · Indian equities (NSE) · six years of daily Yahoo Finance data
#
# This notebook answers the five research-desk questions:
#
# | # | Question | Phase |
# |---|----------|-------|
# | 1 | Is the market more likely to rise or fall next session? | C, E |
# | 2 | Which technical indicators contribute most? | B, D |
# | 3 | What do forecasts say about future returns / risk? | F |
# | 4 | How should capital be allocated under risk constraints? | G |
# | 5 | Which stocks match an investor's risk preferences? | H (+ agent workflow, I) |
#
# **Design principles (apply everywhere):** chronological splits only · no random shuffling · every scaler / imputer /
# selector is fitted on training data only (scikit-learn `Pipeline`) · features at date *t* use information up to the
# *close of t* only · test period is untouched until the feature set and hyper-parameters are frozen.
#
# > **Research prototype — not investment advice.** Forecasts are uncertain; results are historical and do not
# > guarantee future performance.

# %% [markdown]
# ## 0. Setup, universe and global assumptions

# %%
import os, json, time, hashlib, warnings, datetime as dt
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import yfinance as yf
from IPython.display import display

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
SEED = 42
np.random.seed(SEED)
plt.rcParams.update({"figure.dpi": 80, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.autolayout": True})

OUT = Path("outputs"); FIG = OUT / "figures"; RAW = OUT / "data_raw"; TAB = OUT / "tables"
for p in (FIG, RAW, TAB): p.mkdir(parents=True, exist_ok=True)

# ---- Universe: 8 liquid NIFTY 50 constituents across sectors, all NSE-listed (INR, NSE calendar) ----
UNIVERSE = {
    "RELIANCE.NS": "Energy / Conglomerate", "TCS.NS": "IT Services", "INFY.NS": "IT Services",
    "HDFCBANK.NS": "Private Bank", "ICICIBANK.NS": "Private Bank", "ITC.NS": "FMCG / Tobacco",
    "LT.NS": "Capital Goods / Infra", "SUNPHARMA.NS": "Pharma",
}
TICKERS = list(UNIVERSE)
BENCH = "^NSEI"                       # NIFTY 50 index — benchmark & market-context feature
START, END_INCL = "2020-11-26", "2026-11-25"          # six calendar years, same window for every series
END_EXCL = (pd.Timestamp(END_INCL) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")   # yfinance `end` is exclusive

# chronological split of modelling data (fixed BEFORE looking at any model result)
TRAIN_END, VAL_END = pd.Timestamp("2023-12-31"), pd.Timestamp("2024-12-31")   # test = 2025-01-01 onwards

print(f"Universe ({len(TICKERS)}): {TICKERS}\nWindow: {START} → {END_INCL}   Benchmark: {BENCH}")
print(f"Train ≤ {TRAIN_END.date()} | Validation ≤ {VAL_END.date()} | Test > {VAL_END.date()}")

# %% [markdown]
# ## Phase A — Data acquisition, cleaning and exploration
# **Modelling price series.** Yahoo's `Close` is split-adjusted only; `Adj Close` additionally adjusts for dividends.
# Returns are computed from **Adj Close** (total-return basis). To keep OHLC internally consistent we scale
# Open/High/Low by the factor `Adj Close / Close` and compute **all indicators on the adjusted OHLC series**.
# `Close` is retained in the raw files only for quality checks.

# %%
def fetch(ticker: str, retries: int = 5) -> pd.DataFrame:
    """Download daily OHLCV (+actions) once and cache to CSV; re-runs read the cache for reproducibility."""
    f = RAW / f"{ticker.replace('^', '')}.csv"
    if f.exists():
        return pd.read_csv(f, index_col=0, parse_dates=True)
    last = None
    for k in range(retries):
        try:
            d = yf.download(ticker, start=START, end=END_EXCL, auto_adjust=False, actions=True,
                            progress=False, multi_level_index=False)
            if len(d):
                d.index = pd.to_datetime(d.index).tz_localize(None); d.index.name = "Date"
                d.to_csv(f); return d
        except Exception as e:           # network / rate-limit: back off and retry
            last = e
        time.sleep(4 * (k + 1))
    raise RuntimeError(f"Could not download {ticker}: {last}")

raw = {t: fetch(t) for t in TICKERS + [BENCH]}
print({t: (d.index.min().date().isoformat(), d.index.max().date().isoformat(), len(d)) for t, d in raw.items()})
print("Columns:", list(raw[TICKERS[0]].columns))

# %% [markdown]
# ### A.1 Data-quality audit
# Checks per stock: duplicate dates · missing values · **missing trading days vs the NIFTY 50 calendar** · extra
# (non-trading) days · zero/negative prices · OHLC-consistency violations · zero volume · volume outliers
# (robust z-score of log-volume vs a 60-day median, |z| > 6) · extreme daily moves (|r| > 15%) · gaps > 5 calendar days ·
# corporate actions (dividends / splits) recorded in the window.

# %%
def audit(ticker, d, cal):
    d = d.copy()
    out = {"ticker": ticker, "first_date": d.index.min().date(), "last_date": d.index.max().date(), "rows": len(d)}
    out["duplicate_dates"] = int(d.index.duplicated().sum())
    out["missing_values"] = int(d[["Open", "High", "Low", "Close", "Adj Close", "Volume"]].isna().sum().sum())
    out["missing_vs_nifty_calendar"] = int(len(cal.difference(d.index)))
    out["extra_non_nifty_days"] = int(len(d.index.difference(cal)))
    out["nonpositive_prices"] = int((d[["Open", "High", "Low", "Close", "Adj Close"]] <= 0).sum().sum())
    out["ohlc_violations"] = int(((d.High < d[["Open", "Close"]].max(axis=1) - 1e-6) | (d.Low > d[["Open", "Close"]].min(axis=1) + 1e-6)).sum())
    out["zero_volume_days"] = int((d.Volume == 0).sum())
    lv = np.log1p(d.Volume.clip(lower=0)); med = lv.rolling(60, min_periods=20).median()
    mad = (lv - med).abs().rolling(60, min_periods=20).median() * 1.4826
    out["volume_outliers"] = int((((lv - med) / mad.replace(0, np.nan)).abs() > 6).sum())
    r = d["Adj Close"].pct_change()
    out["moves_gt_15pct"] = int((r.abs() > .15).sum())
    out["max_gap_cal_days"] = int(d.index.to_series().diff().dt.days.max())
    out["dividends_in_window"] = int((d.get("Dividends", pd.Series(0, index=d.index)) > 0).sum())
    out["splits_in_window"] = int((d.get("Stock Splits", pd.Series(0, index=d.index)) > 0).sum())
    return out

cal = raw[BENCH].index
dq = pd.DataFrame([audit(t, raw[t], cal) for t in TICKERS]).set_index("ticker")
dq.to_csv(TAB / "A1_data_quality_report.csv")
dq

# %% [markdown]
# **Finding:** on **2026-01-15** Yahoo carries a dummy row (zero volume, stale price) for every stock although the NIFTY 50
# calendar has no session that day — a *non-trading day* inside the stock files. A separate vendor glitch shows zero volume
# for a few stocks on the genuine session of 2025-03-18.
#
# **How issues are handled** — rows on days absent from the NIFTY 50 calendar are dropped (non-trading days); duplicates dropped (keep last); rows with non-positive prices dropped; rows are sorted
# chronologically; **no forward-filling of prices inside each stock's own frame** (a filled price would create fake
# zero-returns). Zero-volume days and volume outliers are *flagged, not deleted* (they are genuine market events —
# e.g. index-rebalance days). When a pivoted price matrix is needed (portfolio stage) gaps of ≤ 3 days are forward-filled
# and this is stated there. Extreme daily moves are inspected below to make sure they are not unadjusted splits.

# %%
def clean(ticker, d, cal=None):
    d = d[~d.index.duplicated(keep="last")].sort_index()
    if cal is not None:                                   # drop dummy rows on days the exchange was closed (not in NIFTY calendar)
        d = d[d.index.isin(cal)]
    d = d[(d[["Open", "High", "Low", "Close", "Adj Close"]] > 0).all(axis=1)].dropna(subset=["Close", "Adj Close"])
    f = d["Adj Close"] / d["Close"]                                   # dividend-adjustment factor
    out = pd.DataFrame({"Open": d.Open, "High": d.High, "Low": d.Low, "Close": d.Close,
                        "AdjOpen": d.Open * f, "AdjHigh": d.High * f, "AdjLow": d.Low * f,
                        "AdjClose": d["Adj Close"], "Volume": d.Volume.astype(float)})
    out["ret"] = out.AdjClose.pct_change()                            # simple return
    out["logret"] = np.log(out.AdjClose).diff()                       # log return
    out.insert(0, "Ticker", ticker)
    return out

frames = {t: clean(t, raw[t], cal) for t in TICKERS}                       # one clean frame per stock
bench = clean(BENCH, raw[BENCH])
panel = pd.concat(frames.values()).reset_index().sort_values(["Ticker", "Date"]).reset_index(drop=True)   # combined panel
panel.to_csv(OUT / "panel_clean.csv", index=False)
print("Panel:", panel.shape, "| chronologically sorted per ticker:",
      all(frames[t].index.is_monotonic_increasing for t in TICKERS))

big = panel.loc[panel.ret.abs() > .08, ["Date", "Ticker", "ret"]].sort_values("ret")
print(f"\nDays with |return| > 8% (inspect for unadjusted corporate actions): {len(big)}")
big.head(10)

# %% [markdown]
# ### A.2 Return, price and volume distributions

# %%
def dist_row(g):
    r = g.ret.dropna(); jb = stats.jarque_bera(r)
    return pd.Series({"obs": len(r), "mean_daily_%": r.mean() * 100, "std_daily_%": r.std() * 100,
                      "ann_vol_%": r.std() * np.sqrt(252) * 100, "skew": stats.skew(r), "excess_kurtosis": stats.kurtosis(r),
                      "min_%": r.min() * 100, "max_%": r.max() * 100, "JB_pvalue": jb.pvalue,
                      "median_volume_mn": g.Volume.median() / 1e6, "total_return_%": (g.AdjClose.iloc[-1] / g.AdjClose.iloc[0] - 1) * 100})
dist = panel.groupby("Ticker").apply(dist_row)
dist.to_csv(TAB / "A2_distribution_summary.csv"); dist

# %%
fig, axes = plt.subplots(2, 4, figsize=(17, 6.5)); xs = np.linspace(-.08, .08, 200)
for ax, t in zip(axes.ravel(), TICKERS):
    r = frames[t].ret.dropna()
    ax.hist(r, bins=80, range=(-.08, .08), density=True, alpha=.7, color="#3b6ea5")
    ax.plot(xs, stats.norm.pdf(xs, r.mean(), r.std()), "r--", lw=1.2, label="Normal fit")
    ax.set_title(f"{t}  (kurt {stats.kurtosis(r):.1f})", fontsize=10)
axes[0, 0].legend(); fig.suptitle("Daily simple-return distributions vs normal — fat tails everywhere", y=1.02)
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(15, 4.5))
for t in TICKERS: axes[0].plot(frames[t].AdjClose / frames[t].AdjClose.iloc[0] * 100, lw=1, label=t.replace(".NS", ""))
axes[0].plot(bench.AdjClose / bench.AdjClose.iloc[0] * 100, "k--", lw=1.5, label="NIFTY 50")
axes[0].set_title("Adj Close rebased to 100"); axes[0].legend(ncol=3, fontsize=8)
sns.boxplot(data=panel.assign(logvol=np.log10(panel.Volume.replace(0, np.nan))), x="Ticker", y="logvol", ax=axes[1], color="#9ec1e0")
axes[1].set_title("log10(Volume) by stock"); axes[1].tick_params(axis="x", rotation=40)
plt.show()

# %% [markdown]
# ### A.3 Per-stock visualisation: price, daily returns, 21-day rolling volatility, volume
# (all eight stocks; figures also saved to `outputs/figures/`)

# %%
def stock_dashboard(t):
    d = frames[t]; fig, ax = plt.subplots(4, 1, figsize=(13, 8.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1, 1, 1]})
    ax[0].plot(d.Close, color="#9aa", lw=.8, label="Close"); ax[0].plot(d.AdjClose, color="#1f4e79", lw=1.1, label="Adj Close")
    ax[0].set_ylabel("Price (₹)"); ax[0].legend(loc="upper left"); ax[0].set_title(f"{t} — {UNIVERSE[t]}")
    ax[1].bar(d.index, d.ret * 100, width=1.0, color=np.where(d.ret >= 0, "#2a9d8f", "#e76f51")); ax[1].set_ylabel("Return %")
    ax[2].plot(d.ret.rolling(21).std() * np.sqrt(252) * 100, color="#8338ec"); ax[2].set_ylabel("21d vol % (ann.)")
    ax[3].bar(d.index, d.Volume / 1e6, width=1.0, color="#6c757d"); ax[3].plot(d.Volume.rolling(20).mean() / 1e6, color="#fb8500", lw=1)
    ax[3].set_ylabel("Volume (mn)")
    fig.savefig(FIG / f"A3_{t.replace('.NS','')}_dashboard.png", dpi=110); return fig

for t in TICKERS:
    stock_dashboard(t); plt.show()

# %% [markdown]
# ## Phase B — Technical-indicator engineering
# All indicators are computed **per stock, on adjusted OHLCV, using only data up to and including day *t*** (causal
# rolling / exponential windows — nothing is centred, back-filled or look-ahead). Wilder smoothing = EMA with
# `alpha = 1/n`. Raw *level* indicators (SMA, EMA, Bollinger bands, OBV, ATR…) are non-stationary and not comparable across
# stocks, so the **model features are scale-free transformations** of them (ratios, z-scores, bounded oscillators);
# this is also what makes a pooled multi-stock model legitimate.
#
# **Decision timing:** the forecast is made *after the close of day t*, using the day-*t* close, for the direction of
# day *t+1*:  `UP = 1 if AdjClose(t+1) > AdjClose(t) else 0`. Features therefore need no extra shift; the label is
# the only forward-looking object and is never used as a predictor. A causality unit-test is run below.

# %%
def wilder(s, n): return s.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()

def true_range(h, l, c):
    pc = c.shift(); return pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)

def rsi(c, n=14):
    d = c.diff(); return 100 - 100 / (1 + wilder(d.clip(lower=0), n) / wilder((-d).clip(lower=0), n))

def adx(h, l, c, n=14):
    up, dn = h.diff(), -l.diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=h.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=h.index)
    atr = wilder(true_range(h, l, c), n)
    pdi, mdi = 100 * wilder(plus, n) / atr, 100 * wilder(minus, n) / atr
    return wilder(100 * (pdi - mdi).abs() / (pdi + mdi), n), pdi, mdi

def mfi(h, l, c, v, n=14):
    tp = (h + l + c) / 3; rmf = tp * v; d = tp.diff()
    return 100 - 100 / (1 + rmf.where(d > 0, 0).rolling(n).sum() / rmf.where(d < 0, 0).rolling(n).sum())

def roll_mdd(c, n=60):
    return c.rolling(n).apply(lambda a: (a / np.maximum.accumulate(a) - 1).min(), raw=True)

def build_features(d: pd.DataFrame, mkt_ret: pd.Series | None = None) -> pd.DataFrame:
    """d: clean frame for ONE ticker. Returns indicator table (levels + scale-free model features)."""
    o, h, l, c, v = d.AdjOpen, d.AdjHigh, d.AdjLow, d.AdjClose, d.Volume
    f = pd.DataFrame(index=d.index)
    # ---- Trend ----
    for n in (10, 20, 50, 100, 200): f[f"SMA_{n}"] = c.rolling(n).mean()
    f["EMA_12"], f["EMA_26"] = c.ewm(span=12, adjust=False, min_periods=12).mean(), c.ewm(span=26, adjust=False, min_periods=26).mean()
    f["MACD"] = f.EMA_12 - f.EMA_26; f["MACD_signal"] = f.MACD.ewm(span=9, adjust=False, min_periods=9).mean()
    f["MACD_hist"] = f.MACD - f.MACD_signal
    f["ADX_14"], f["PLUS_DI"], f["MINUS_DI"] = adx(h, l, c)
    # ---- Momentum ----
    f["RSI_14"] = rsi(c); f["ROC_10"] = c.pct_change(10) * 100
    ll, hh = l.rolling(14).min(), h.rolling(14).max()
    f["STOCH_K"] = 100 * (c - ll) / (hh - ll); f["STOCH_D"] = f.STOCH_K.rolling(3).mean()
    f["WILLR_14"] = -100 * (hh - c) / (hh - ll)
    # ---- Volatility ----
    m20, s20 = c.rolling(20).mean(), c.rolling(20).std()
    f["BB_mid"], f["BB_upper"], f["BB_lower"] = m20, m20 + 2 * s20, m20 - 2 * s20
    f["BB_width"] = (f.BB_upper - f.BB_lower) / m20; f["BB_pctB"] = (c - f.BB_lower) / (f.BB_upper - f.BB_lower)
    f["ATR_14"] = wilder(true_range(h, l, c), 14); f["RET_STD_20"] = d.ret.rolling(20).std()
    # ---- Volume / price-volume ----
    f["OBV"] = (np.sign(c.diff()).fillna(0) * v).cumsum(); f["VOL_SMA_20"] = v.rolling(20).mean()
    f["VOL_CHG_1"] = (v / v.shift().replace(0, np.nan) - 1).fillna(0)   # prev-day zero-volume glitch → neutral 0 change
    f["MFI_14"] = mfi(h, l, c, v)
    # ---- Return & risk ----
    for n in (1, 5, 20): f[f"RET_LAG_{n}"] = c.pct_change(n)
    f["RET_STD_10"] = d.ret.rolling(10).std(); f["MDD_60"] = roll_mdd(c, 60)
    f["GAP_RET"] = o / c.shift() - 1; f["OC_RET"] = c / o - 1; f["HL_RANGE"] = (h - l) / c
    # ---- Scale-free MODEL features (stationary, comparable across stocks) ----
    X = pd.DataFrame(index=d.index)
    for n in (10, 20, 50, 100, 200): X[f"close_to_sma{n}"] = c / f[f"SMA_{n}"] - 1
    X["sma10_to_sma50"] = f.SMA_10 / f.SMA_50 - 1; X["sma50_to_sma200"] = f.SMA_50 / f.SMA_200 - 1
    X["ema12_to_ema26"] = f.EMA_12 / f.EMA_26 - 1
    X["macd_pct"] = f.MACD / c * 100; X["macd_signal_pct"] = f.MACD_signal / c * 100; X["macd_hist_pct"] = f.MACD_hist / c * 100
    X["adx14"], X["plus_di"], X["minus_di"] = f.ADX_14, f.PLUS_DI, f.MINUS_DI
    X["rsi14"], X["roc10"], X["stoch_k"], X["stoch_d"], X["willr14"] = f.RSI_14, f.ROC_10, f.STOCH_K, f.STOCH_D, f.WILLR_14
    X["bb_width"], X["bb_pctb"] = f.BB_width, f.BB_pctB
    X["atr_pct"] = f.ATR_14 / c * 100; X["ret_std20"] = f.RET_STD_20 * 100; X["ret_std10"] = f.RET_STD_10 * 100
    X["vol_ratio_ma20"] = v / f.VOL_SMA_20; X["vol_chg1"] = f.VOL_CHG_1.clip(-3, 3)
    X["obv_slope10"] = (f.OBV - f.OBV.shift(10)) / v.rolling(10).sum()      # net signed volume share over 10d, in [-1, 1]
    X["mfi14"] = f.MFI_14
    for n in (1, 5, 20): X[f"ret_lag{n}"] = f[f"RET_LAG_{n}"] * 100
    X["mdd60"] = f.MDD_60 * 100; X["gap_ret"] = f.GAP_RET * 100; X["oc_ret"] = f.OC_RET * 100; X["hl_range"] = f.HL_RANGE * 100
    X["vol_regime"] = f.RET_STD_10 / d.ret.rolling(60).std()                  # short vs medium-term volatility
    if mkt_ret is not None:                                                   # market context (NIFTY 50), same causal rule
        m = mkt_ret.reindex(d.index)
        X["mkt_ret1"] = m * 100; X["mkt_ret5"] = (1 + m).rolling(5).apply(np.prod, raw=True).sub(1) * 100
    X = X.replace([np.inf, -np.inf], np.nan)
    return pd.concat([f.add_prefix("ind_"), X], axis=1)

MODEL_FEATURES = [c for c in build_features(frames[TICKERS[0]], bench.ret).columns if not c.startswith("ind_")]
print(f"{len(MODEL_FEATURES)} scale-free model features, e.g.", MODEL_FEATURES[:8])

# %% [markdown]
# ### B.1 Indicator dictionary — formula, look-back and financial intuition

# %%
IND_DOC = pd.DataFrame([
 ("Trend","SMA 10/20/50/100/200","mean of last n closes","10–200d","Smoothed trend; price above a long SMA = established up-trend. Model uses close/SMA − 1 and SMA crossovers."),
 ("Trend","EMA 12 / 26","exp.-weighted mean, span n","12d, 26d","Faster reaction than SMA; basis of MACD."),
 ("Trend","MACD, signal, histogram","EMA12 − EMA26; signal = EMA9(MACD)","12/26/9","Momentum of the trend; histogram > 0 = bullish acceleration."),
 ("Trend","ADX (+DI / −DI)","Wilder-smoothed |+DI − −DI| / (+DI + −DI)","14d","Trend *strength* regardless of direction; >25 ≈ trending, <20 ≈ range-bound."),
 ("Momentum","RSI","100 − 100/(1+RS), RS = Wilder avg gain / avg loss","14d","Overbought (>70) / oversold (<30) — mean-reversion vs. momentum signal."),
 ("Momentum","ROC","(C_t / C_{t−n} − 1)·100","10d","Raw speed of price change."),
 ("Momentum","Stochastic %K, %D","100(C − LL_n)/(HH_n − LL_n); %D = 3d SMA of %K","14d, 3d","Where the close sits inside its recent range."),
 ("Momentum","Williams %R","−100(HH_n − C)/(HH_n − LL_n)","14d","Inverse of %K; extreme readings flag stretched moves."),
 ("Volatility","Bollinger bands (upper/mid/lower, width, %B)","SMA20 ± 2σ(20d); width=(U−L)/M; %B=(C−L)/(U−L)","20d","Width = volatility regime; %B = position within the band (stretch)."),
 ("Volatility","ATR","Wilder avg of True Range (max of H−L, |H−C₋₁|, |L−C₋₁|)","14d","Typical daily range incl. gaps; model uses ATR/Close."),
 ("Volatility","Rolling σ of returns","std of daily returns","10d, 20d","Realised volatility; volatility clusters, so it is a strong risk predictor."),
 ("Volume","OBV (→ obv_slope10)","cumulative sign(ΔC)·Volume; slope = ΔOBV₁₀ / ΣVolume₁₀","10d","Whether volume is flowing in on up-days (accumulation) or down-days (distribution)."),
 ("Volume","Volume MA / ratio / change","V/SMA20(V); V_t/V_{t−1} − 1","20d, 1d","Unusual participation often accompanies information arrival."),
 ("Volume","MFI","100 − 100/(1+ money-flow ratio), typical-price × volume","14d","Volume-weighted RSI — price pressure confirmed by traded value."),
 ("Return/Risk","Lagged returns","C_t / C_{t−n} − 1","1d, 5d, 20d","Short-term reversal / medium-term momentum effects."),
 ("Return/Risk","Rolling max drawdown","min_t(C/runmax(C) − 1)","60d","Recent stress experienced by the stock."),
 ("Return/Risk","Gap, open-to-close, H−L range","O_t/C_{t−1} − 1; C/O − 1; (H−L)/C","1d","Overnight vs intraday information; intraday volatility."),
 ("Return/Risk","Vol regime","σ₁₀ / σ₆₀","10d/60d","Is volatility currently rising or falling relative to normal."),
 ("Market","NIFTY 50 return (1d, 5d)","Index return at close of t","1d, 5d","Systematic market context shared by all stocks."),
], columns=["Family", "Indicator", "Formula", "Look-back", "Financial intuition"])
IND_DOC.to_csv(TAB / "B1_indicator_dictionary.csv", index=False); IND_DOC

# %% [markdown]
# ### B.2 Build feature table, define the leakage-safe target, and run leakage tests

# %%
feat = {t: build_features(frames[t], bench.ret) for t in TICKERS}

def build_panel_table():
    parts = []
    for t in TICKERS:
        d = frames[t]; F = feat[t].copy()
        F["Ticker"] = t; F["ret_t"] = d.ret
        F["fwd_ret"] = d.ret.shift(-1)                                        # next-day simple return (economics only)
        F["y"] = np.where(d.AdjClose.shift(-1).notna(), (d.AdjClose.shift(-1) > d.AdjClose).astype(float), np.nan)
        parts.append(F.reset_index())
    return pd.concat(parts, ignore_index=True)

full = build_panel_table()
latest_rows = full[full.y.isna()].groupby("Ticker").tail(1)                    # most recent day: no label yet (used for live prediction)
labelled = full[full.y.notna()]
data = labelled.dropna(subset=MODEL_FEATURES).reset_index(drop=True)           # drop ONLY rolling-window warm-up rows; nothing back-filled
data["y"] = data.y.astype(int)

# --- leakage tests ---
# (1) Causality: features computed on data truncated at date T must equal features computed on the full history at T.
rng = np.random.default_rng(SEED); ok = True
for t in rng.choice(TICKERS, 3, replace=False):
    for T in rng.choice(frames[t].index[250:-5], 3, replace=False):
        part = build_features(frames[t].loc[:T], bench.ret.loc[:T]).loc[T, MODEL_FEATURES]
        whole = feat[t].loc[T, MODEL_FEATURES]
        ok &= bool(np.allclose(part.values.astype(float), whole.values.astype(float), equal_nan=True, rtol=1e-9, atol=1e-9))
print("Causality test (features at T unchanged if future data deleted):", "PASS" if ok else "FAIL")
assert ok
# (2) Label alignment: y_t must equal 1{ret_{t+1} > 0}
chk = data.merge(panel[["Date", "Ticker", "ret"]].assign(next_ret=lambda x: x.groupby("Ticker").ret.shift(-1))[["Date", "Ticker", "next_ret"]], on=["Date", "Ticker"])
assert ((chk.next_ret > 0).astype(int) == chk.y).all(); print("Label alignment test: PASS (y_t = 1{AdjClose_{t+1} > AdjClose_t})")
# (3) Only warm-up rows were removed: dropped rows are the earliest rows of each stock
drop_info = labelled.assign(has_nan=labelled[MODEL_FEATURES].isna().any(axis=1)).groupby("Ticker").apply(
    lambda g: pd.Series({"rows": len(g), "dropped_warmup": int(g.has_nan.sum()), "first_valid": g.loc[~g.has_nan, "Date"].min().date(),
                         "nan_after_first_valid": int(g.loc[g.Date >= g.loc[~g.has_nan, "Date"].min(), "has_nan"].sum())}))
print(drop_info); assert (drop_info.nan_after_first_valid == 0).all()

SPLIT = np.where(data.Date <= TRAIN_END, "train", np.where(data.Date <= VAL_END, "val", "test"))
data["split"] = SPLIT
summ = data.groupby("split").agg(rows=("y", "size"), start=("Date", "min"), end=("Date", "max"), pct_up=("y", "mean")).loc[["train", "val", "test"]]
summ.to_csv(TAB / "B2_split_summary.csv"); summ

# %% [markdown]
# **Reading the split table.** The first ~200 rows per stock are consumed by the 200-day SMA warm-up (they are dropped,
# not filled). Class balance (`pct_up`) is close to 50/50, so accuracy is meaningful but F1, balanced accuracy and
# ROC-AUC are reported too. Train/validation/test boundaries are by **calendar date for all stocks simultaneously**, so no
# stock "sees the future" of another.

# %%
corr = data.loc[data.split == "train", MODEL_FEATURES].corr(method="spearman")
fig, ax = plt.subplots(figsize=(13, 10.5))
sns.heatmap(corr, cmap="vlag", center=0, vmin=-1, vmax=1, ax=ax, cbar_kws={"shrink": .7}, xticklabels=True, yticklabels=True)
ax.set_title("Spearman correlation of model features (training period) — many indicators carry overlapping information")
ax.tick_params(labelsize=7); fig.savefig(FIG / "B2_feature_correlation.png", dpi=110); plt.show()
pairs = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().rename("rho").reset_index()
pairs = pairs[pairs.rho.abs() > .85].sort_values("rho", key=abs, ascending=False)
print(f"{len(pairs)} feature pairs with |ρ| > 0.85 (importance of such features is shared/unstable):"); pairs.head(12)
