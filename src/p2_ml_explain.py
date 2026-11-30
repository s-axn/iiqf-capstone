# %% [markdown]
# ## Phase C — Machine-learning market-direction prediction (next-session UP / DOWN)
# **Approach.** One **pooled panel model** across the 8 stocks (≈ 10× more rows than a per-stock model). Because every
# feature is scale-free, a stock's *ticker identity is deliberately not a feature* — otherwise the model could simply memorise
# each stock's historic drift. Per-stock results are still reported.
#
# **Protocol**
# 1. *Train* ≤ 2023-12-31 → *Validation* 2024 → *Test* 2025-01-01 onward (never touched while choosing models/features).
# 2. Hyper-parameters: a small pre-declared grid per model is fitted on **train** and scored on **validation** (ROC-AUC).
# 3. **Static test**: chosen configuration fitted on train only → scored once on test.
# 4. **Walk-forward test** (expanding window, refit every ~63 trading days with train+val+past-test data) for robustness.
# 5. Every model is a `Pipeline(imputer → scaler → classifier)`, so scaling/imputation are learned on training rows only.
# 6. Decision threshold fixed at 0.5 (class balance ≈ 50/50). Economic value is judged **after transaction costs**.

# %%
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             balanced_accuracy_score, confusion_matrix, ConfusionMatrixDisplay)
import xgboost as xgb, lightgbm as lgb

tr, va, te = (data[data.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
print({k: len(v) for k, v in dict(train=tr, val=va, test=te).items()},
      "| UP share:", {k: round(v.y.mean(), 3) for k, v in dict(train=tr, val=va, test=te).items()})

def pipe(clf, scale=True):
    return Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler() if scale else "passthrough"), ("clf", clf)])

# model name → (factory(params), list of hyper-parameter candidates)  — grid declared up-front, small on purpose
MODEL_GRID = {
    "Majority (prior)":     (lambda **p: pipe(DummyClassifier(strategy="prior")), [{}]),
    "Logistic (L2)":        (lambda **p: pipe(LogisticRegression(max_iter=2000, **p)), [{"C": c} for c in (0.003, 0.03, 0.3)]),
    "Decision Tree":        (lambda **p: pipe(DecisionTreeClassifier(random_state=SEED, **p), False),
                             [{"max_depth": d, "min_samples_leaf": m} for d in (3, 5) for m in (50, 150)]),
    "Random Forest":        (lambda **p: pipe(RandomForestClassifier(n_estimators=200, max_features="sqrt", n_jobs=-1, random_state=SEED, **p), False),
                             [{"max_depth": d, "min_samples_leaf": m} for d in (4, 8) for m in (20, 60)]),
    "HistGradientBoosting": (lambda **p: pipe(HistGradientBoostingClassifier(learning_rate=0.05, l2_regularization=1.0, random_state=SEED, **p), False),
                             [{"max_depth": 3, "max_iter": i, "min_samples_leaf": 50} for i in (60, 150)]),
    "XGBoost":              (lambda **p: pipe(xgb.XGBClassifier(learning_rate=0.05, subsample=.8, colsample_bytree=.8, n_jobs=4, random_state=SEED, eval_metric="logloss", **p), False),
                             [{"n_estimators": n, "max_depth": d} for n in (80, 200) for d in (2, 3)]),
    "LightGBM":             (lambda **p: pipe(lgb.LGBMClassifier(learning_rate=0.05, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, n_jobs=4, random_state=SEED, verbose=-1, **p), False),
                             [{"n_estimators": n, "num_leaves": k} for n in (80, 200) for k in (4, 12)]),
}

def metrics(y, p, thr=0.5):
    yh = (np.asarray(p) >= thr).astype(int); y = np.asarray(y)
    try: auc = roc_auc_score(y, p)
    except ValueError: auc = np.nan
    return {"accuracy": accuracy_score(y, yh), "balanced_acc": balanced_accuracy_score(y, yh),
            "precision": precision_score(y, yh, zero_division=0), "recall": recall_score(y, yh, zero_division=0),
            "f1": f1_score(y, yh, zero_division=0), "roc_auc": auc, "pct_pred_up": yh.mean()}

def select_and_fit(features, verbose=True):
    """Grid on validation (fit on train only) → best config per model. Returns dict name → (params, val_table_rows)."""
    best, rows = {}, []
    for name, (fac, grid) in MODEL_GRID.items():
        res = []
        for g in grid:
            m = fac(**g).fit(tr[features], tr.y); p = m.predict_proba(va[features])[:, 1]
            res.append((roc_auc_score(va.y, p) if name != "Majority (prior)" else .5, g, metrics(va.y, p)))
        a, g, mt = max(res, key=lambda r: r[0]); best[name] = g
        rows.append({"model": name, "best_params": g, "val_auc": a, "val_acc": mt["accuracy"], "val_f1": mt["f1"]})
    return best, pd.DataFrame(rows).set_index("model")

best_all, val_tab = select_and_fit(MODEL_FEATURES)
val_tab

# %% [markdown]
# ### C.1 Static test evaluation (fitted on train, chosen on validation, scored once on test)

# %%
def static_test(features, best, name_filter=None):
    preds, rows, models = {}, [], {}
    for name, (fac, _) in MODEL_GRID.items():
        m = fac(**best[name]).fit(tr[features], tr.y); p = m.predict_proba(te[features])[:, 1]
        preds[name], models[name] = p, m
        rows.append({"model": name, **metrics(te.y, p)})
    return pd.DataFrame(rows).set_index("model"), preds, models

res_static, pred_static, fitted_all = static_test(MODEL_FEATURES, best_all)
print(f"Test rows: {len(te)} | class balance (UP): {te.y.mean():.3f} | majority-class accuracy: {max(te.y.mean(), 1 - te.y.mean()):.3f}")
res_static.to_csv(TAB / "C1_static_test_metrics_all_features.csv"); res_static

# %% [markdown]
# ### C.2 Walk-forward (expanding window) evaluation over the test period
# Every ~63 trading days (≈ a quarter) the model is refitted on *all labelled rows dated before the block*, using the
# hyper-parameters chosen on validation, and predicts the next block. This is how the model would be run in practice.

# %%
test_dates = np.array(sorted(data.loc[data.split == "test", "Date"].unique()))
BLOCKS = [test_dates[i:i + 63] for i in range(0, len(test_dates), 63)]

def walk_forward(name, features, params):
    fac = MODEL_GRID[name][0]; out = []
    for blk in BLOCKS:
        past = data[data.Date < blk[0]]; cur = data[data.Date.isin(blk)]
        m = fac(**params).fit(past[features], past.y)
        out.append(cur[["Date", "Ticker", "y", "fwd_ret"]].assign(proba=m.predict_proba(cur[features])[:, 1]))
    return pd.concat(out, ignore_index=True)

wf_all = {n: walk_forward(n, MODEL_FEATURES, best_all[n]) for n in MODEL_GRID}
res_wf = pd.DataFrame({n: metrics(d.y, d.proba) for n, d in wf_all.items()}).T
print(f"{len(BLOCKS)} walk-forward blocks; first test date {pd.Timestamp(test_dates[0]).date()}"); res_wf.to_csv(TAB / "C2_walkforward_metrics_all_features.csv"); res_wf

# %% [markdown]
# ### C.3 Confusion matrices, class balance and per-stock results

# %%
tree_models = [m for m in MODEL_GRID if m not in ("Majority (prior)",)]
fig, axes = plt.subplots(2, 4, figsize=(15, 6.8))
for ax, n in zip(axes.ravel(), MODEL_GRID):
    yh = (pred_static[n] >= .5).astype(int)
    ConfusionMatrixDisplay(confusion_matrix(te.y, yh, labels=[0, 1]), display_labels=["DOWN", "UP"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{n}\nacc {accuracy_score(te.y, yh):.3f}", fontsize=9); ax.grid(False)
axes.ravel()[-1].axis("off"); fig.suptitle("Static test confusion matrices (rows = actual, columns = predicted)", y=1.02)
fig.savefig(FIG / "C3_confusion_matrices.png", dpi=110); plt.show()

best_conv_static = val_tab.drop("Majority (prior)").val_auc.idxmax()          # chosen on VALIDATION AUC — never on test
per_stock = te.assign(p=pred_static[best_conv_static]).groupby("Ticker").apply(
    lambda g: pd.Series({"n": len(g), "UP_share": g.y.mean(), **{k: metrics(g.y, g.p)[k] for k in ("accuracy", "balanced_acc", "f1", "roc_auc")}}))
print(f"Per-stock static-test results for the conventional model with the best VALIDATION AUC (all features): {best_conv_static}"); per_stock

# %% [markdown]
# ### C.4 Is it economically meaningful after transaction costs?
# Signal → position: **long (1) if P(UP) ≥ 0.5, else flat (0)**, equal-weight across stocks, one-way cost = **15 bps**
# (brokerage + STT/charges + slippage) charged every time a position is opened or closed. Compared with a no-cost
# equal-weight buy-and-hold of the same stocks. Daily signals are very turnover-heavy, which is exactly what costs punish.

# %%
def econ(pred_df, cost_bps=15, thr=0.5, label=""):
    """pred_df: Date, Ticker, proba, fwd_ret (next-day simple return)."""
    d = pred_df.sort_values(["Ticker", "Date"]).copy()
    d["pos"] = (d.proba >= thr).astype(float)
    d["trade"] = d.groupby("Ticker").pos.diff().abs().fillna(d.pos)               # 0→1 or 1→0 ; first-day entry counts
    d["gross"] = d.pos * d.fwd_ret; d["net"] = d.gross - d.trade * cost_bps / 1e4
    daily = d.groupby("Date").agg(gross=("gross", "mean"), net=("net", "mean"), bh=("fwd_ret", "mean"), trades=("trade", "mean"), exposure=("pos", "mean"))
    def stat(r):
        eq = (1 + r).cumprod(); mdd = (eq / eq.cummax() - 1).min()
        return {"cum_ret_%": (eq.iloc[-1] - 1) * 100, "ann_ret_%": (eq.iloc[-1] ** (252 / len(r)) - 1) * 100,
                "ann_vol_%": r.std() * np.sqrt(252) * 100, "sharpe(rf=0)": r.mean() / r.std() * np.sqrt(252), "maxDD_%": mdd * 100}
    out = pd.DataFrame({"signal gross": stat(daily.gross), "signal net of cost": stat(daily.net), "buy&hold (EW)": stat(daily.bh)}).T
    out["avg_exposure_%"] = [daily.exposure.mean() * 100] * 2 + [100.0]; out["daily_turnover_%"] = [daily.trades.mean() * 100] * 2 + [0.0]
    return out, daily

best_wf_name = best_conv_static                                          # same validation-chosen model, now run walk-forward
econ_tab, econ_daily = econ(wf_all[best_wf_name])
print(f"Economics of the walk-forward '{best_wf_name}' signal (all features), 15 bps per trade:"); econ_tab

# %% [markdown]
# **Interpretation guide.** Even when accuracy is a few points above 50 %, a daily long/flat rule must beat both
# buy-and-hold *and* its own costs. Read the table above together with the statistical-significance check below
# (is the best model's accuracy distinguishable from the majority-class benchmark?).

# %%
def binom_p(y, p, thr=.5):
    from scipy.stats import binomtest
    k = int(((np.asarray(p) >= thr).astype(int) == np.asarray(y)).sum()); n = len(y); base = max(np.mean(y), 1 - np.mean(y))
    return k / n, base, binomtest(k, n, base, alternative="greater").pvalue
sig = pd.DataFrame({n: dict(zip(["accuracy", "majority_baseline", "p_value(acc>majority)"], binom_p(d.y, d.proba))) for n, d in wf_all.items()}).T
sig.round(4)

# %% [markdown]
# ## Phase D — Which technical indicators matter?
# **All importance work is done on the training period (fit) and the validation period (evaluate / choose) — the test
# period is not touched.** Four complementary lenses are combined, because any single one is unstable when features are correlated:
#
# 1. **Permutation importance** on validation (drop in ROC-AUC when a feature is shuffled) for the best boosted model.
# 2. **SHAP values** (TreeExplainer) — global mean |SHAP| plus the sign of the feature-value/SHAP relationship.
# 3. **L1-regularised logistic regression** coefficients (sparse linear view).
# 4. **Recursive Feature Elimination** (RFE) with logistic regression.
#
# The four ranks are averaged → **ranked indicator table**; correlated twins are pruned; the compact set size *k* is chosen
# on **validation AUC only** and then **frozen** before any further test evaluation.

# %%
import shap
from sklearn.inspection import permutation_importance
from sklearn.feature_selection import RFE

boost_candidates = ["HistGradientBoosting", "XGBoost", "LightGBM", "Random Forest"]
val_auc = {n: val_tab.loc[n, "val_auc"] for n in boost_candidates}
expl_name = max(val_auc, key=val_auc.get); print("Explainer model (best validation AUC among tree ensembles):", expl_name, round(val_auc[expl_name], 4))
expl_model = MODEL_GRID[expl_name][0](**best_all[expl_name]).fit(tr[MODEL_FEATURES], tr.y)

# 1. permutation importance on validation (scored by ROC-AUC)
pi = permutation_importance(expl_model, va[MODEL_FEATURES], va.y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
perm = pd.Series(pi.importances_mean, index=MODEL_FEATURES)

# 2. SHAP on validation sample
Xva_t = pd.DataFrame(expl_model[:-1].transform(va[MODEL_FEATURES]), columns=MODEL_FEATURES)
samp = Xva_t.sample(min(1500, len(Xva_t)), random_state=SEED).sort_index()
expl = shap.TreeExplainer(expl_model[-1]) if expl_name != "HistGradientBoosting" else None
if expl is None:      # HistGradientBoosting isn't TreeExplainer-compatible in all shap versions → use model-agnostic permutation explainer on probability
    bg = shap.sample(pd.DataFrame(expl_model[:-1].transform(tr[MODEL_FEATURES]), columns=MODEL_FEATURES), 100, random_state=SEED)
    f = lambda X: expl_model[-1].predict_proba(X)[:, 1]
    sv = shap.Explainer(f, bg, algorithm="permutation")(samp.iloc[:300]); shap_vals = sv.values; samp = samp.iloc[:300]; base_val = float(np.mean(sv.base_values))
else:
    sv_raw = expl.shap_values(samp); shap_vals = sv_raw[1] if isinstance(sv_raw, list) else (sv_raw[..., 1] if np.ndim(sv_raw) == 3 else sv_raw)
    base_val = float(np.ravel(expl.expected_value)[-1])
shap_imp = pd.Series(np.abs(shap_vals).mean(0), index=MODEL_FEATURES)
shap_dir = pd.Series({f: stats.spearmanr(samp[f], shap_vals[:, i])[0] for i, f in enumerate(MODEL_FEATURES)})

# 3. L1 logistic — C picked on validation AUC
l1 = {C: MODEL_GRID["Logistic (L2)"][0](C=1).set_params(clf__penalty="l1", clf__solver="liblinear", clf__C=C).fit(tr[MODEL_FEATURES], tr.y) for C in (0.003, 0.01, 0.03, 0.1)}
C_l1 = max(l1, key=lambda C: roc_auc_score(va.y, l1[C].predict_proba(va[MODEL_FEATURES])[:, 1]))
l1_coef = pd.Series(l1[C_l1][-1].coef_[0], index=MODEL_FEATURES)

# 4. RFE with logistic (fit on train)
rfe = RFE(LogisticRegression(C=0.03, max_iter=2000), n_features_to_select=1, step=1).fit(StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(tr[MODEL_FEATURES])), tr.y)
rfe_rank = pd.Series(rfe.ranking_, index=MODEL_FEATURES)

ranks = pd.DataFrame({"perm": (-perm).rank(), "shap": (-shap_imp).rank(), "l1": (-l1_coef.abs()).rank(method="min"), "rfe": rfe_rank})
ranks["mean_rank"] = ranks.mean(axis=1)
print(f"L1 selected C={C_l1}; non-zero coefficients: {(l1_coef != 0).sum()} / {len(l1_coef)}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(15, 8))
top = shap_imp.sort_values().tail(20); axes[0].barh(top.index, top.values, color="#1f4e79"); axes[0].set_title(f"SHAP global importance — mean |SHAP| ({expl_name}, validation)")
tp = perm.sort_values().tail(20); axes[1].barh(tp.index, tp.values, color=np.where(tp.values > 0, "#2a9d8f", "#e76f51"))
axes[1].set_title("Permutation importance — drop in validation ROC-AUC"); axes[1].axvline(0, color="k", lw=.6)
fig.savefig(FIG / "D1_importance_shap_perm.png", dpi=110); plt.show()
plt.figure(figsize=(9, 7)); shap.summary_plot(shap_vals, samp, max_display=15, show=False); plt.title("SHAP beeswarm (validation sample)")
plt.savefig(FIG / "D2_shap_beeswarm.png", dpi=110, bbox_inches="tight"); plt.show()

# %% [markdown]
# **SHAP for individual predictions** — why did the model call one specific day UP or DOWN? (waterfall for the highest-
# and lowest-probability validation rows; remember SHAP explains the *model*, not the market.)

# %%
pv = expl_model.predict_proba(va[MODEL_FEATURES])[:, 1]
ex = shap.Explanation(values=shap_vals, base_values=np.full(len(samp), base_val), data=samp.values, feature_names=MODEL_FEATURES)   # units: model margin (log-odds) for tree models
p_s = pv[samp.index]; hi, lo = int(np.argmax(p_s)), int(np.argmin(p_s))
for tag, i in (("highest P(UP)", hi), ("lowest P(UP)", lo)):
    r = va.loc[samp.index[i]]; print(f"{tag}: {r.Ticker} on {r.Date.date()}  P(UP)={p_s[i]:.3f}  actual next day: {'UP' if r.y == 1 else 'DOWN'}")
    shap.plots.waterfall(ex[i], max_display=10, show=False); plt.title(f"{tag}: {r.Ticker} {r.Date.date()}"); plt.show()

# %% [markdown]
# ### D.1 Correlation-aware, ranked indicator table
# Business explanations are attached below. **Rankings describe what the fitted model uses, not what causes price moves.**

# %%
EXPLAIN = {
 "close_to_sma": "Distance of price from its n-day average: trend-following (above = up-trend) vs. mean-reversion (stretched = snap-back).",
 "sma10_to_sma50": "Short-vs-medium moving-average crossover — classic trend signal.", "sma50_to_sma200": "Golden/death-cross style long-term trend regime.",
 "ema12_to_ema26": "Fast/slow EMA spread: trend acceleration.", "macd": "MACD family: trend momentum and its change.",
 "adx14": "Strength of the prevailing trend (not its direction).", "plus_di": "Upward directional pressure.", "minus_di": "Downward directional pressure.",
 "rsi14": "Overbought/oversold — short-term reversal pressure.", "roc10": "10-day rate of change: medium-term momentum.",
 "stoch": "Position of the close within its 14-day range.", "willr14": "Williams %R — range position, extreme = stretched.",
 "bb_width": "Bollinger width: volatility regime (squeezes precede large moves).", "bb_pctb": "Position inside Bollinger band: stretch from 20-day mean.",
 "atr_pct": "Average true range as % of price: typical daily range / risk.", "ret_std": "Recent realised volatility — clustering of risk.",
 "vol_ratio_ma20": "Today's volume vs 20-day average: abnormal participation.", "vol_chg1": "Day-over-day volume change.",
 "obv_slope10": "Net signed-volume pressure (accumulation vs distribution).", "mfi14": "Volume-weighted RSI: money-flow overbought/oversold.",
 "ret_lag1": "Yesterday's return: short-term reversal / momentum.", "ret_lag5": "Weekly return: short-term reversal.", "ret_lag20": "Monthly return: medium-term momentum.",
 "mdd60": "Depth of drawdown within 60 days: stress / rebound potential.", "gap_ret": "Overnight gap: news absorbed before the open.",
 "oc_ret": "Intraday return: today's net buying/selling pressure.", "hl_range": "Intraday range: volatility today.", "vol_regime": "Short- vs medium-term volatility: rising or fading risk.",
 "mkt_ret": "NIFTY 50 return: systematic market momentum / mean-reversion."}
def explain(f):
    for k, v in EXPLAIN.items():
        if f.startswith(k): return v
    return ""

# ordered list with correlation pruning on TRAIN data (|rho| > 0.85 vs an already-kept, better-ranked feature)
order = ranks.sort_values("mean_rank").index.tolist(); corr_tr = tr[MODEL_FEATURES].corr(method="spearman").abs()
kept, twin = [], {}
for f in order:
    clash = [k for k in kept if corr_tr.loc[f, k] > .85]
    if clash: twin[f] = clash[0]
    else: kept.append(f)

imp_table = pd.DataFrame(index=MODEL_FEATURES, data={
    "rank": ranks.mean_rank.rank(method="first").astype(int), "importance_score(mean|SHAP|)": shap_imp, "perm_AUC_drop": perm,
    "L1_coef": l1_coef, "RFE_rank": rfe_rank, "avg_rank_of_4": ranks.mean_rank,
    "direction": np.where(shap_dir > .25, "↑ higher value → higher P(UP)", np.where(shap_dir < -.25, "↓ higher value → lower P(UP)", "non-monotonic / weak")),
    "redundant_with": pd.Series(twin), "explanation": [explain(f) for f in MODEL_FEATURES]}).sort_values("rank")
imp_table.index.name = "indicator"; imp_table.to_csv(TAB / "D1_ranked_indicator_table.csv")
imp_table.head(15)

# %% [markdown]
# ### D.2 Choose a compact feature set — on validation data only — and freeze it
# For *k* in {3, 5, 8, 10, 12, 15, …} the top-*k* non-redundant indicators train a logistic model and a LightGBM model on
# **train** and are scored on **validation**. Rule: take the **smallest *k* ≥ 8 whose mean validation AUC is within one standard
# error (≈ 0.013) of the best**. The floor of 8 keeps enough inputs for the neural networks; it is justified because the validation AUCs
# for different *k* all lie within about one standard error of each other (no statistical basis to prefer fewer indicators).

# %%
K_MIN, SE_TOL = 8, 0.013       # floor so downstream NN/sequence models get a meaningful input set; 0.013 ≈ 1 s.e. of an AUC on ~2,000 validation rows
ks = [k for k in (3, 5, 8, 10, 12, 15, 20) if k <= len(kept)] + [len(kept)]
rows = []
for k in sorted(set(ks)):
    fs = kept[:k]; sc = []
    for nm, mk in (("Logistic (L2)", lambda: MODEL_GRID["Logistic (L2)"][0](**best_all["Logistic (L2)"])), (expl_name, lambda: MODEL_GRID[expl_name][0](**best_all[expl_name]))):
        sc.append(roc_auc_score(va.y, mk().fit(tr[fs], tr.y).predict_proba(va[fs])[:, 1]))
    rows.append({"k": k, "val_auc_logit": sc[0], f"val_auc_{expl_name}": sc[1], "mean_val_auc": np.mean(sc)})
ktab = pd.DataFrame(rows).set_index("k"); K = int(ktab.index[(ktab.index >= K_MIN) & (ktab.mean_val_auc >= ktab.mean_val_auc.max() - SE_TOL)][0])
SELECTED = kept[:K]
json.dump({"selected_features": SELECTED, "k": K, "chosen_on": "validation 2024 only", "frozen_on": str(dt.date.today())}, open(OUT / "selected_features_FROZEN.json", "w"), indent=2)
print(ktab.round(4)); print(f"\nFROZEN compact feature set (k={K}): {SELECTED}")
final_tab = imp_table.loc[SELECTED, ["rank", "importance_score(mean|SHAP|)", "direction", "explanation"]]; final_tab

# %% [markdown]
# ### D.3 Conventional models re-evaluated on the frozen compact set
# Hyper-parameters are re-chosen on validation for the compact set; the **test period is scored once** for each model,
# so the neural network in Phase E can be compared like-for-like.

# %%
best_sel, val_tab_sel = select_and_fit(SELECTED)
res_static_sel, pred_static_sel, fitted_sel = static_test(SELECTED, best_sel)
wf_sel = {n: walk_forward(n, SELECTED, best_sel[n]) for n in MODEL_GRID}
res_wf_sel = pd.DataFrame({n: metrics(d.y, d.proba) for n, d in wf_sel.items()}).T
print("Static test, compact features:"); print(res_static_sel.round(4).to_string())
print("Walk-forward test, compact features:"); res_wf_sel.round(4)

# %%
BEST_CONV = val_tab_sel.drop("Majority (prior)").val_auc.idxmax()           # best conventional model = highest VALIDATION AUC (test never used for selection)
BEST_CONV_WF = BEST_CONV
print("Best conventional model on compact features (chosen on validation AUC):", BEST_CONV)
res_static_sel.to_csv(TAB / "D3_static_test_metrics_selected.csv"); res_wf_sel.to_csv(TAB / "D3_walkforward_metrics_selected.csv")
econ_sel, econ_sel_daily = econ(wf_sel[BEST_CONV_WF]); print(f"Economics — walk-forward {BEST_CONV_WF}, compact features, 15 bps:"); econ_sel
