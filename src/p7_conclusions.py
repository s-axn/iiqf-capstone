# %% [markdown]
# ## Conclusions — answers to the five research questions
# *(numbers below are generated from the results above, so they always match the executed notebook)*

# %%
from IPython.display import Markdown
sel_best = res_static_sel.loc[BEST_CONV]; wf_best = res_wf_sel.loc[BEST_CONV]
nn_row = cmp_tab.loc["MLP (5-seed ensemble)"]; gru_row = cmp_tab.loc["GRU-30d (3-seed ensemble)"]
net_sh = econ_sel.loc["signal net of cost", "sharpe(rf=0)"]; bh_sh = econ_sel.loc["buy&hold (EW)", "sharpe(rf=0)"]; net_cum = econ_sel.loc["signal net of cost", "cum_ret_%"]
best_sig_p = sig.drop("Majority (prior)")["p_value(acc>majority)"].min()
rs = PERF[f"Sharpe(rf={RF_ANN:.1%})"].drop("NIFTY 50 (benchmark)"); bestS = rs.idxmax(); minDD = PERF["max_drawdown_%"].drop("NIFTY 50 (benchmark)").idxmax()
topbal = RECS["balanced"]["watchlist"].query("eligible").head(3).index.str.replace(".NS", "", regex=False).tolist()
topcon = RECS["conservative"]["watchlist"].query("eligible").head(3).index.str.replace(".NS", "", regex=False).tolist()
topgro = RECS["growth"]["watchlist"].query("eligible").head(3).index.str.replace(".NS", "", regex=False).tolist()
best_conv_auc = cmp_tab.loc[[i for i in cmp_tab.index if i.startswith("Best conventional")][0], "roc_auc"]
nn_verdict = ("and neither neural network beats the best conventional model on identical rows (AUC differences are inside the seed-to-seed spread)." if max(nn_row.roc_auc, gru_row.roc_auc) <= best_conv_auc + .005
              else "and a neural network scores slightly higher AUC than the conventional model, but within the seed-to-seed spread, so no reliable improvement can be claimed.")
skill_txt = (f"Because the classifier's edge is not statistically demonstrable (skill factor {SKILL:.2f}; lower-95 % AUC bound {AUC_LCB:.3f}), the engine's ranking is driven almost entirely by forecast volatility, drawdown, liquidity and momentum rather than by the UP-probability — and says so."
             if SKILL < .5 else f"The classifier shows some demonstrable edge (skill factor {SKILL:.2f}), so its UP-probability receives a meaningful, but still limited, weight.")
md = f"""
**Q1 — Will the market rise or fall next session?**  Essentially a coin-flip. On the untouched test period ({te.Date.min().date()} → {te.Date.max().date()}, {len(te):,} stock-days,
{te.y.mean():.1%} UP days) the best conventional model by validation AUC (**{BEST_CONV}**) reaches test AUC **{sel_best.roc_auc:.3f}** / accuracy **{sel_best.accuracy:.3f}**
(walk-forward: AUC {wf_best.roc_auc:.3f}, accuracy {wf_best.accuracy:.3f}); the MLP ensemble reaches AUC {nn_row.roc_auc:.3f} and the GRU {gru_row.roc_auc:.3f} on identical rows.
No model's accuracy beats the majority-class benchmark with statistical significance (smallest p-value {best_sig_p:.2f}), {nn_verdict}
Turned into a long/flat daily strategy, the signal has Sharpe **{net_sh:.2f}** after 15 bps costs (cum. return {net_cum:.1f} %) versus {bh_sh:.2f} for buy-and-hold — **not economically meaningful**.
This is the expected result for liquid large-caps over one day: the edge, if any, is far smaller than costs.

**Q2 — Which indicators matter most?**  Ranked by the average of permutation importance, SHAP, L1-logistic and RFE (Phase D), the frozen compact set is
`{', '.join(SELECTED[:8])}`{' …' if len(SELECTED) > 8 else ''} (k = {len(SELECTED)}). Volume/participation, distance from short-term averages, overnight gaps and market (NIFTY) return feature near the top, but importances are
small, unstable and shared among correlated indicators — they describe what the fitted model uses, **not** causes of price moves.

**Q3 — What do forecasts say about returns and risk?**  *Returns:* 1-day ARIMA/SARIMAX forecasts do **not** beat a zero-return baseline (mean RMSE {avg.loc['ARIMA','RMSE']:.3f} vs {avg.loc['Zero-return baseline','RMSE']:.3f}; Diebold-Mariano p ≈ {avg.loc['ARIMA','DM_p_vs_zero']:.2f}); 95 % intervals are well calibrated ({avg.loc['ARIMA','PI95_coverage']:.0%} coverage) but wide relative to any expected return.
*Risk:* volatility **is** forecastable — GJR-GARCH has the best QLIKE ({vavg.loc['GJR-GARCH(1,1)','QLIKE(r²)']:.3f}) versus EWMA {vavg.loc['EWMA(0.94)','QLIKE(r²)']:.3f} and 20-day rolling {vavg.loc['Rolling-20d','QLIKE(r²)']:.3f}. Forecast volatility therefore feeds the risk filters and the volatility-aware portfolio.

**Q4 — How should capital be allocated?**  Out-of-sample (monthly rebalance, 15 bps costs, ≤ 30 % per stock, long-only) the highest Sharpe among the four systematic strategies was **{bestS}** ({rs.max():.2f}); the shallowest drawdown came from **{minDD}** ({PERF.loc[minDD,'max_drawdown_%']:.1f} %).
NIFTY 50 returned {PERF.loc['NIFTY 50 (benchmark)','cum_return_%']:.1f} % (Sharpe {PERF.loc['NIFTY 50 (benchmark)'].iloc[3]:.2f}, max DD {PERF.loc['NIFTY 50 (benchmark)','max_drawdown_%']:.1f} %) whereas equal-weight returned {PERF.loc['Equal-weight','cum_return_%']:.1f} % — the 8-stock universe itself lagged the index in this window,
so **no allocation method rescued it**; min-variance reduced volatility but not drawdown here. Differences between strategies come from one ~23-month window and are not statistically conclusive.

**Q5 — Which stocks match which investor?**  (12-month horizon, default drawdown limits, as of {RECS['balanced']['model_date']}) conservative → **{', '.join(topcon)}**; balanced → **{', '.join(topbal)}**; growth → **{', '.join(topgro)}**.
{skill_txt}

### Limitations (please read)
* Single universe of 8 large caps, one test window (2025-01 → 2026-11) that was weak for these stocks; results can change materially in other regimes.
* Daily direction signals were tested with a fixed 0.5 threshold, no position-sizing by confidence, and a simple cost model (no market impact, no taxes).
* Importance rankings are model-dependent and unstable under correlation; they are not causal.
* The compact-feature size *k* had a floor of 8 (validation AUC differences between *k* were within one standard error).
* Yahoo Finance data can contain vendor glitches (we found and handled a dummy non-trading-day row and zero-volume days).
* Prototype only — **not investment advice**; forecasts are uncertain and users must independently assess suitability.
"""
display(Markdown(md))
