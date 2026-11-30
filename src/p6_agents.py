# %% [markdown]
# ## Phase I — Agent-based workflow with human oversight (optional advanced component)
# Eight task-specific agents wrap the pipeline stages built above. Each agent has **one responsibility**, consumes the artifacts of
# its upstream agents, and returns a typed `Artifact` (payload + self-checks + UTC timestamp + schema version). A
# **Supervisor** runs them in dependency order, refuses to continue if an upstream artifact is missing or malformed, validates timestamps and
# cross-artifact consistency, flags anything suspicious, and prepares a report whose status is **`PENDING_HUMAN_REVIEW`** — the
# workflow never self-approves; a named human must record a decision, which is written to an audit log.
#
# ```
# DataAcq → IndicatorEng → MarketPrediction → Explainability
#                    └──────→ Forecasting ─────────┤
#                                   Portfolio ←────┤→ Recommendation          all → Supervisor → HUMAN REVIEW
# ```

# %%
from dataclasses import dataclass, field
from typing import Any

def now_utc(): return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")

@dataclass
class Artifact:
    agent: str; payload: dict; checks: list = field(default_factory=list); warnings: list = field(default_factory=list)
    created_utc: str = field(default_factory=now_utc); schema_version: str = "1.0"; status: str = "OK"
    def check(self, name, ok, detail=""):
        self.checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok: self.status = "FAILED"
        return ok
    def warn(self, msg): self.warnings.append(msg); self.status = "OK_WITH_WARNINGS" if self.status == "OK" else self.status

class Agent:
    name = "base"; requires: tuple = ()
    def run(self, ctx: dict) -> Artifact: raise NotImplementedError

class DataAcquisitionAgent(Agent):
    name = "1_data_acquisition"
    def run(self, ctx):
        a = Artifact(self.name, {}); rawd = {t: fetch(t) for t in ctx["tickers"] + [ctx["benchmark"]]}      # cached download; ticker validity = non-empty response
        for t in ctx["tickers"]: a.check(f"ticker {t} valid (NSE '.NS', non-empty)", t.endswith(".NS") and len(rawd[t]) > 1000, f"{len(rawd[t])} rows")
        cal_ = rawd[ctx["benchmark"]].index; rep = pd.DataFrame([audit(t, rawd[t], cal_) for t in ctx["tickers"]]).set_index("ticker")
        a.check("same window for every stock", rep.first_date.nunique() == 1 and rep.last_date.nunique() == 1, f"{rep.first_date.iloc[0]} → {rep.last_date.iloc[0]}")
        a.check("no duplicates / missing values / non-positive prices", (rep[["duplicate_dates", "missing_values", "nonpositive_prices"]].sum().sum() == 0))
        if rep.extra_non_nifty_days.sum(): a.warn(f"{int(rep.extra_non_nifty_days.sum())} non-trading rows found vs NIFTY calendar (removed in cleaning)")
        if rep.zero_volume_days.sum(): a.warn(f"{int(rep.zero_volume_days.sum())} zero-volume stock-days flagged")
        a.payload = {"quality_report": rep, "last_date": str(max(d.index.max() for d in rawd.values()).date()), "tickers": ctx["tickers"]}; return a

class IndicatorEngineeringAgent(Agent):
    name = "2_indicator_engineering"; requires = ("1_data_acquisition",)
    def run(self, ctx):
        a = Artifact(self.name, {}); fr = {t: clean(t, fetch(t), fetch(ctx["benchmark"]).index) for t in ctx["tickers"]}; bm = clean(ctx["benchmark"], fetch(ctx["benchmark"]))
        ft = {t: build_features(fr[t], bm.ret) for t in ctx["tickers"]}
        first_ok = {t: ft[t][MODEL_FEATURES].dropna().index[0] for t in ctx["tickers"]}
        a.check("look-back: first valid row ≥ 200 sessions after start (SMA-200 warm-up respected)", all(fr[t].index.get_loc(first_ok[t]) >= 199 for t in ctx["tickers"]))
        a.check("no NaN after warm-up", all(ft[t].loc[first_ok[t]:, MODEL_FEATURES].isna().sum().sum() == 0 for t in ctx["tickers"]))
        t0 = ctx["tickers"][0]; T = ft[t0].index[-30]
        a.check("causality spot-check (feature at T unchanged when future deleted)", np.allclose(build_features(fr[t0].loc[:T], bm.ret.loc[:T]).loc[T, MODEL_FEATURES].values.astype(float), ft[t0].loc[T, MODEL_FEATURES].values.astype(float), equal_nan=True))
        table = pd.concat({t: ft[t][MODEL_FEATURES].iloc[-1] for t in ctx["tickers"]}, axis=1).T
        a.payload = {"feature_table_latest": table, "n_features": len(MODEL_FEATURES), "as_of": str(table.index.size and max(ft[t].index[-1] for t in ctx["tickers"]).date())}; return a

class MarketPredictionAgent(Agent):
    name = "3_market_prediction"; requires = ("2_indicator_engineering",)
    def run(self, ctx):
        a = Artifact(self.name, {}); pr = fit_production()
        a.check("probabilities within [0,1]", bool(((pr["P"].values >= 0) & (pr["P"].values <= 1)).all()))
        a.check("model uses frozen feature list", list(pr["models"][BEST_CONV][:-1].transform(pr["latest"][SELECTED]).shape)[1] == len(SELECTED))
        m = res_static_sel.loc[BEST_CONV]; a.payload = {"p_up": pr["p_up"], "confidence": pr["confidence"], "model": BEST_CONV, "model_version": pr["version"],
                                                       "as_of": str(pr["asof"].date()), "test_metrics": m.to_dict()}
        if m.roc_auc < .53: a.warn(f"weak model: out-of-sample AUC {m.roc_auc:.3f} — UP/DOWN probabilities are close to a coin-flip; downstream down-weights them")
        return a

class ExplainabilityAgent(Agent):
    name = "4_explainability"; requires = ("3_market_prediction",)
    def run(self, ctx):
        a = Artifact(self.name, {}); mdl = fitted_sel[BEST_CONV]
        pi_ = permutation_importance(mdl, va[SELECTED], va.y, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
        top = pd.Series(pi_.importances_mean, index=SELECTED).sort_values(ascending=False)
        a.check("importances computed on validation data only", True); a.check("has ≥ 3 indicators", len(top) >= 3)
        a.payload = {"top_indicators": top.head(5).round(4).to_dict(), "note": "Importance = association used by the fitted model; NOT evidence of causality. Correlated indicators share importance."}
        if top.iloc[0] < .003: a.warn("even the top indicator has a negligible importance → no dominant predictive indicator")
        return a

class ForecastingAgent(Agent):
    name = "5_forecasting"; requires = ("2_indicator_engineering",)
    def run(self, ctx):
        a = Artifact(self.name, {}); fc = pd.DataFrame([latest_forecast(t) for t in ctx["tickers"]]).set_index("Ticker")        # time-aware model fits (see Phase F)
        a.check("volatility forecasts positive", bool((fc["vol_21d_ann_%"] > 0).all())); a.check("95 % interval ordered", bool((fc["fc_ret_lo95_%"] < fc["fc_ret_hi95_%"]).all()))
        a.payload = {"forecasts": fc, "walk_forward_evidence": {"mean_RMSE_ARIMA": float(avg.loc["ARIMA", "RMSE"]), "mean_RMSE_zero_baseline": float(avg.loc["Zero-return baseline", "RMSE"]),
                     "QLIKE_GJR": float(vavg.loc["GJR-GARCH(1,1)", "QLIKE(r²)"]), "QLIKE_rolling20": float(vavg.loc["Rolling-20d", "QLIKE(r²)"])}}
        if avg.loc["ARIMA", "RMSE"] >= avg.loc["Zero-return baseline", "RMSE"]: a.warn("return forecasts do not beat the zero-return baseline out-of-sample; treat them as uncertain")
        return a

class PortfolioAgent(Agent):
    name = "6_portfolio"; requires = ("5_forecasting",)
    def run(self, ctx):
        a = Artifact(self.name, {}); d = rets.index[-1]; mu, cov, corr = estimates(d)
        vol = ctx["artifacts"]["5_forecasting"].payload["forecasts"]["vol_1d_ann_%"].values / 100; c2 = corr * np.outer(vol, vol)
        W = pd.DataFrame({"Equal-weight": w_equal(mu, cov), "Min-variance": w_minvar(mu, cov), "Max-Sharpe": w_maxsharpe(mu, cov), "Min-variance (GJR-vol forecast)": opt(lambda w: w @ c2 @ w, lambda w: 2 * c2 @ w)}, index=TICKERS)
        a.check("weights sum to 1", bool(np.allclose(W.sum(), 1))); a.check(f"long-only and ≤ {MAX_W:.0%} cap", bool((W.values >= -1e-9).all() and (W.values <= MAX_W + 1e-6).all()))
        a.payload = {"weights": W, "assumptions": {"capital": INIT_CAP, "rebalance": "monthly", "long_only": True, "max_weight": MAX_W, "cost_bps_per_side": COST_BPS + SLIP_BPS, "rf": RF_ANN,
                     "taxes_and_market_impact": "excluded", "estimation": f"{LOOKBACK}d Ledoit-Wolf covariance, data up to {d.date()}"}, "as_of": str(d.date())}; return a

class RecommendationAgent(Agent):
    name = "7_recommendation"; requires = ("3_market_prediction", "5_forecasting", "6_portfolio")
    def run(self, ctx):
        a = Artifact(self.name, {}); inv = ctx["investor"]; rec = recommend(inv["profile"], inv["horizon_months"], inv["max_drawdown"], verbose=False)
        wl = rec["watchlist"]; a.check("every stock has an explicit reason", bool(wl.reason.str.len().gt(10).all()))
        cap_feasible = len(rec["weights"]) * MAX_W >= 1 - 1e-9
        a.check("weights (if any) sum to 1 and respect the cap when the cap is feasible", len(rec["weights"]) == 0 or (abs(rec["weights"].sum() - 1) < 1e-6 and (rec["weights"].max() <= MAX_W + 1e-6 or not cap_feasible)))
        if "note" in rec["risk_summary"]: a.warn(rec["risk_summary"]["note"])
        if len(rec["weights"]) == 0: a.warn("no stock passes the investor's risk filters")
        if rec["skill_factor"] < .5: a.warn(f"model-skill factor {rec['skill_factor']:.2f}: ranking driven mainly by risk/liquidity/momentum, not by UP-probability")
        a.payload = {"investor": inv, "watchlist": wl[["rank", "score", "eligible", "reason"]], "weights": rec["weights"], "risk_summary": rec["risk_summary"], "model_date": str(rec["model_date"]), "disclaimer": rec["disclaimer"]}; return a

class SupervisorAgent(Agent):
    name = "8_supervisor"
    def __init__(self, agents): self.agents = agents
    def run(self, ctx):
        arts, log = {}, []; ctx["artifacts"] = arts
        for ag in self.agents:                                                   # 1. dependency check → run → record
            missing = [r for r in ag.requires if r not in arts or arts[r].status == "FAILED"]
            if missing: log.append(f"BLOCKED {ag.name}: missing/failed upstream {missing}"); break
            arts[ag.name] = ag.run(ctx); log.append(f"{arts[ag.name].created_utc}  {ag.name:26s} → {arts[ag.name].status}  ({sum(c['passed'] for c in arts[ag.name].checks)}/{len(arts[ag.name].checks)} checks)")
        sup = Artifact(self.name, {})
        sup.check("all upstream outputs exist", all(ag.name in arts for ag in self.agents))
        ts = [arts[k].created_utc for k in arts]; sup.check("timestamps monotonic in execution order", ts == sorted(ts))
        sup.check("schema: required payload keys present", all(k in arts[a_].payload for a_, k in (("3_market_prediction", "p_up"), ("5_forecasting", "forecasts"), ("6_portfolio", "weights"), ("7_recommendation", "watchlist"))))
        asofs = {arts["2_indicator_engineering"].payload["as_of"], arts["3_market_prediction"].payload["as_of"], arts["6_portfolio"].payload["as_of"], arts["1_data_acquisition"].payload["last_date"]}
        sup.check("same as-of date across data, features, predictions, portfolio", len(asofs) == 1, str(sorted(asofs)))
        sup.check("same ticker universe everywhere", set(arts["3_market_prediction"].payload["p_up"].index) == set(arts["5_forecasting"].payload["forecasts"].index) == set(arts["6_portfolio"].payload["weights"].index) == set(ctx["tickers"]))
        rec_w = arts["7_recommendation"].payload["weights"]; sup.check("recommended tickers ⊆ universe", set(rec_w.index) <= set(ctx["tickers"]))
        for a_ in arts.values():
            for w_ in a_.warnings: sup.warn(f"[{a_.agent}] {w_}")
            if a_.status == "FAILED": sup.warn(f"[{a_.agent}] has FAILED checks")
        report = {"generated_utc": now_utc(), "status": "PENDING_HUMAN_REVIEW", "investor_profile": ctx["investor"], "as_of": sorted(asofs),
                  "supervisor_checks": sup.checks, "flags": sup.warnings, "execution_log": log,
                  "headline": {"model": arts["3_market_prediction"].payload["model"], "test_AUC": round(arts["3_market_prediction"].payload["test_metrics"]["roc_auc"], 3),
                               "watchlist_top3": arts["7_recommendation"].payload["watchlist"].query("eligible").head(3).index.tolist(),
                               "weights": {k: round(float(v), 3) for k, v in rec_w.items()}},
                  "disclaimer": arts["7_recommendation"].payload["disclaimer"]}
        sup.payload = {"report": report}; arts[self.name] = sup; return sup

    @staticmethod
    def human_review(report, reviewer, decision, notes=""):
        """Human-in-the-loop gate. The workflow itself never calls this; a person records APPROVED / REJECTED / REVISE."""
        assert decision in ("APPROVED", "REJECTED", "REVISE"); entry = {"time_utc": now_utc(), "reviewer": reviewer, "decision": decision, "notes": notes, "report_generated_utc": report["generated_utc"]}
        with open(OUT / "audit_log.jsonl", "a") as f: f.write(json.dumps(entry) + "\n")
        report["status"] = decision; return entry

AGENTS = [DataAcquisitionAgent(), IndicatorEngineeringAgent(), MarketPredictionAgent(), ExplainabilityAgent(), ForecastingAgent(), PortfolioAgent(), RecommendationAgent()]
CTX = {"tickers": TICKERS, "benchmark": BENCH, "investor": {"profile": "balanced", "horizon_months": 12, "max_drawdown": 0.30, "universe": "NIFTY 50 subset (8 NSE stocks)"}}
SUP = SupervisorAgent(AGENTS); sup_art = SUP.run(CTX); REPORT = sup_art.payload["report"]
print("EXECUTION LOG"); [print(" ", l) for l in REPORT["execution_log"]]
print("\nSUPERVISOR CHECKS"); [print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['check']} {c['detail']}") for c in REPORT["supervisor_checks"]]
print("\nFLAGS RAISED FOR THE HUMAN REVIEWER"); [print("  ⚠", w) for w in REPORT["flags"]]
print(f"\nREPORT STATUS: {REPORT['status']}  — awaiting human decision (no auto-approval).")

# %%
json.dump(REPORT, open(OUT / "final_report_for_human_review.json", "w"), indent=2, default=str)
print(json.dumps(REPORT["headline"], indent=2, default=str))
# A person would now read the report and record a decision, e.g.:
#   SupervisorAgent.human_review(REPORT, reviewer="<name>", decision="APPROVED" | "REJECTED" | "REVISE", notes="...")
# which appends to outputs/audit_log.jsonl and updates the status. It is intentionally NOT executed here.

# %% [markdown]
# **Human-oversight design points**
# 1. Agents never act outside their remit and cannot overwrite upstream artifacts.
# 2. The Supervisor blocks the chain if an upstream artifact is missing or has failed checks (`BLOCKED …`).
# 3. Weak-model and no-skill situations are *surfaced as flags* rather than hidden.
# 4. The final status stays `PENDING_HUMAN_REVIEW`; approval requires an explicit, logged human decision.
# 5. Every artifact is timestamped and versioned, so a reviewer can see which data date and model version produced a recommendation.
