# %% [markdown]
# ## Phase E — Neural-network prediction (same task, same features, same untouched test period)
# **Inputs:** the **frozen compact indicator set** from Phase D. **Task:** next-session UP/DOWN. Two architectures:
#
# * **MLP** — feed-forward network on the indicator vector at day *t*.
# * **GRU** — recurrent network on the previous **30 trading days** of the same indicators (sequence per stock).
#   Sequence windows are built **inside each split**, so a window never straddles train/validation/test.
#
# Training protocol: features standardised with **training-period** mean/std; binary cross-entropy; Adam; **early stopping on
# validation loss** (restore best weights); dropout + L2 (weight decay). Each network is trained with 5 random seeds
# and we report the mean ± sd and the seed-ensemble, because single neural-net runs on noisy financial data are unstable.

# %%
import torch, torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
torch.set_num_threads(4)
HP = dict(hidden=(32, 16), dropout=0.3, weight_decay=1e-3, lr=1e-3, batch_size=128, max_epochs=150, patience=12, seeds=(0, 1, 2, 3, 4))
HP_SEQ = dict(seq_len=30, gru_hidden=24, dropout=0.3, weight_decay=1e-3, lr=1e-3, batch_size=128, max_epochs=100, patience=10, seeds=(0, 1, 2))

class MLP(nn.Module):
    def __init__(self, d, hidden=(32, 16), dropout=.3):
        super().__init__(); L, i = [], d
        for h in hidden: L += [nn.Linear(i, h), nn.ReLU(), nn.Dropout(dropout)]; i = h
        self.net = nn.Sequential(*L, nn.Linear(i, 1))                 # logit; sigmoid applied inside BCEWithLogits / at inference
    def forward(self, x): return self.net(x).squeeze(-1)

class GRUNet(nn.Module):
    def __init__(self, d, hidden=24, dropout=.3):
        super().__init__(); self.gru = nn.GRU(d, hidden, batch_first=True); self.drop = nn.Dropout(dropout); self.out = nn.Linear(hidden, 1)
    def forward(self, x): o, _ = self.gru(x); return self.out(self.drop(o[:, -1])).squeeze(-1)

def fit_net(make, Xtr, ytr, Xva, yva, lr, wd, bs, max_epochs, patience, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    net = make(); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd); lossf = nn.BCEWithLogitsLoss()
    dl = DataLoader(TensorDataset(torch.tensor(Xtr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)), batch_size=bs, shuffle=True)  # shuffling *mini-batches of training rows* is fine; time order inside splits is untouched
    Xv, yv = torch.tensor(Xva, dtype=torch.float32), torch.tensor(yva, dtype=torch.float32)
    best, best_state, bad, hist = np.inf, None, 0, []
    for ep in range(max_epochs):
        net.train(); tl = 0
        for xb, yb in dl:
            opt.zero_grad(); l = lossf(net(xb), yb); l.backward(); opt.step(); tl += l.item() * len(xb)
        net.eval()
        with torch.no_grad(): vl = lossf(net(Xv), yv).item()
        hist.append((tl / len(Xtr), vl))
        if vl < best - 1e-4: best, best_state, bad = vl, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= patience: break
    net.load_state_dict(best_state); net.eval(); return net, np.array(hist), int(np.argmin(hist[:, 1] if False else [h[1] for h in hist])) + 1

def predict(net, X):
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor(X, dtype=torch.float32))).numpy()

# ---- scaling: parameters learned on TRAIN rows only ----
sc_nn = StandardScaler().fit(tr[SELECTED]); Xtr_s, Xva_s, Xte_s = (np.clip(sc_nn.transform(d[SELECTED]), -5, 5) for d in (tr, va, te))   # clip guards extreme outliers
runs, hists, ep_best = [], [], []
for s in HP["seeds"]:
    net, h, eb = fit_net(lambda: MLP(len(SELECTED), HP["hidden"], HP["dropout"]), Xtr_s, tr.y.values, Xva_s, va.y.values,
                         HP["lr"], HP["weight_decay"], HP["batch_size"], HP["max_epochs"], HP["patience"], s)
    runs.append(predict(net, Xte_s)); hists.append(h); ep_best.append(eb)
mlp_seed_metrics = pd.DataFrame([metrics(te.y, p) for p in runs])
mlp_ens = np.mean(runs, axis=0)
print("MLP epochs trained per seed:", [len(h) for h in hists], "| best epoch per seed:", ep_best)
print("MLP test metrics across 5 seeds (mean ± sd):"); print(pd.DataFrame({"mean": mlp_seed_metrics.mean(), "sd": mlp_seed_metrics.std()}).round(4).T.to_string())

fig, ax = plt.subplots(figsize=(7.5, 4))
for i, h in enumerate(hists): ax.plot(h[:, 0], color="#1f4e79", alpha=.5, label="train loss" if i == 0 else None); ax.plot(h[:, 1], color="#e76f51", alpha=.6, label="validation loss" if i == 0 else None)
ax.axhline(np.log(2), color="k", ls=":", lw=1, label="ln 2 (coin-flip)"); ax.set_xlabel("epoch"); ax.set_ylabel("BCE loss"); ax.legend()
ax.set_title("MLP learning curves (5 seeds) — validation loss rises as the net starts to memorise")
fig.savefig(FIG / "E1_mlp_learning_curves.png", dpi=110); plt.show()

# %% [markdown]
# ### E.1 GRU on 30-day sequences (windows built within each split)

# %%
L = HP_SEQ["seq_len"]
def make_seq(df, scaler, feats, L):
    """Per ticker, build windows of L consecutive trading days located ENTIRELY inside `df` (one chronological split)."""
    X, y, key = [], [], []
    for t, g in df.sort_values("Date").groupby("Ticker"):
        a = np.clip(scaler.transform(g[feats]), -5, 5); yy = g.y.values; dd = g.Date.values
        for i in range(L - 1, len(g)):
            X.append(a[i - L + 1:i + 1]); y.append(yy[i]); key.append((dd[i], t))
    return np.array(X, dtype=np.float32), np.array(y), pd.DataFrame(key, columns=["Date", "Ticker"])
Str, ytr_s, ktr = make_seq(tr, sc_nn, SELECTED, L); Sva, yva_s, kva = make_seq(va, sc_nn, SELECTED, L); Ste, yte_s, kte = make_seq(te, sc_nn, SELECTED, L)
print("Sequence tensors:", Str.shape, Sva.shape, Ste.shape, "| first test prediction date:", kte.Date.min().date(), "(first", L - 1, "test days per stock are used only as window history)")
assert kte.Date.min() > te.Date.min() and (kte.Date >= te.Date.min()).all()             # no window reaches back before the test split

gru_runs, gru_hist = [], []
for s in HP_SEQ["seeds"]:
    net, h, _ = fit_net(lambda: GRUNet(len(SELECTED), HP_SEQ["gru_hidden"], HP_SEQ["dropout"]), Str, ytr_s, Sva, yva_s,
                        HP_SEQ["lr"], HP_SEQ["weight_decay"], HP_SEQ["batch_size"], HP_SEQ["max_epochs"], HP_SEQ["patience"], s)
    gru_runs.append(predict(net, Ste)); gru_hist.append(h)
gru_ens = np.mean(gru_runs, axis=0)
print("GRU epochs trained per seed:", [len(h) for h in gru_hist])

# %% [markdown]
# ### E.2 Fair comparison on the identical test rows
# Because the GRU needs a 30-day history inside the test split, **all models are compared on the same rows** (those the GRU can
# predict). The conventional benchmark is the best compact-feature model; the majority-class prior is the floor.

# %%
key_te = te[["Date", "Ticker", "y", "fwd_ret"]].copy()
cmp = kte.merge(key_te, on=["Date", "Ticker"], how="left"); assert (cmp.y.values == yte_s).all()
def lookup(pred_vec):                                         # align a full-test prediction vector to the GRU rows
    m = key_te.assign(p=pred_vec).set_index(["Date", "Ticker"]).p; return m.loc[list(zip(kte.Date, kte.Ticker))].values
rows = {
    "Majority (prior)": lookup(pred_static_sel["Majority (prior)"]),
    "Logistic (L2)": lookup(pred_static_sel["Logistic (L2)"]),
    f"Best conventional: {BEST_CONV}": lookup(pred_static_sel[BEST_CONV]),
    "MLP (5-seed ensemble)": lookup(mlp_ens), "GRU-30d (3-seed ensemble)": gru_ens}
cmp_tab = pd.DataFrame({k: metrics(yte_s, v) for k, v in rows.items()}).T
cmp_tab["n_test_rows"] = len(yte_s); cmp_tab.to_csv(TAB / "E2_nn_vs_conventional.csv"); cmp_tab

# %%
ind = pd.DataFrame({"MLP single-seed mean": mlp_seed_metrics.mean(), "MLP sd": mlp_seed_metrics.std()}).T
gru_seed = pd.DataFrame([metrics(yte_s, p) for p in gru_runs])
print("Seed-to-seed variation (full-test for MLP; GRU on its rows):")
print(pd.DataFrame({"MLP acc": mlp_seed_metrics.accuracy, "MLP AUC": mlp_seed_metrics.roc_auc}).describe().loc[["mean", "std", "min", "max"]].round(4).T.to_string())
print(pd.DataFrame({"GRU acc": gru_seed.accuracy, "GRU AUC": gru_seed.roc_auc}).describe().loc[["mean", "std", "min", "max"]].round(4).T.to_string())

fig, ax = plt.subplots(figsize=(8, 4.2)); names = list(rows); vals = [roc_auc_score(yte_s, rows[n]) if "Majority" not in n else .5 for n in names]
ax.barh(names[::-1], vals[::-1], color="#3b6ea5"); ax.axvline(.5, color="r", ls="--"); ax.set_xlim(.45, max(.6, max(vals) + .02)); ax.set_xlabel("Test ROC-AUC")
ax.set_title("Test ROC-AUC on identical rows (0.5 = no skill)"); fig.savefig(FIG / "E2_auc_comparison.png", dpi=110); plt.show()

# %% [markdown]
# ### E.3 Model card for the networks
# | Item | MLP | GRU |
# |---|---|---|
# | Input | frozen compact indicator set (see D.2), standardised on train, clipped ±5σ | same indicators, 30-day window |
# | Architecture | `d → 32 → 16 → 1`, ReLU, dropout 0.3, sigmoid output | 1 GRU layer (24 units) → dropout 0.3 → sigmoid output |
# | Loss / optimiser | binary cross-entropy / Adam, lr 1e-3, L2 weight-decay 1e-3 | same |
# | Batch size / max epochs | 128 / 150 | 128 / 100 |
# | Early stopping | stop after 12 epochs without ≥ 1e-4 validation-loss improvement; restore best weights | 10 epochs |
# | Seeds | 5 (ensemble = mean probability) | 3 |
# | Split discipline | scaler fit on train; windows inside a split | windows never cross splits |
#
# **Overfitting check.** Look at the learning curves: training loss keeps falling while validation loss bottoms out almost
# immediately and then rises — a signature of a weak signal being memorised. The decisive question is not "is accuracy above
# 50 %?" but "does the network beat the simpler models **and** the majority benchmark by a margin larger than the seed-to-seed
# spread?" — answered by the tables above.
