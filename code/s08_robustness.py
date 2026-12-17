"""Step 8: robustness checks reported in the revised manuscript.

LISA with 9,999 permutations and false-discovery-rate control; CRITIC weights without the
log transform; equal-weight and irradiation-led TOPSIS benchmarks; coupling between suitability
and trigger price through settlement distance; static NPV at the median price; volatility without
2021-2023; LSMC triggers under a mean-reverting (Ornstein-Uhlenbeck) log price; real-price check.
Run after s03_models.py. Writes output/robustness.json.
"""
import io, json, urllib.request
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import adfuller
import libpysal, esda

ROOT = Path(__file__).resolve().parent.parent
D, O = ROOT / "data", ROOT / "output"
g = gpd.read_file(O / "grid_results.gpkg")
S = json.load(open(O / "summary.json"))
out = {}

# ---- LISA robustness
W = libpysal.weights.Queen.from_dataframe(g, use_index=False, silence_warnings=True); W.transform = "r"
lisa = esda.Moran_Local(g.CC.values, W, permutations=9999, seed=42)
rej = multipletests(lisa.p_sim, alpha=0.05, method="fdr_bh")[0]
out["min_neighbours"] = int(min(W.cardinalities.values())); out["islands"] = len(W.islands)
for name, mask in [("p05", lisa.p_sim < 0.05), ("p01", lisa.p_sim < 0.01), ("fdr05", rej)]:
    q = lisa.q[mask]
    out[f"lisa_{name}"] = {"HH": int((q == 1).sum()), "LH": int((q == 2).sum()), "LL": int((q == 3).sum()), "HL": int((q == 4).sum())}


# ---- TOPSIS helper (same as s03)
def topsis(crit, benefit, w=None):
    X = crit.values; mn, mx = X.min(0), X.max(0)
    Z = np.where(benefit, (X - mn) / (mx - mn), (mx - X) / (mx - mn))
    sd = Z.std(0, ddof=1); R = np.corrcoef(Z, rowvar=False); Cj = sd * (1 - R).sum(0)
    wc = Cj / Cj.sum() if w is None else np.asarray(w, float)
    V = Z / np.sqrt((Z ** 2).sum(0)) * wc
    dp = np.sqrt(((V - V.max(0)) ** 2).sum(1)); dn = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    return dn / (dp + dn), wc


base = pd.DataFrame({"C1": g.E_y, "C2": np.log1p(g.d_town), "C3": np.log1p(g.d_road), "C4": g.WS10M, "C5": np.log1p(g.pop150)})
ben = np.array([1, 0, 0, 0, 1], bool)
top = 67
topset = lambda s: set(pd.Series(np.asarray(s)).nlargest(top).index)
ov = lambda a, b: len(topset(a) & topset(b)) / top
raw = pd.DataFrame({"C1": g.E_y, "C2": g.d_town, "C3": g.d_road, "C4": g.WS10M, "C5": g.pop150})
ccr, wr = topsis(raw, ben)
out["no_log"] = dict(weights=wr.round(3).tolist(), rho_with_CC=stats.spearmanr(g.CC, ccr)[0], top_overlap_CC=ov(g.CC, ccr))
Q, I0, cL = 11.8e6, 691.0, 0.49e6 / 200e3
for nm, w in [("equal", np.ones(5) / 5), ("irradiation_led", [0.40, 0.15, 0.15, 0.15, 0.15])]:
    c, _ = topsis(base, ben, w)
    idx = list(topset(c))
    out[nm] = dict(rho_with_CC=stats.spearmanr(g.CC, c)[0], top_overlap_CC=ov(g.CC, c), rho_with_yield=stats.spearmanr(c, g.E_y)[0],
                   top_overlap_yield=ov(c, g.E_y), inv_bn=Q * (I0 + cL * g.d_town.iloc[idx].mean()) / 1e9)
# Shannon entropy weights (conflict-agnostic objective benchmark)
X = base.values; Zn = np.where(ben, (X - X.min(0)) / (X.max(0) - X.min(0)), (X.max(0) - X) / (X.max(0) - X.min(0))) + 1e-9
Pm = Zn / Zn.sum(0); E = -(Pm * np.log(Pm)).sum(0) / np.log(len(Zn)); we = (1 - E) / (1 - E).sum()
ce, _ = topsis(base, ben, we)
out["entropy"] = dict(weights=we.round(3).tolist(), rho_with_CC=stats.spearmanr(g.CC, ce)[0], top_overlap_CC=ov(g.CC, ce),
                      rho_with_yield=stats.spearmanr(ce, g.E_y)[0], top_overlap_yield=ov(ce, g.E_y))
for drop in (["C2"], ["C2", "C5"]):
    keep = [k for k in base.columns if k not in drop]
    c, _ = topsis(base[keep], np.array([k in ("C1", "C5") for k in keep]))
    out["drop_" + "_".join(drop)] = dict(rho_with_Pstar=stats.spearmanr(c, g.P_star)[0])
out["NPV_med_range"] = [float(g.NPV_med.min()), float(g.NPV_med.max())]

# ---- gas price process
gas = pd.read_csv(D / "gas_eu.csv", parse_dates=[0]); gas.columns = ["d", "p"]
gs = gas[gas.d >= "2000-01-01"].reset_index(drop=True); x = np.log(gs.p.values); ret = np.diff(x); dd = gs.d.values[1:]
crisis = (dd >= np.datetime64("2021-01-01")) & (dd <= np.datetime64("2023-12-31"))
sig_all, sig_ex = ret.std(ddof=1) * np.sqrt(12), ret[~crisis].std(ddof=1) * np.sqrt(12)
ar = sm.OLS(x[1:], sm.add_constant(x[:-1])).fit(); a_, b_ = ar.params
kappa = -12 * np.log(b_); mu = a_ / (1 - b_); sig_ou = np.std(ar.resid, ddof=2) * np.sqrt(2 * kappa / (1 - b_ ** 2))
out["sigma_all"], out["sigma_excl_2021_23"] = sig_all, sig_ex
out["ar1"] = dict(b=b_, se=ar.bse[1], kappa=kappa, half_life=np.log(2) / kappa, long_run_price=np.exp(mu), sigma_ou=sig_ou)

P0, r, n, deg = S["P0"], 0.08, 25, 0.005
t = np.arange(1, n + 1); disc = (1 + r) ** -t; degf = (1 - deg) ** (t - 1); A = (degf * disc).sum()
T, N = 5, 20000; Zs = np.random.default_rng(42).standard_normal((N, T)); beta = 1 / (1 + r)


def model(kind, sig, kap=None, m=None):
    if kind == "gbm":
        return (lambda xt: np.exp(np.atleast_1d(xt)) * A), (lambda X, z: X - 0.5 * sig ** 2 + sig * z)
    e = np.exp(-kap); sd1 = sig * np.sqrt((1 - np.exp(-2 * kap)) / (2 * kap))
    ek, vk = np.exp(-kap * t), sig ** 2 / (2 * kap) * (1 - np.exp(-2 * kap * t))
    G = lambda xt: (np.exp(ek * (np.atleast_1d(xt)[:, None] - m) + m + 0.5 * vk) * degf * disc).sum(1)
    return G, (lambda X, z: m + (X - m) * e + sd1 * z)


def lsmc(G, step, h, x0):
    X = np.empty((N, T + 1)); X[:, 0] = x0
    for s in range(1, T + 1): X[:, s] = step(X[:, s - 1], Zs[:, s - 1])
    pay = np.column_stack([G(X[:, s]) for s in range(T + 1)]) - h
    cf = np.maximum(pay[:, T], 0)
    for s in range(T - 1, 0, -1):
        cf = cf * beta; itm = pay[:, s] > 0
        if itm.sum() > 30:
            c = np.polyfit(X[itm, s], cf[itm], 3); ex = pay[itm, s] > np.polyval(c, X[itm, s])
            idx = np.where(itm)[0][ex]; cf[idx] = pay[idx, s]
    return pay[0, 0], (cf * beta).mean()


def trigger(G, step, h):
    lo, hi = np.log(0.25), np.log(400.0)
    for _ in range(26):
        mid = 0.5 * (lo + hi); v, c = lsmc(G, step, h, mid)
        hi, lo = (mid, lo) if v >= c else (hi, mid)
    return float(np.exp(hi))


hs = {"min": g.hurdle.min(), "median": g.hurdle.median(), "max": g.hurdle.max()}
specs = {"gbm_full": ("gbm", sig_all, None, None), "gbm_excl_2021_23": ("gbm", sig_ex, None, None),
         "ou_estimated": ("ou", sig_ou, kappa, mu), "ou_half_life_2y": ("ou", sig_ou, np.log(2) / 2, mu)}
for lab, (kind, sg, kp, m) in specs.items():
    G, step = model(kind, sg, kp, m)
    res = {}
    for k, h in hs.items():
        v, c = lsmc(G, step, h, np.log(P0))
        res[k] = dict(P_star=trigger(G, step, h), invest_now_at_P0=bool(v >= c))
    out[lab] = res

# ---- real prices (US CPI, 2024 dollars)
try:
    cpi = pd.read_csv(io.StringIO(urllib.request.urlopen("https://fred.stlouisfed.org/graph/fredgraph.csv?id=CPIAUCSL", timeout=30).read().decode()))
    cpi.columns = ["d", "cpi"]; cpi["d"] = pd.to_datetime(cpi.d)
    mm = gs.merge(cpi, on="d", how="left"); mm["cpi"] = mm.cpi.ffill().bfill()
    mm["pr"] = mm.p * mm.cpi[mm.d.dt.year == 2024].mean() / mm.cpi
    rr = np.diff(np.log(mm.pr.values)); hist = mm[(mm.d >= "2010-01-01") & (mm.d <= "2025-12-31")].pr.values
    fr = [(hist >= v).mean() for v in g.P_star]
    out["real"] = dict(sigma=rr.std(ddof=1) * np.sqrt(12), adf_p=adfuller(np.log(mm.pr.values), regression="c", autolag="AIC")[1],
                       share_months_range=[min(fr), max(fr)])
except Exception as e:
    out["real"] = f"CPI download failed: {e!r}"

json.dump(out, open(O / "robustness.json", "w"), indent=1, default=lambda o: np.asarray(o).tolist())
print(json.dumps(out, indent=1, default=lambda o: np.asarray(o).tolist()))
