"""Step 3: CRITIC-TOPSIS suitability, spatial autocorrelation, LCOE, gas opportunity cost, LSMC deferral option."""
import json, numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
from statsmodels.tsa.stattools import adfuller
import libpysal, esda
np.random.seed(42)

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D, O = str(ROOT / "data") + "/", str(ROOT / "output") + "/"
rng = np.random.default_rng(42)
g = gpd.read_file(D + "grid.gpkg")
n_all = len(g)
g = g[g.elev <= 1000].reset_index(drop=True)          # exclusion: mountain massifs (Hoggar, Tassili)
print("cells retained", len(g), "of", n_all)

# ---------------- 1. CRITIC-TOPSIS ----------------
crit = pd.DataFrame({
    "C1_yield": g.E_y,                       # benefit, kWh/kWp/yr
    "C2_town": np.log1p(g.d_town),           # cost
    "C3_road": np.log1p(g.d_road),           # cost
    "C4_wind": g.WS10M,                      # cost (soiling / sand transport)
    "C5_pop": np.log1p(g.pop150),            # benefit
})
benefit = np.array([1, 0, 0, 0, 1], bool)
X = crit.values
mn, mx = X.min(0), X.max(0)
Z = np.where(benefit, (X - mn) / (mx - mn), (mx - X) / (mx - mn))
sd = Z.std(0, ddof=1)
R = np.corrcoef(Z, rowvar=False)
Cj = sd * (1 - R).sum(0)
w = Cj / Cj.sum()
V = Z / np.sqrt((Z ** 2).sum(0)) * w
Apos, Aneg = V.max(0), V.min(0)
dpos, dneg = np.sqrt(((V - Apos) ** 2).sum(1)), np.sqrt(((V - Aneg) ** 2).sum(1))
g["CC"] = dneg / (dpos + dneg)
g["rank_mcda"] = g.CC.rank(ascending=False)
g["rank_res"] = g.E_y.rank(ascending=False)
rho, prho = stats.spearmanr(g.CC, g.E_y)
ktau, pktau = stats.kendalltau(g.rank_mcda, g.rank_res)
top = int(round(0.1 * len(g)))
ov = len(set(g.nsmallest(top, "rank_mcda").index) & set(g.nsmallest(top, "rank_res").index)) / top
g["class"] = pd.qcut(g.CC, 5, labels=["Very low", "Low", "Moderate", "High", "Very high"])

# ---------------- 2. spatial autocorrelation ----------------
W = libpysal.weights.Queen.from_dataframe(g, use_index=False, silence_warnings=True)
W.transform = "r"
mi = esda.Moran(g.CC.values, W, permutations=999)
lisa = esda.Moran_Local(g.CC.values, W, permutations=999)
lab = {1: "High-High", 2: "Low-High", 3: "Low-Low", 4: "High-Low"}
g["lisa"] = [lab[q] if p < 0.05 else "Not significant" for q, p in zip(lisa.q, lisa.p_sim)]

# ---------------- 3. LCOE ----------------
P = dict(capex=691.0, om=10.0, r=0.08, n=25, deg=0.005, line_usd_km=0.49e6, plant_kw=200e3, eta=0.40)
P["conn_kw_km"] = P["line_usd_km"] / P["plant_kw"]          # USD per kW per km
P["HR"] = 3412.14 / P["eta"] / 1e6                          # MMBtu gas per kWh
t = np.arange(1, P["n"] + 1)
disc = (1 + P["r"]) ** -t
degf = (1 - P["deg"]) ** (t - 1)
g["conn"] = P["conn_kw_km"] * g.d_town
K = P["capex"] + g.conn.values
pv_om = P["om"] * disc.sum()
pv_e = g.E_y.values * (degf * disc).sum()
g["LCOE"] = (K + pv_om) / pv_e                               # USD/kWh
g["LCOE_noconn"] = (P["capex"] + pv_om) / pv_e
g["P_be"] = g.LCOE / P["HR"]                                 # break-even gas price USD/MMBtu

# ---------------- 4. gas price process ----------------
from statsmodels.tsa.stattools import kpss, zivot_andrews
gas = pd.read_csv(D + "gas_eu.csv", parse_dates=[0]); gas.columns = ["d", "p"]
gs = gas[gas.d >= "2000-01-01"].reset_index(drop=True)
x = np.log(gs.p.values)
adf = adfuller(x, regression="c", autolag="AIC")
kp = kpss(x, regression="c", nlags="auto")
za = zivot_andrews(x, regression="c", autolag="AIC")
adf_d = adfuller(np.diff(x), regression="c", autolag="AIC")
ret = np.diff(x)
sig = ret.std(ddof=1) * np.sqrt(12)                       # annualised volatility of log returns
mu_hist = ret.mean() * 12
P0 = gs.p.iloc[-1]; d0 = gs.d.iloc[-1]
med_hist = gas[(gas.d >= "2010-01-01") & (gas.d <= "2025-12-31")].p.median()
g["OC_med"] = med_hist * P["HR"]
g["OC_now"] = P0 * P["HR"]
A = (degf * disc).sum()                                    # PV factor of degraded output


def Gfun(xt):
    """PV of gas saved per MMBtu-year under a martingale (risk-neutral, zero real drift) GBM."""
    return np.exp(xt) * A


# perpetual Dixit-Pindyck benchmark (delta = r so that the risk-neutral drift is zero)
rc = np.log(1 + P["r"])
bet = 0.5 + np.sqrt(0.25 + 2 * rc / sig ** 2)
mult_perp = bet / (bet - 1)

# ---------------- 5. LSMC deferral option (annual Bermudan, T=5) ----------------
# payoff of investing at s per kW: q*G(x_s) - K'  ->  divide by q: G(x_s) - h, with hurdle h = K'/q (USD/MMBtu-equivalent)
T, N = 5, 20000
Zs = rng.standard_normal((N, T))
beta = 1 / (1 + P["r"])


def paths(x0):
    X = np.empty((N, T + 1)); X[:, 0] = x0
    for s_ in range(1, T + 1):
        X[:, s_] = X[:, s_ - 1] - 0.5 * sig ** 2 + sig * Zs[:, s_ - 1]
    return X


def lsmc(h, x0):
    X = paths(x0)
    G = np.vstack([Gfun(X[:, s_]) for s_ in range(T + 1)]).T
    pay = G - h
    cf = np.maximum(pay[:, T], 0)
    for s_ in range(T - 1, 0, -1):
        cf = cf * beta
        itm = pay[:, s_] > 0
        if itm.sum() > 30:
            coef = np.polyfit(X[itm, s_], cf[itm], 3)
            ex = pay[itm, s_] > np.polyval(coef, X[itm, s_])
            idx = np.where(itm)[0][ex]
            cf[idx] = pay[idx, s_]
    cont0 = (cf * beta).mean()
    return pay[0, 0], cont0


def pstar(h):
    lo, hi = np.log(0.25), np.log(60.0)
    n_lo, c_lo = lsmc(h, lo)
    if n_lo >= c_lo:
        return 0.25
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        n_, c_ = lsmc(h, mid)
        if n_ >= c_: hi = mid
        else: lo = mid
    return float(np.exp(hi))


def pstatic(h):
    """price at which static NPV = 0 under the same mean-reverting expectations"""
    lo, hi = np.log(0.01), np.log(200)
    if Gfun(lo) >= h: return np.nan          # static NPV positive at any starting price
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if Gfun(mid) >= h: hi = mid
        else: lo = mid
    return float(np.exp(hi))


q = g.E_y.values * P["HR"]                                    # MMBtu saved per kW in year 1
Kp = K + pv_om
h = Kp / q
g["hurdle"] = h
hgrid = np.linspace(h.min() * 0.995, h.max() * 1.005, 25)
ps_grid = np.array([pstar(v) for v in hgrid])
g["P_star"] = np.interp(h, hgrid, ps_grid)
g["P_static"] = [pstatic(v) for v in h]
n0, c0 = zip(*[lsmc(v, np.log(P0)) for v in hgrid])
n0, c0 = np.array(n0), np.array(c0)
g["NPV0"] = q * np.interp(h, hgrid, n0)
g["ROV"] = q * np.interp(h, hgrid, np.maximum(n0, c0))
g["premium"] = g.ROV - np.maximum(g.NPV0, 0)
g["invest_now"] = P0 >= g.P_star
g["wedge"] = g.P_star / g.P_be                                # option hurdle vs static LCOE break-even
hist = gas[(gas.d >= "2010-01-01") & (gas.d <= "2025-12-31")].p.values
g["freq_invest"] = [(hist >= v).mean() for v in g.P_star]
rho3, p3 = stats.spearmanr(g.CC, g.P_star)
rho3b, p3b = stats.spearmanr(g.CC, g.wedge)
rho3c, p3c = stats.spearmanr(g.CC, g.freq_invest)
mi_ps = esda.Moran(g.P_star.values, W, permutations=999)
# option value curve for three representative hurdles (min, median, max)
curve = {}
for nm, v in [("min", h.min()), ("median", np.median(h)), ("max", h.max())]:
    pr = np.linspace(2, 30, 29)
    vals = [lsmc(v, np.log(p_)) for p_ in pr]
    curve[nm] = dict(h=float(v), P=pr.tolist(), npv=[float(a_) for a_, b_ in vals], rov=[float(max(a_, b_)) for a_, b_ in vals],
                     pstar=float(np.interp(v, hgrid, ps_grid)))
json.dump(curve, open(O + "option_curves.json", "w"))
g["NPV_med"] = q * Gfun(np.log(med_hist)) - Kp

# ---------------- outputs ----------------
g.to_file(O + "grid_results.gpkg", driver="GPKG")
g.drop(columns="geometry").to_csv(O + "grid_results.csv", index=False)
out = dict(
    n_all=n_all, n=len(g), weights=dict(zip(crit.columns, w.round(4))), critic_sd=dict(zip(crit.columns, sd.round(4))),
    spearman_CC_yield=[rho, prho], kendall_ranks=[ktau, pktau], top10_overlap=ov,
    moran_CC=[mi.I, mi.EI, mi.z_sim, mi.p_sim], lisa_counts=g.lisa.value_counts().to_dict(),
    params=P, adf=[adf[0], adf[1], adf[2]], kpss=[kp[0], kp[1], kp[2]], za=[za[0], za[1], str(gs.d.iloc[za[4]].date())],
    adf_diff=[adf_d[0], adf_d[1]], sigma=sig, mu_hist=mu_hist, beta_dp=bet, mult_perp=mult_perp, P0=P0, d0=str(d0.date()), med_hist=med_hist, n_obs=len(gs),
    share_LCOE_below_OCmed=float((g.LCOE < g.OC_med).mean()), share_LCOE_below_OCnow=float((g.LCOE < g.OC_now).mean()),
    share_invest_now=float(g.invest_now.mean()), share_NPV0_pos=float((g.NPV0 > 0).mean()),
    share_NPVmed_pos=float((g.NPV_med > 0).mean()), share_pstatic_nan=float(g.P_static.isna().mean()),
    spearman_CC_Pstar=[rho3, p3], spearman_CC_wedge=[rho3b, p3b], spearman_CC_freq=[rho3c, p3c],
    moran_Pstar=[mi_ps.I, mi_ps.z_sim, mi_ps.p_sim], hgrid=hgrid.tolist(), ps_grid=ps_grid.tolist(),
)
def conv(o):
    a=np.asarray(o)
    return a.tolist()
json.dump(out, open(O + "summary.json", "w"), indent=1, default=conv)
print(json.dumps({k: v for k, v in out.items() if k not in ("hgrid", "ps_grid")}, default=conv))
cols = ["E_y", "GHI", "T2M", "WS10M", "d_town", "d_road", "pop150", "elev", "CC", "LCOE", "LCOE_noconn", "P_be", "hurdle", "P_star", "P_static", "wedge", "freq_invest", "NPV0", "ROV", "premium", "conn"]
print(g[cols].describe().T.round(4))
pd.set_option("display.width", 250)
print(g.groupby("class", observed=True)[["CC", "E_y", "d_town", "d_road", "LCOE", "P_be", "P_star", "wedge", "freq_invest", "NPV0"]].mean().round(4))
print(g.groupby("wilaya")[["CC", "E_y", "LCOE", "P_star", "freq_invest"]].agg(["mean"]).round(3))
print(g.groupby("wilaya").size())
print(g.lisa.value_counts())
