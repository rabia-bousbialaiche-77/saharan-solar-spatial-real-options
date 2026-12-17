"""Step 11: compact robustness table of the economic results (second review round).

Each row changes one assumption and re-evaluates (1) the share of cells with LCOE below the gas opportunity cost at the
2010-2025 median price (H2), (2) the range of option-adjusted trigger prices, (3) the share of cells in the
immediate-investment region at the September 2026 price and (4) the investment gap between resource-based and
suitability-based siting of the remaining 11.8 GW. The trigger is the uniform GBM wedge times the static break-even
price; the wedge is re-estimated by LSMC when the discount rate changes. Writes output/sensitivity.json.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "code" else HERE
O = ROOT / ("output" if (ROOT / "output").exists() else "out")
D = ROOT / "data"
g = pd.read_csv(O / "grid_results.csv")
S = json.load(open(O / "summary.json")); P = S["params"]
gas = pd.read_csv(D / "gas_eu.csv", parse_dates=[0]); gas.columns = ["d", "p"]
hist = gas[(gas.d >= "2010-01-01") & (gas.d <= "2025-12-31")].p.values
MED, P0, SIG = S["med_hist"], S["P0"], S["sigma"]
Q, TOP = 11.8e6, 67
top_cc = list(g.nlargest(TOP, "CC").index); top_y = list(g.nlargest(TOP, "E_y").index)


def wedge_lsmc(r, sig=SIG, T=5, N=20000, seed=42):
    """Uniform GBM wedge P*/P_be for a five-year Bermudan deferral option (scale-free, so one hurdle suffices)."""
    Z = np.random.default_rng(seed).standard_normal((N, T)); beta = 1 / (1 + r)
    def lsmc(x0, h):
        X = np.empty((N, T + 1)); X[:, 0] = x0
        for s in range(1, T + 1): X[:, s] = X[:, s - 1] - 0.5 * sig ** 2 + sig * Z[:, s - 1]
        pay = np.exp(X) - h; cf = np.maximum(pay[:, T], 0)
        for s in range(T - 1, 0, -1):
            cf = cf * beta; itm = pay[:, s] > 0
            if itm.sum() > 30:
                c = np.polyfit(X[itm, s], cf[itm], 3); ex = pay[itm, s] > np.polyval(c, X[itm, s])
                ix = np.where(itm)[0][ex]; cf[ix] = pay[ix, s]
        return pay[0, 0], (cf * beta).mean()
    h = 1.0; lo, hi = np.log(0.5), np.log(20.0)
    for _ in range(40):
        mid = 0.5 * (lo + hi); v, c = lsmc(mid, h)
        hi, lo = (mid, lo) if v >= c else (hi, mid)
    return float(np.exp(hi) / h)


def evaluate(capex=P["capex"], cL=P["conn_kw_km"], eta=P["eta"], r=P["r"], netback=0.0, dist=None, wedge=None):
    dist = g.d_town.values if dist is None else np.asarray(dist)
    t = np.arange(1, P["n"] + 1); disc = (1 + r) ** -t; degf = (1 - P["deg"]) ** (t - 1)
    A = (degf * disc).sum(); pv_om = (P["om"] * disc).sum()
    HR = 3412.14 / (eta * 1e6)
    K = capex + cL * dist + pv_om
    lcoe = K / (g.E_y.values * A)                           # USD/kWh
    pbe = lcoe / HR + netback                               # hub price needed once the netback deduction is paid
    w = wedge if wedge is not None else g.wedge.mean()
    pstar = w * pbe
    oc_med = HR * (MED - netback)
    inv = lambda ix: Q * (capex + cL * dist[ix].mean()) / 1e9
    return dict(share_H2=float((lcoe < oc_med).mean()), pstar_min=float(pstar.min()), pstar_max=float(pstar.max()),
                share_now=float((P0 >= pstar).mean()), share_median=float((MED >= pstar).mean()),
                gap_bn=float(inv(top_y) - inv(top_cc)), wedge=float(w))


rows = {}
rows["Baseline"] = evaluate()
rows["Thermal efficiency 50%"] = evaluate(eta=0.50)
rows["Thermal efficiency 55%"] = evaluate(eta=0.55)
rows["Export netback deduction USD 2/MMBtu"] = evaluate(netback=2.0)
for r in (0.06, 0.10):
    rows[f"Real discount rate {r:.0%}"] = evaluate(r=r, wedge=wedge_lsmc(r))
rows["Line cost −50%"] = evaluate(cL=P["conn_kw_km"] * 0.5)
rows["Line cost +50%"] = evaluate(cL=P["conn_kw_km"] * 1.5)
cap_first = 1000.0 - P["conn_kw_km"] * g.loc[top_cc, "d_town"].mean()   # top-decile mean investment = USD 1,000/kW
rows[f"Capital cost USD {cap_first:,.0f}/kW (first-phase calibration)"] = evaluate(capex=cap_first)
gd = O / "grid_distance_cells.csv"
if gd.exists():
    c = pd.read_csv(gd)
    for col, lab in (("d_grid_osm", "Distance to mapped network (GridFinder, OSM lines)"),
                     ("d_grid_all", "Distance to full network (GridFinder, mapped and predicted)")):
        if col in c: rows[lab] = evaluate(dist=c[col].values)
rows["Volatility without 2021–2023"] = evaluate(wedge=1.698)

out = pd.DataFrame(rows).T
print(out.round(3).to_string())
json.dump(rows, open(O / "sensitivity.json", "w"), indent=1)
