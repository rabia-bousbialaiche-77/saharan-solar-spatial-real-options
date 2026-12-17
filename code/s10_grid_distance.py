"""Step 10: robustness to measuring connection distance to the electricity network (GridFinder) instead of the nearest settlement.

The baseline model is unchanged. This script recomputes, for every cell, the distance from the centroid to the nearest
line of the GridFinder network (Arderne et al., 2020), first with the lines mapped in OpenStreetMap only and then with
all lines (mapped and predicted), and re-evaluates LCOE, break-even and trigger prices, the H2 share, the suitability
ranking with C2 measured to the network, and the programme-scale comparison of Table 11.
Writes output/grid_distance_robustness.json and output/grid_distance_cells.csv.
"""
import json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd
from scipy import stats
import libpysal, esda

ROOT = Path(__file__).resolve().parent.parent if (Path(__file__).resolve().parent.name == "code") else Path(__file__).resolve().parent
D = ROOT / "data"
O = ROOT / ("output" if (ROOT / "output").exists() else "out")
AEQD = "+proj=aeqd +lat_0=27 +lon_0=3 +datum=WGS84 +units=m"

g = gpd.read_file(O / "grid_results.gpkg")
S = json.load(open(O / "summary.json")); P = S["params"]
adm = gpd.read_file(D / "adm1.geojson")
net = gpd.read_file(D / "gridfinder_dz_bbox.gpkg")
dz = adm.to_crs(AEQD).union_all().buffer(50_000)          # keep lines in Algeria and a 50 km margin
net = net.to_crs(AEQD); net = net[net.intersects(dz)].copy()
gm = g.to_crs(AEQD); cent = gm.geometry.centroid

out = {"n_lines_all": int(len(net)), "sources": net["source"].value_counts().to_dict()}
osm_mask = net["source"].astype(str).str.lower().str.contains("openstreetmap|osm")
variants = {"osm": net[osm_mask], "all": net}

t = np.arange(1, P["n"] + 1); disc = (1 + P["r"]) ** -t; degf = (1 - P["deg"]) ** (t - 1)
A = (degf * disc).sum(); pv_om = (P["om"] * disc).sum(); HR = P["HR"]; cL = P["conn_kw_km"]
wedge = float(g.wedge.mean())
gas = pd.read_csv(D / "gas_eu.csv", parse_dates=[0]); gas.columns = ["d", "p"]
hist = gas[(gas.d >= "2010-01-01") & (gas.d <= "2025-12-31")].p.values
med, P0 = S["med_hist"], S["P0"]
top = 67; Q = 11.8e6


def topsis(crit, benefit):
    X = crit.values; mn, mx = X.min(0), X.max(0)
    Z = np.where(benefit, (X - mn) / (mx - mn), (mx - X) / (mx - mn))
    sd = Z.std(0, ddof=1); R = np.corrcoef(Z, rowvar=False); Cj = sd * (1 - R).sum(0); w = Cj / Cj.sum()
    V = Z / np.sqrt((Z ** 2).sum(0)) * w
    dp = np.sqrt(((V - V.max(0)) ** 2).sum(1)); dn = np.sqrt(((V - V.min(0)) ** 2).sum(1))
    return dn / (dp + dn), w


W = libpysal.weights.Queen.from_dataframe(g, use_index=False, silence_warnings=True); W.transform = "r"
cells = pd.DataFrame({"cell": g.index, "d_town": g.d_town})
for name, lines in variants.items():
    if len(lines) == 0:
        out[name] = "no lines"; continue
    tree = lines.sindex
    idx = tree.nearest(cent, return_all=False)[1]
    d = np.array([cent.iloc[i].distance(lines.geometry.iloc[j]) for i, j in enumerate(idx)]) / 1000.0
    cells[f"d_grid_{name}"] = d
    K = P["capex"] + cL * d + pv_om
    lcoe = K / (g.E_y.values * A) * 1000                      # USD/MWh
    pbe = lcoe / 1000 / HR
    pstar = wedge * pbe                                       # wedge is uniform under GBM (Section III)
    freq = np.array([(hist >= v).mean() for v in pstar])
    base = pd.DataFrame({"C1": g.E_y, "C2": np.log1p(d), "C3": np.log1p(g.d_road), "C4": g.WS10M, "C5": np.log1p(g.pop150)})
    cc, w = topsis(base, np.array([1, 0, 0, 0, 1], bool))
    mi = esda.Moran(cc, W, permutations=999)
    tcc = list(pd.Series(cc).nlargest(top).index); ty = list(g.E_y.nlargest(top).index)
    inv = lambda ix: Q * (P["capex"] + cL * d[ix].mean()) / 1e9
    out[name] = dict(
        n_lines=int(len(lines)),
        d_grid_mean=float(d.mean()), d_grid_median=float(np.median(d)), d_grid_max=float(d.max()),
        share_within_50km=float((d <= 50).mean()),
        rho_dgrid_dtown=float(stats.spearmanr(d, g.d_town)[0]),
        lcoe_min=float(lcoe.min()), lcoe_max=float(lcoe.max()),
        share_lcoe_below_oc_med=float((lcoe < HR * med * 1000).mean()),
        pstar_min=float(pstar.min()), pstar_max=float(pstar.max()),
        share_invest_now=float((P0 >= pstar).mean()),
        freq_min=float(freq.min()), freq_max=float(freq.max()),
        weights=dict(zip(base.columns, np.round(w, 3).tolist())),
        rho_cc_baseline=float(stats.spearmanr(cc, g.CC)[0]),
        top_overlap_baseline=len(set(tcc) & set(g.CC.nlargest(top).index)) / top,
        rho_cc_yield=float(stats.spearmanr(cc, g.E_y)[0]),
        top_overlap_yield=len(set(tcc) & set(ty)) / top,
        moran_cc=float(mi.I), moran_p=float(mi.p_sim),
        rho_cc_pstar=float(stats.spearmanr(cc, pstar)[0]),
        inv_suit_bn=float(inv(tcc)), inv_res_bn=float(inv(ty)),
        conn_suit_bn=float(Q * cL * d[tcc].mean() / 1e9), conn_res_bn=float(Q * cL * d[ty].mean() / 1e9),
        dbar_suit=float(d[tcc].mean()), dbar_res=float(d[ty].mean()),
    )
    cells[f"LCOE_{name}"] = lcoe; cells[f"Pstar_{name}"] = pstar; cells[f"CC_{name}"] = cc

cells.to_csv(O / "grid_distance_cells.csv", index=False)
json.dump(out, open(O / "grid_distance_robustness.json", "w"), indent=1)
print(json.dumps(out, indent=1))
