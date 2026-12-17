"""Step 4: publication figures (static, 300 dpi)."""
import json, numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D, O = str(ROOT / "data") + "/", str(ROOT / "output") + "/"
F = str(ROOT / "figures") + "/"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": "#666666",
                     "axes.labelcolor": "#191919", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.spines.top": False, "axes.spines.right": False})
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = LinearSegmentedColormap.from_list("b", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
ORNG = LinearSegmentedColormap.from_list("o", ["#fde7da", "#f9b48d", "#f47230", "#c2501a", "#7f300a"])

g = gpd.read_file(O + "grid_results.gpkg")
south = gpd.read_file(D + "south.geojson")
adm = gpd.read_file(D + "adm1.geojson")
pl = gpd.read_file(D + "places.geojson", bbox=(-9, 18.5, 12.5, 36)); pl = pl[pl.adm0name == "Algeria"]
rd = gpd.read_file(D + "roads.geojson", bbox=(-9, 18.5, 12.5, 36)); rd = rd[rd.featurecla.str.contains("Road")]
rd = gpd.clip(rd, adm.union_all())
S = json.load(open(O + "summary.json"))


def map_furniture(ax, labels=True, furniture=True):
    """Graticule labels, scale bar (true at 27°N) and north arrow."""
    from matplotlib.ticker import FuncFormatter
    if labels:
        ax.set_xticks([-5, 0, 5, 10]); ax.set_yticks([20, 25, 30, 35])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):.0f}°{'E' if v > 0 else ('W' if v < 0 else '')}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}°N"))
        ax.tick_params(labelsize=6.5, length=2, color="#999999", labelcolor=SUB)
        for sp in ax.spines.values(): sp.set_visible(True); sp.set_color("#999999"); sp.set_linewidth(0.5)
        ax.grid(True, color="#d9d9d9", lw=0.3, ls=":"); ax.set_axisbelow(True)
    if furniture:
        km_deg = 111.32 * np.cos(np.radians(27.0))
        x0, y0, h = -8.6, 36.0, 0.22
        for i, c in enumerate(["#191919", "white"]):
            ax.add_patch(plt.Rectangle((x0 + i * 250 / km_deg, y0), 250 / km_deg, h, fc=c, ec="#191919", lw=0.5, zorder=8))
        for d in (0, 250, 500):
            ax.text(x0 + d / km_deg, y0 + h + 0.12, f"{d}", ha="center", va="bottom", fontsize=6.5, color=TXT, zorder=8)
        ax.text(x0 + 500 / km_deg + 0.15, y0 + h / 2, "km", ha="left", va="center", fontsize=6.5, color=TXT, zorder=8)
        ax.annotate("N", xy=(11.6, 36.9), xytext=(11.6, 35.4), ha="center", va="center", fontsize=8, fontweight="bold",
                    color=TXT, zorder=8, arrowprops=dict(arrowstyle="-|>", color=TXT, lw=1.0, shrinkA=6, shrinkB=0))


def base(ax, title, labels=True, furniture=True):
    adm.boundary.plot(ax=ax, color="#bdbdbd", lw=0.3)
    south.boundary.plot(ax=ax, color="#666666", lw=0.6)
    ax.set_xlim(-9, 12.3); ax.set_ylim(18.7, 37.3); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
    for sp in ax.spines.values(): sp.set_visible(False)
    map_furniture(ax, labels=labels, furniture=furniture)
    ax.set_title(title, loc="left", fontsize=9.5, color=TXT)


def cbar(fig, ax, mappable, label):
    cb = fig.colorbar(mappable, ax=ax, shrink=0.6, pad=0.01)
    cb.set_label(label, color=SUB, fontsize=8); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)


# ---- Fig 1 study area ----
fig, ax = plt.subplots(figsize=(6.6, 5.6))
adm.plot(ax=ax, color="#f5f5f5", edgecolor="#bdbdbd", lw=0.3)
south.plot(ax=ax, color="#e3eefb", edgecolor="#666666", lw=0.7)
gx = gpd.read_file(D + "grid_raw.gpkg")
gx.boundary.plot(ax=ax, color="#9dc8f7", lw=0.15)
gx[gx.elev > 1000].plot(ax=ax, color="#bdbdbd", alpha=0.9, lw=0)
rd.plot(ax=ax, color="#8c6d46", lw=0.5)
pl.plot(ax=ax, color=TXT, markersize=6, zorder=5)
for _, r in south.iterrows():
    c = r.geometry.representative_point()
    ax.annotate(r.shapeName.replace("Ghardaia", "Ghardaïa"), (c.x, c.y), fontsize=7, ha="center", color=TXT, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
base(ax, "")
ax.legend(handles=[Patch(fc="#e3eefb", ec="#666666", label="Study area (ten Saharan wilayas)"),
                   Patch(fc="none", ec="#9dc8f7", label="0.5° analysis grid (725 cells)"),
                   Patch(fc="#bdbdbd", label="Excluded: elevation > 1,000 m (56 cells)"),
                   Line2D([], [], color="#8c6d46", lw=1, label="Main roads (Natural Earth)"),
                   Line2D([], [], color=TXT, marker="o", lw=0, ms=3, label="Settlements (Natural Earth)")],
          loc="lower left", fontsize=7, frameon=True, framealpha=0.9, edgecolor="none")
fig.savefig(F + "fig1_study_area.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 2 criteria ----
crit = [("E_y", "(a) C1 PV specific yield (kWh/kWp·yr)", BLUE), ("d_town", "(b) C2 Settlement distance (km, log)", ORNG),
        ("d_road", "(c) C3 Road distance (km, log)", ORNG), ("WS10M", "(d) C4 Wind speed at 10 m (m/s)", ORNG),
        ("pop150", "(e) C5 Population within 150 km (10³, log)", BLUE)]
fig, axs = plt.subplots(2, 3, figsize=(10, 6.4))
LOGC = {"d_town": [0, 10, 30, 100, 300], "d_road": [0, 3, 10, 30, 100, 250], "pop150": [0, 10, 100, 1000]}
for ax, (c, t, cm) in zip(axs.flat, crit):
    v = np.log1p(g[c]) if c in LOGC else g[c]          # same ln(1 + x) transform as Table 1
    g.assign(v=v).plot(column="v", ax=ax, cmap=cm, lw=0)
    base(ax, t, labels=False, furniture=(c == "E_y"))
    sm = plt.cm.ScalarMappable(cmap=cm, norm=plt.Normalize(v.min(), v.max()))
    cb = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)
    if c in LOGC:                                        # log-spaced colour scale, ticks labelled in original units
        tk = [x for x in LOGC[c] if g[c].min() <= x <= g[c].max()]
        cb.set_ticks(np.log1p(tk)); cb.set_ticklabels([f"{x:,}" for x in tk])
ax = axs.flat[5]
w = S["weights"]; names = ["C1 yield", "C2 settlement", "C3 road", "C4 wind", "C5 population"]
vals = [w[k] for k in ["C1_yield", "C2_town", "C3_road", "C4_wind", "C5_pop"]]
ax.barh(names[::-1], vals[::-1], color="#257de0", height=0.55)
for i, v in enumerate(vals[::-1]): ax.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=7.5, color=TXT)
ax.set_xlim(0, 0.38); ax.set_title("(f) CRITIC objective weights", loc="left", fontsize=9.5)
ax.xaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.tick_params(labelsize=7.5)
fig.tight_layout(w_pad=2.5); fig.savefig(F + "fig2_criteria.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 3 suitability + LISA ----
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
g.plot(column="CC", ax=axs[0], cmap=BLUE, lw=0)
base(axs[0], "(a) TOPSIS closeness coefficient (suitability)")
cbar(fig, axs[0], plt.cm.ScalarMappable(cmap=BLUE, norm=plt.Normalize(g.CC.min(), g.CC.max())), "")
cols = {"High-High": "#257de0", "Low-Low": "#f47230", "High-Low": "#6a4ce2", "Low-High": "#00b894", "Not significant": "#e6e6e6"}
g.plot(color=g.lisa.map(cols), ax=axs[1], lw=0)
base(axs[1], "(b) Local Moran's I clusters (p < 0.05)")
cnt = g.lisa.value_counts()
axs[1].legend(handles=[Patch(fc=cols[k], label=f"{k} ({cnt.get(k, 0)})") for k in cols], loc="lower left", fontsize=7,
              frameon=True, framealpha=0.9, edgecolor="none")
fig.tight_layout(); fig.savefig(F + "fig3_suitability_lisa.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 4 LCOE + P* ----
fig, axs = plt.subplots(1, 2, figsize=(10, 4.6))
g.assign(v=g.LCOE * 1000).plot(column="v", ax=axs[0], cmap=ORNG, lw=0)
base(axs[0], "(a) LCOE including grid connection (USD/MWh)")
cbar(fig, axs[0], plt.cm.ScalarMappable(cmap=ORNG, norm=plt.Normalize(g.LCOE.min() * 1000, g.LCOE.max() * 1000)), "")
g.plot(column="P_star", ax=axs[1], cmap=ORNG, lw=0)
base(axs[1], "(b) Option-adjusted trigger gas price P* (USD/MMBtu)")
cbar(fig, axs[1], plt.cm.ScalarMappable(cmap=ORNG, norm=plt.Normalize(g.P_star.min(), g.P_star.max())), "")
fig.tight_layout(); fig.savefig(F + "fig4_lcoe_trigger.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 5 gas price vs thresholds ----
gas = pd.read_csv(D + "gas_eu.csv", parse_dates=[0]); gas.columns = ["d", "p"]; gas = gas[gas.d >= "2000-01-01"]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.fill_between(gas.d, g.P_star.min(), g.P_star.max(), color="#f9b48d", alpha=0.45, lw=0,
                label=f"Option-adjusted trigger price P*: {g.P_star.min():.2f}–{g.P_star.max():.2f}")
ax.fill_between(gas.d, g.P_be.min(), g.P_be.max(), color="#9dc8f7", alpha=0.5, lw=0,
                label=f"Static break-even price: {g.P_be.min():.2f}–{g.P_be.max():.2f}")
ax.plot(gas.d, gas.p, color=TXT, lw=1.4, label="Monthly gas price")
ax.plot(gas.d.iloc[-1], gas.p.iloc[-1], "o", color=TXT, ms=4, label=f"September 2026: {S['P0']:.2f}")
ax.set_ylabel("USD/MMBtu", color=SUB); ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.set_ylim(0, 72)
ax.legend(loc="upper left", fontsize=7.5, frameon=False, title="USD/MMBtu", title_fontsize=7.5, alignment="left")
ax.set_title("European natural gas price (IMF via FRED, monthly) against cell-level thresholds", loc="left", fontsize=9)
fig.tight_layout(); fig.savefig(F + "fig5_gas_thresholds.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- Fig 6 option value curves ----
cv = json.load(open(O + "option_curves.json"))
qmed = 1900 * S["params"]["HR"]
fig, ax = plt.subplots(figsize=(6.4, 3.8))
lab = {"min": ("Lowest hurdle cell", "#257de0"), "median": ("Median hurdle cell", "#00b894"), "max": ("Highest hurdle cell", "#f47230")}
for k, (nm, col) in lab.items():
    c = cv[k]
    ax.plot(c["P"], c["rov"], color=col, lw=2, label=nm)
    ax.plot(c["P"], c["npv"], color=col, lw=1, ls="--")
    ax.axvline(c["pstar"], color=col, lw=0.6, ls=":")
ax.axhline(0, color=SUB, lw=0.6)
ax.set_xlabel("Current gas price (USD/MMBtu)", color=SUB); ax.set_ylabel("Value per MMBtu of first-year gas saving (USD)", color=SUB)
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.legend(fontsize=7, frameon=False, loc="lower right", title="solid: expanded NPV | dashed: static NPV | dotted: P*", title_fontsize=7)
fig.tight_layout(); fig.savefig(F + "fig6_option_curves.png", dpi=300, bbox_inches="tight"); plt.close(fig)

# ---- tables ----
by = g.groupby("wilaya").agg(cells=("CC", "size"), CC=("CC", "mean"), share_top=("class", lambda s: s.isin(["High", "Very high"]).mean()),
                             E_y=("E_y", "mean"), d_town=("d_town", "mean"), LCOE=("LCOE", "mean"), P_star=("P_star", "mean"),
                             freq=("freq_invest", "mean")).sort_values("CC", ascending=False)
by.to_csv(O + "table_wilaya.csv")
cl = g.groupby("class", observed=True).agg(cells=("CC", "size"), CC=("CC", "mean"), E_y=("E_y", "mean"), d_town=("d_town", "mean"),
                                           d_road=("d_road", "mean"), LCOE=("LCOE", "mean"), P_be=("P_be", "mean"), P_star=("P_star", "mean"),
                                           freq=("freq_invest", "mean"))
cl = cl.reindex(["Very high", "High", "Moderate", "Low", "Very low"]); cl.to_csv(O + "table_class.csv")
desc = g[["E_y", "GHI", "T2M", "WS10M", "d_town", "d_road", "pop150", "elev"]].describe().T[["mean", "std", "min", "50%", "max"]]
desc.to_csv(O + "table_desc.csv")
print(by.round(3)); print(cl.round(3)); print(desc.round(2))
