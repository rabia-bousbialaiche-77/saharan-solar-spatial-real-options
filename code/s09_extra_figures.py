"""Step 9: additional figures (suitability vs yield, cost and trigger by quintile, siting rules map)."""
import json
from pathlib import Path
import numpy as np, pandas as pd, geopandas as gpd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.lines import Line2D
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
D, O = ROOT / "data", ROOT / "output"
F = ROOT / "figures"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 9, "axes.edgecolor": "#666666", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 400})
TXT, SUB, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#1b64be", "#f47230"
ORNG = LinearSegmentedColormap.from_list("o", ["#fde7da", "#f9b48d", "#f47230", "#c2501a", "#7f300a"])
g = gpd.read_file(O / "grid_results.gpkg")
S = json.load(open(O / "summary.json"))
south = gpd.read_file(D / "south.geojson"); adm = gpd.read_file(D / "adm1.geojson")
pl = gpd.read_file(D / "places.geojson", bbox=(-9, 18.5, 12.5, 37.5)); pl = pl[pl.adm0name == "Algeria"]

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


# ---------- Fig A: suitability against specific yield ----------
# Methods: fig7_suitability_vs_yield.png
# 1. Each point is one of the 669 retained 0.5° cells (centroid elevation <= 1,000 m).
# 2. x is the PVGIS 5.2 specific yield; y is the CRITIC-TOPSIS closeness coefficient.
# 3. Colour is the distance from the cell centroid to the nearest Natural Earth settlement, on a log scale.
# 4. The Spearman correlation is computed on all 669 cells.
rho = stats.spearmanr(g.CC, g.E_y)[0]
fig, ax = plt.subplots(figsize=(7.2, 3.9))
sc = ax.scatter(g.E_y, g.CC, c=g.d_town, cmap=ORNG, norm=LogNorm(vmin=g.d_town.min(), vmax=g.d_town.max()),
                s=14, lw=0.2, edgecolor="white")
cb = fig.colorbar(sc, ax=ax, pad=0.01); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7.5)
cb.set_label("Distance to nearest settlement (km, log scale)", fontsize=8.5, color=SUB)
cb.set_ticks([3, 10, 30, 100, 300]); cb.set_ticklabels(["3", "10", "30", "100", "300"])
ax.set_xlabel("PV specific yield (kWh/kWp·yr)"); ax.set_ylabel("TOPSIS closeness coefficient")
ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True); ax.margins(0.04)
ax.set_title(f"Suitability falls as specific yield rises (Spearman ρ = {rho:.3f}, n = {len(g)})".replace("-", "−"), loc="left", fontsize=9.5)
fig.savefig(F / "fig7_suitability_vs_yield.png", bbox_inches="tight"); plt.close(fig)

# ---------- Fig B: LCOE and trigger by suitability quintile ----------
# Methods: fig8_quintile_cost_trigger.png
# 1. Cells are grouped into the five TOPSIS suitability quintiles (133-134 cells each).
# 2. Panel (a): LCOE including the radial connection to the nearest settlement; panel (b): LSMC option-adjusted trigger price.
# 3. Boxes span the interquartile range with the median line; whiskers reach 1.5 IQR; every cell is drawn as a jittered point.
# 4. Reference lines in (b): 2010-2025 median and September 2026 European gas prices (IMF via FRED).
order = ["Very high", "High", "Moderate", "Low", "Very low"]
rng = np.random.default_rng(1)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.4))
for ax, col, scale, lab, letter in [(axs[0], "LCOE", 1000, "LCOE with grid connection (USD/MWh)", "a"),
                                    (axs[1], "P_star", 1, "Trigger gas price P* (USD/MMBtu)", "b")]:
    data = [g.loc[g["class"] == c, col].values * scale for c in order]
    ax.boxplot(data, widths=0.55, showfliers=False, medianprops=dict(color=TXT, lw=1.4),
               boxprops=dict(color=SUB, lw=0.8), whiskerprops=dict(color=SUB, lw=0.8), capprops=dict(color=SUB, lw=0.8))
    for i, d in enumerate(data, start=1):
        ax.scatter(i + rng.uniform(-0.18, 0.18, len(d)), d, s=4, color=BLUE if col == "LCOE" else ORANGE, alpha=0.35, lw=0, zorder=0)
    ax.set_xticks(range(1, 6)); ax.set_xticklabels([o.replace(" ", "\n") for o in order], fontsize=8)
    ax.set_xlabel("Suitability quintile"); ax.set_ylabel(lab)
    ax.yaxis.grid(True, color=GRID, lw=0.6); ax.set_axisbelow(True)
    ax.text(-0.2, 1.02, letter, transform=ax.transAxes, fontsize=10, fontweight="bold")
axs[1].axhline(S["med_hist"], color="#0e3d7e", lw=0.9, ls="--")
axs[1].axhline(S["P0"], color="#7f300a", lw=0.9, ls="--")
axs[1].text(5.45, S["med_hist"] + 0.3, f"2010–2025 median: {S['med_hist']:.2f}", ha="right", va="bottom", fontsize=7.5, color="#0e3d7e")
axs[1].text(5.45, S["P0"] - 0.4, f"September 2026: {S['P0']:.2f}", ha="right", va="top", fontsize=7.5, color="#7f300a")
axs[1].set_ylim(0, 28)
fig.tight_layout(w_pad=2.0); fig.savefig(F / "fig8_quintile_cost_trigger.png", bbox_inches="tight"); plt.close(fig)

# ---------- Fig C: two siting rules for the remaining 11.8 GW ----------
# Methods: fig9_siting_rules_map.png
# 1. Top decile (67 cells) of the CRITIC-TOPSIS ranking versus top decile of the specific-yield ranking.
# 2. Means of settlement distance and the programme investment come from output investment_15gw.json (Table 11).
# 3. Grey cells are the remaining retained cells; points are Natural Earth settlements.
inv = json.load(open(O / "investment_15gw.json"))
a, b = inv[0], inv[1]
top_cc = g.nlargest(67, "CC"); top_y = g.nlargest(67, "E_y")
fig, ax = plt.subplots(figsize=(7.2, 6.0))
adm.plot(ax=ax, color="#f5f5f5", edgecolor="#bdbdbd", lw=0.3)
g.plot(ax=ax, color="#e3e3e3", lw=0)
top_cc.plot(ax=ax, color=BLUE, lw=0); top_y.plot(ax=ax, color=ORANGE, lw=0)
south.boundary.plot(ax=ax, color="#666666", lw=0.6)
pl.plot(ax=ax, color=TXT, markersize=5, zorder=5)
for _, r in south.iterrows():
    c = r.geometry.representative_point()
    ax.annotate(r.shapeName.replace("Ghardaia", "Ghardaïa"), (c.x, c.y), fontsize=7, ha="center", color=TXT, zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.7))
ax.set_xlim(-9, 12.3); ax.set_ylim(18.7, 37.3); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([]); ax.set_xlabel(""); ax.set_ylabel("")
for sp in ax.spines.values(): sp.set_visible(False)
map_furniture(ax)
ax.legend(handles=[Line2D([], [], marker="s", lw=0, color=BLUE, ms=8,
                          label=f"Suitability-based: {a['dtown']:.1f} km to settlement, USD {a['total_bn']:.2f} bn"),
                   Line2D([], [], marker="s", lw=0, color=ORANGE, ms=8,
                          label=f"Resource-based: {b['dtown']:.1f} km to settlement, USD {b['total_bn']:.2f} bn"),
                   Line2D([], [], marker="s", lw=0, color="#e3e3e3", ms=8, label="Other retained cells"),
                   Line2D([], [], marker="o", lw=0, color=TXT, ms=3, label="Settlements (Natural Earth)")],
          loc="lower left", fontsize=7.5, frameon=True, framealpha=0.9, edgecolor="none",
          title="Top-decile cells for the remaining 11.8 GW", title_fontsize=7.5, alignment="left")
fig.savefig(F / "fig9_siting_rules_map.png", bbox_inches="tight"); plt.close(fig)
print("rho", round(rho, 3), "overlap", len(set(top_cc.index) & set(top_y.index)))
