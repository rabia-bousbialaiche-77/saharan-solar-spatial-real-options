# Where and when to build solar in the Algerian Sahara

Code and data for a GIS-based spatial real-options assessment of utility-scale photovoltaic investment in the Algerian Sahara under natural gas price uncertainty.

Author: **Rabia Bousbia Laiche**, Department of Management Sciences, University of El Oued, Algeria. ORCID [0000-0002-0150-4310](https://orcid.org/0000-0002-0150-4310)

Archived version: [https://doi.org/10.5281/zenodo.25349370](https://doi.org/10.5281/zenodo.25349370) (Zenodo, v1.2.0)

## What the pipeline does

1. Builds a 0.5° grid of 725 cells over the ten Saharan wilayas and drops the 56 cells above 1,000 m (669 cells remain).
2. Attaches PVGIS 5.2 (SARAH2) specific yield, NASA POWER climatology, and Natural Earth access variables to each cell.
3. Ranks cells with CRITIC-weighted TOPSIS and tests spatial autocorrelation (Moran's I, LISA).
4. Computes a levelised cost of electricity with a distance-dependent grid connection, and the break-even gas price at 40% fleet efficiency.
5. Fits a geometric Brownian motion to 321 monthly European gas prices (IMF PNGASEUUSDM, 2000–2026) and values a five-year Bermudan deferral option by least-squares Monte Carlo (20,000 paths, seed 42) to get a trigger gas price for every cell.
6. Translates the results into investment needs and gas freed for export for the 11.8 GW left in Algeria's 15 GW target for 2035.

## Repository layout

| Folder / file | Content |
|---|---|
| `code/s01_grid.py` | Grid construction; PVGIS and NASA POWER queries |
| `code/s02_access.py` | Distance to settlement and road, population within 150 km |
| `code/s03_models.py` | CRITIC-TOPSIS, Moran's I and LISA, LCOE, unit-root tests, GBM, LSMC triggers |
| `code/s04_figures.py` | Figures 1–6 and summary tables |
| `code/s07_investment.py` | Programme-scale results (Table 11 of the article) |
| `code/s08_robustness.py` | Robustness checks of the revised article: LISA with Holm correction (99,999 permutations), weights without the log transform, equal-weight and irradiation-led benchmarks, suitability–trigger coupling, volatility without 2021–2023, mean-reverting LSMC triggers, real-price check |
| `code/s09_extra_figures.py` | Additional figures: suitability against yield, cost and trigger by quintile, siting rules map |
| `code/s10_grid_distance.py` | Connection distance to the GridFinder power network (Arderne et al., 2020) instead of the nearest settlement |
| `code/s11_sensitivity.py` | Compact robustness table (Table 13): thermal efficiency, export netback, discount rate, line cost, capital cost, network distance, volatility |
| `data/` | Inputs: boundaries (geoBoundaries), places and roads clipped to Algeria (Natural Earth 1:10 m), gas prices (FRED), grid with PVGIS/POWER values |
| `output/grid_results.csv` | The 669 cells with all criteria and results (also as `.gpkg` and `grid_results_map.geojson`) |
| `output/summary.json` | Weights, spatial statistics, unit-root tests, GBM parameters, headline figures |
| `output/investment_15gw.json` | Suitability-based vs resource-based siting of the remaining 11.8 GW |
| `output/robustness.json` | Results of `s08_robustness.py` |
| `output/grid_distance_robustness.json`, `output/grid_distance_cells.csv` | Results of `s10_grid_distance.py` |
| `output/sensitivity.json` | Results of `s11_sensitivity.py` (Table 13) |
| `output/wilaya_summary.geojson`, `output/table_*.csv` | Wilaya and class summaries |
| `figures/` | Figures 1–6 of the article (300 dpi) |
| `map/saharan_solar_interactive_map.html` | Standalone interactive map (suitability, LISA, LCOE, trigger price, decision at a chosen gas price). Open it in any browser. |

## Main variables in `output/grid_results.csv`

`lon`, `lat` cell centroid (WGS84); `wilaya`; `E_y` specific yield (kWh/kWp·yr); `GHI` (kWh/m²·day); `T2M` (°C); `WS10M` (m/s); `d_town`, `d_road` (km); `pop150` (thousand); `elev` (m); `CC` TOPSIS closeness coefficient; `class` suitability quintile; `lisa` LISA cluster; `LCOE`, `LCOE_noconn` (USD/kWh); `conn` connection cost (USD/kW); `P_be` static break-even gas price (USD/MMBtu); `P_star` option-adjusted trigger price (USD/MMBtu); `wedge` = `P_star`/`P_be`; `freq_invest` share of months in 2010–2025 with the gas price at or above `P_star`; `NPV0` static NPV at the September 2026 price (USD/kW).

## Reproducing the results

Python 3.13. Install the dependencies:

```
pip install -r requirements.txt
```

Then run from the repository root:

```
python code/s01_grid.py      # queries PVGIS and NASA POWER (slow; grid_raw.gpkg is already provided)
python code/s02_access.py
python code/s03_models.py
python code/s04_figures.py
python code/s07_investment.py
python code/s08_robustness.py   # downloads US CPI from FRED for the real-price check
python code/s09_extra_figures.py
python code/s10_grid_distance.py
python code/s11_sensitivity.py
```

Paths are relative to the repository root, so no editing is needed. Steps 3–5 run offline, and step 6 needs the network only for its real-price check from the files in `data/`. Web services were queried on 28 November 2026; a rerun of step 1 may return slightly different values if PVGIS or NASA POWER update their databases.

## Data sources

- PVGIS 5.2, European Commission JRC, SARAH2 radiation database 2005–2020
- NASA POWER climatology API
- Natural Earth 1:10 m populated places and roads (public domain)
- geoBoundaries gbOpen, Algeria ADM1 (CC BY 4.0)
- IMF Global price of natural gas, EU (PNGASEUUSDM), via FRED, January 2000 to September 2026
- GridFinder power network (Arderne et al., 2020, Zenodo 10.5281/zenodo.3628142), clipped to Algeria in `data/gridfinder_dz_bbox.gpkg` (CC BY 4.0)

## Citation

If you use this code or data, please cite the archived version:

> R. Bousbia Laiche, Code and data for: Where and when to build solar in the Algerian Sahara – a GIS-based spatial real-options assessment of photovoltaic investment under natural gas price uncertainty (Version 1.2.0) [Data set], Zenodo, 2026. https://doi.org/10.5281/zenodo.25349370

## Licence

Code: MIT (see `LICENSE`). Data, results and figures: CC BY 4.0 (see `LICENSE-DATA`).
