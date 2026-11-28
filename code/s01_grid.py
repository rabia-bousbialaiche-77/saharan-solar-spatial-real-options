"""Step 1: build 0.5-degree grid over the ten Saharan wilayas and fetch PVGIS + NASA POWER data."""
import json, time, urllib.request, concurrent.futures as cf
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import box

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D = str(ROOT / "data") + "/"
SOUTH = ["Adrar", "Béchar", "Tindouf", "Tamanrasset", "Illizi", "Ouargla",
         "Ghardaia", "El Oued", "Biskra", "Laghouat"]
adm = gpd.read_file(D + "adm1.geojson")
adm["shapeName"] = adm["shapeName"].str.replace("‎", "")
south = adm[adm.shapeName.isin(SOUTH)].copy()
assert len(south) == 10, south.shapeName.tolist()
south.to_file(D + "south.geojson", driver="GeoJSON")

step = 0.5
xmin, ymin, xmax, ymax = south.total_bounds
cells = []
for x in np.arange(np.floor(xmin / step) * step, xmax, step):
    for y in np.arange(np.floor(ymin / step) * step, ymax, step):
        cells.append(box(x, y, x + step, y + step))
g = gpd.GeoDataFrame(geometry=cells, crs=4326)
cent = g.geometry.centroid
g["lon"], g["lat"] = cent.x.round(3), cent.y.round(3)
# keep cells whose centroid lies in the study area
j = gpd.sjoin(gpd.GeoDataFrame(g[["lon", "lat"]], geometry=cent, crs=4326),
              south[["shapeName", "geometry"]], predicate="within", how="inner")
g = g.loc[j.index].copy()
g["wilaya"] = j["shapeName"].values
g = g.reset_index(drop=True)
print("cells:", len(g))


def get(url, tries=4):
    for k in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read())
        except Exception as e:
            time.sleep(2 + 3 * k)
    return None


def pvgis(row):
    u = (f"https://re.jrc.ec.europa.eu/api/v5_2/PVcalc?lat={row.lat}&lon={row.lon}"
         "&peakpower=1&loss=14&optimalangles=1&outputformat=json")
    d = get(u)
    if not d:
        return None
    f = d["outputs"]["totals"]["fixed"]
    return dict(E_y=f["E_y"], H_i=f["H(i)_y"], slope=d["inputs"]["mounting_system"]["fixed"]["slope"]["value"],
                elev=d["inputs"]["location"]["elevation"], db=d["inputs"]["meteo_data"]["radiation_db"])


def power(row):
    u = ("https://power.larc.nasa.gov/api/temporal/climatology/point?parameters=ALLSKY_SFC_SW_DWN,T2M,WS10M"
         f"&community=RE&longitude={row.lon}&latitude={row.lat}&format=JSON")
    d = get(u)
    if not d:
        return None
    p = d["properties"]["parameter"]
    return dict(GHI=p["ALLSKY_SFC_SW_DWN"]["ANN"], T2M=p["T2M"]["ANN"], WS10M=p["WS10M"]["ANN"])


rows = list(g.itertuples())
with cf.ThreadPoolExecutor(6) as ex:
    pv = list(ex.map(pvgis, rows))
with cf.ThreadPoolExecutor(6) as ex:
    pw = list(ex.map(power, rows))
print("pvgis missing:", sum(r is None for r in pv), "power missing:", sum(r is None for r in pw))
g = pd.concat([g, pd.DataFrame([r or {} for r in pv]), pd.DataFrame([r or {} for r in pw])], axis=1)
g = gpd.GeoDataFrame(g, geometry="geometry", crs=4326)
g.to_file(D + "grid_raw.gpkg", driver="GPKG")
print(g.drop(columns="geometry").describe().T)
