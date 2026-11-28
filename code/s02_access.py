"""Step 2: accessibility criteria (distance to settlement, distance to road, population within 150 km)."""
import geopandas as gpd, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
D = str(ROOT / "data") + "/"
AEQD = "+proj=aeqd +lat_0=27 +lon_0=3 +datum=WGS84 +units=m"
g = gpd.read_file(D + "grid_raw.gpkg")
bb = (-12, 15, 16, 39)
pl = gpd.read_file(D + "places.geojson", bbox=bb)
rd = gpd.read_file(D + "roads.geojson", bbox=bb)
rd = rd[rd.featurecla.str.contains("Road")]
pl = pl[pl.pop_max > 0]
print("places", len(pl), "algerian", (pl.adm0name == "Algeria").sum(), "roads", len(rd))
gm, plm, rdm = g.to_crs(AEQD), pl.to_crs(AEQD), rd.to_crs(AEQD)
c = gm.geometry.centroid
# distance to nearest settlement and nearest road (km)
g["d_town"] = [plm.distance(p).min() / 1000 for p in c]
rdu = rdm.geometry.union_all()
g["d_road"] = [p.distance(rdu) / 1000 for p in c]
# population within 150 km (thousands)
xy = np.c_[plm.geometry.x, plm.geometry.y]
pop = plm.pop_max.values
g["pop150"] = [pop[np.hypot(xy[:, 0] - p.x, xy[:, 1] - p.y) <= 150_000].sum() / 1000 for p in c]
g.to_file(D + "grid.gpkg", driver="GPKG")
print(g[["d_town", "d_road", "pop150"]].describe().round(1))
