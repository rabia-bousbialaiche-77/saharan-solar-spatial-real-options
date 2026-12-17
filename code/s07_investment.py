"""Step 7: programme-scale implications of the remaining 11.8 GW of Algeria's 15 GW (2035) solar target (Table 11).
Compares suitability-based siting (top decile by TOPSIS closeness) with resource-based siting (top decile by PV yield).
Input: grid_results.csv and summary.json produced by s03_models.py. Output: investment_15gw.json."""
import json, pandas as pd

from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
O = str(ROOT / "output") + "/"
g = pd.read_csv(O + "grid_results.csv")
S = json.load(open(O + "summary.json"))
HR, P0, MED, CAPEX = S["params"]["HR"], S["P0"], S["med_hist"], S["params"]["capex"]
Q = 11.8e6                               # kW: 15 GW target minus 3.2 GW first phase
MMBTU_PER_BCM = 35.3147e9 * 1037 / 1e6   # 1,037 Btu per cubic foot


def implications(sub, rule):
    ey, conn = sub.E_y.mean(), sub.conn.mean()
    mmbtu = Q * ey * HR
    return dict(rule=rule, cells=len(sub), Ey=ey, dtown=sub.d_town.mean(), lcoe=sub.LCOE.mean() * 1000,
                pstar=sub.P_star.mean(), twh=Q * ey / 1e9, bcm=mmbtu / MMBTU_PER_BCM,
                val_med=mmbtu * MED / 1e9, val_now=mmbtu * P0 / 1e9, capex_bn=Q * CAPEX / 1e9,
                conn_bn=Q * conn / 1e9, total_bn=Q * (CAPEX + conn) / 1e9, freq=sub.freq_invest.mean() * 100)


k = int(round(0.1 * len(g)))
out = [implications(g.nlargest(k, "CC"), "Suitability top decile"),
       implications(g.nlargest(k, "E_y"), "Resource top decile"),
       implications(g.nsmallest(k, "LCOE"), "Lowest-LCOE decile")]
json.dump(out, open(O + "investment_15gw.json", "w"), indent=1, default=float)
print(pd.DataFrame(out).round(3).T)
