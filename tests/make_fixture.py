"""Builds a SYNTHETIC test fixture to check that the pipeline runs and enforces its rules.

The fixture is random, invented data with the field types described for the EDSA dataset. It is
used only by the automated tests and must never be reported as a study result.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

rng = np.random.default_rng(7)
n = 6000
start = pd.Timestamp("2007-01-01").value // 10**9
end = pd.Timestamp("2016-12-31 23:59").value // 10**9
ts = pd.to_datetime(rng.integers(start, end, n), unit="s")
locs = ["EDSA Monumento, Caloocan", "EDSA Cubao, Quezon City", "EDSA Greenhills, San Juan",
        "EDSA Shaw, Mandaluyong", "EDSA Guadalupe, Makati", "EDSA Taft, Pasay", "EDSA northbound"]
coll = ["Rear-end", "Sideswipe", "Hit pedestrian", "Angle impact", "Self accident", "Head-on", "Rare type"]
cp = np.array([0.35, 0.25, 0.08, 0.15, 0.1, 0.069, 0.001])
c = rng.choice(coll, n, p=cp / cp.sum())
loc = rng.choice(locs, n)
hour = ts.hour.to_numpy()
logit = -2.2 + 1.6 * (c == "Hit pedestrian") + 0.9 * (c == "Self accident") + 0.7 * ((hour < 5) | (hour >= 22)) \
        + 0.3 * np.char.find(loc.astype(str), "Pasay").__ge__(0)
p = 1 / (1 + np.exp(-logit))
sev = np.where(rng.random(n) < p, np.where(rng.random(n) < 0.05, "Fatal", "Injury"), "Property Damage")
df = pd.DataFrame({"DATE": ts.strftime("%m/%d/%Y"), "TIME": ts.strftime("%H:%M"), "LOCATION": loc,
                   "COLLISION TYPE": c, "SEVERITY": sev,
                   "MAIN CAUSE": rng.choice(["Human error", "Vehicle defect", "Road defect"], n)})
df.loc[rng.choice(n, 20, replace=False), "SEVERITY"] = ""          # unrecognized severity
df.loc[rng.choice(n, 10, replace=False), "DATE"] = "not a date"    # invalid date
df.loc[rng.choice(n, 30, replace=False), "COLLISION TYPE"] = ""    # missing input
df = pd.concat([df, df.iloc[:15]], ignore_index=True)              # exact duplicates
out = Path(sys.argv[1])
out.parent.mkdir(parents=True, exist_ok=True)
buf = io.StringIO(); df.to_csv(buf, index=False)
with zipfile.ZipFile(out, "w") as z:
    z.writestr("RTA_EDSA_SYNTHETIC.csv", buf.getvalue())
print("wrote", out, len(df), "rows")
