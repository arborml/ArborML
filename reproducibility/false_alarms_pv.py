from common import *
from arborml.app import detect_leakage

df, _, y, _ = load("PV")
x = list(df.columns[2:6])                               
lines = detect_leakage(df, x, [y])
pd.DataFrame({"warning": lines}).to_csv(OUT / "false_alarms_pv.csv", index=False)
print("\n".join(lines))
