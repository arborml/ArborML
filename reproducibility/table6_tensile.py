from common import *

df, x, y, g = load("Tensile")
p = params("Gradient Boosting")
cv = predict_oof(df, x, y, "Gradient Boosting", p, random_folds(len(df)))
logo = predict_oof(df, x, y, "Gradient Boosting", p, logo_folds(df[g]))

rows = []
for name, k in [("All materials", df.index >= 0), ("HCT590X (steel)", df.material_code == 1),
                ("EN-AW 6014 T4", df.material_code == 2), ("EN-AW 6014 T6", df.material_code == 3)]:
    d = df[k]
    s = d.groupby(g)[y].agg(["var", "count"])
    sw = np.sqrt(((s["count"] - 1) * s["var"]).sum() / (s["count"] - 1).sum())  
    r_cv, r_logo = rmse(cv[k], d[y]), rmse(logo[k], d[y])
    r2 = lambda pr: 1 - np.sum((d[y] - pr[k]) ** 2) / np.sum((d[y] - d[y].mean()) ** 2)
    rows.append([name, f"{len(d)} ({d[g].nunique()})", sw, r_cv, r_logo, r_cv / sw, r_logo / sw, r2(cv), r2(logo)])

t = pd.DataFrame(rows, columns=["Material", "N (series)", "sigma_w", "RMSE CV", "RMSE LOGO",
                                "CV/sigma_w", "LOGO/sigma_w", "R2 CV", "R2 LOGO"]).round(3)
t["LOGO/CV"] = (t["RMSE LOGO"] / t["RMSE CV"]).round(2)
t.to_csv(OUT / "table6_tensile.csv", index=False)
print(t.to_string(index=False))
