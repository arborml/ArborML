from common import *

df, x, y, g = load("Tensile")
m = MLEngine.train(df, x, [y], "Gradient Boosting", params("Gradient Boosting"), do_cv=True)
print(f"Hold-out R2 = {m.metrics.loc[y, 'R²']:.4f}")
print(f"5-fold CV R2 = {m.cv_mean:.4f} +/- {m.cv_std:.4f}")
print("Diagnostics:", *m.diagnostics, sep="\n  ")

# Fig. 7: EN-AW 6014 T6, DIN 50125, 2 mm, 90 deg, 100 s-1, 23 degC
case = {"material_code": 3, "geometry_DIN50125": 1, "thickness_mm": 2.0, "orientation_deg": 90,
        "log10_strain_rate": 2.0, "temperature_C": 23}
mg = MLEngine.train(df, x, [y], "Gradient Boosting", params("Gradient Boosting"), group_col=g)
print(f"Fig. 7 prediction = {mg.predict([case[c] for c in x])[0]:.1f} MPa "
      f"(without group column: {m.predict([case[c] for c in x])[0]:.1f} MPa)")
