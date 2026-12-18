from common import *

df, x, y, g = load("Tensile")
rows = []
for model in ["Decision Tree", "Random Forest", "Gradient Boosting", "XGBoost", "Linear Regression"]:
    p = params(model)
    folds = random_folds(len(df))
    pred = predict_oof(df, x, y, model, p, folds)
    cv = pd.DataFrame([MLEngine.score(df[y].iloc[te], pred[te]) for _, te in folds])
    logo = MLEngine.score(df[y], predict_oof(df, x, y, model, p, logo_folds(df[g])))
    rows.append({"Model": model, "RMSE CV": cv["RMSE"].mean(), "RMSE CV sd": cv["RMSE"].std(ddof=0),
                 "RMSE LOGO": logo["RMSE"], "LOGO/CV": logo["RMSE"] / cv["RMSE"].mean(),
                 "R2 CV": cv["R²"].mean(), "R2 LOGO": logo["R²"]})

t = pd.DataFrame(rows).round(3)
t.to_csv(OUT / "fig6_tensile_models.csv", index=False)
print(t.to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 3.6))
yy = np.arange(len(t))[::-1]
ax.errorbar(t["RMSE CV"], yy, xerr=t["RMSE CV sd"], fmt="o", mfc="white", color="tab:blue", label="Random 5-fold CV (mean ± SD)")
ax.plot(t["RMSE LOGO"], yy, "o", color="tab:orange", label="Leave-One-Group-Out (43 test series)")
for yi, (_, row) in zip(yy, t.iterrows()):
    ax.text(row["RMSE LOGO"] * 1.08, yi, f"×{row['LOGO/CV']:.1f}", va="center", fontsize=9)
ax.set_xscale("log"); ax.set_yticks(yy, t.Model); ax.set_xlabel("RMSE of the UTS (MPa, log scale)")
ax.set_xlim(3, 150)
ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False); fig.tight_layout()
fig.savefig(OUT / "fig6_tensile_models.png", dpi=200)
