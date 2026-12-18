from common import *

df, x, y, g = load("Fatigue")
hp = dict(n_estimators=100, max_depth=3, learning_rate=0.2, colsample_bytree=0.6, subsample=1.0)  

rows = []
for scheme, folds in [("random", random_folds(len(df))), ("grouped by condition", group_folds(df[g]))]:
    for log in [False, True]:
        pred = predict_oof(df, x, y, "XGBoost", params("XGBoost", **hp, log_target=log), folds)
        s = pd.DataFrame([MLEngine.score(df[y].iloc[te], pred[te]) for _, te in folds])
        m = lambda k, f=1: f"{s[k].mean() / f:.2f} +/- {s[k].std(ddof=0) / f:.2f}"
        rows.append([scheme, "log10" if log else "raw", m("R²"), m("R² (log)"), m("RMSE", 1e3), m("MAE", 1e3),
                     m("MAPE (%)"), int((pred <= 0).sum())])

t = pd.DataFrame(rows, columns=["CV", "Target", "R2", "R2 (log10)", "RMSE (1e3 cycles)", "MAE (1e3 cycles)",
                              "MAPE (%)", "predictions <= 0"])
t.to_csv(OUT / "table7_fatigue.csv", index=False)
print(t.to_string(index=False))
