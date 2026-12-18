from common import *
from sklearn.model_selection import train_test_split

df, x, y, g = load("SMC")
tr, te = train_test_split(np.arange(len(df)), test_size=0.2, random_state=42)
hp = {"Random Forest": dict(n_estimators=500, max_depth=None, max_features=1.0),
      "Gradient Boosting": dict(n_estimators=200, learning_rate=0.05, max_depth=3),
      "XGBoost": dict(n_estimators=200, learning_rate=0.05, max_depth=4, subsample=1.0, colsample_bytree=1.0),
      "Linear Regression": {}, "Decision Tree": {}}

rows = []
for model, h in hp.items():
    for log in [False, True]:
        pred = predict_oof(df, x, y, model, params(model, **h, log_target=log), [(tr, te)])[te]
        rows.append({"Model": model, "Target": "log10" if log else "raw", **MLEngine.score(df[y].iloc[te], pred)})

t = pd.DataFrame(rows).round(4)
t.to_csv(OUT / "table8_smc.csv", index=False)
print(t.to_string(index=False))
