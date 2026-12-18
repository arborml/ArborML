from common import *
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler

df, x, y, g = load("Tensile")
X, Y, steel = df[x].to_numpy(float), df[y].to_numpy(), (df.material_code == 1).to_numpy()
for scaled in [True, False]:
    pred = np.zeros(len(Y))
    for tr, te in logo_folds(df[g]):
        Xtr, Xte = X[tr], X[te]
        if scaled:
            s = StandardScaler().fit(Xtr); Xtr, Xte = s.transform(Xtr), s.transform(Xte)
        gb = GradientBoostingRegressor(n_estimators=200, learning_rate=0.1, max_depth=3, max_features=1.0, random_state=42)
        pred[te] = gb.fit(Xtr, Y[tr]).predict(Xte)
    print(f"{'standardised (ArborML)' if scaled else 'unscaled':24s} LOGO RMSE: all {rmse(pred, Y):.1f} MPa, "
          f"steel {rmse(pred[steel], Y[steel]):.1f} MPa")
