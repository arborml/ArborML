from common import *
from arborml.app import detect_leakage, target_decades, replicate_summary, LEAK_R, DECADES_WARN, \
    REPLICATE_MAX_UNIQUE_FRAC, GROUP_GAP_FACTOR
from itertools import combinations


def max_r(df, x, y):
    Y, num = df[y].to_numpy(float), [c for c in x if df[c].nunique() > 2]
    r = [abs(np.corrcoef(df[c], Y)[0, 1]) for c in num]
    if (Y > 0).all():
        pos = [np.log(df[c].to_numpy(float)) for c in num if (df[c] > 0).all()]
        r += [abs(np.corrcoef(z, np.log(Y))[0, 1]) for z in pos]
        r += [abs(np.corrcoef(a + s * b, np.log(Y))[0, 1]) for a, b in combinations(pos, 2) for s in (1, -1)
              if np.std(a + s * b) > 0]
    return max(r)


rows = []
for name in ["SMC", "Tensile", "Fatigue", "PV"]:
    df, x, y, g = load(name)
    n, u = replicate_summary(df, x)
    row = {"Dataset": name, "max|r|": max_r(df, x, y), "leak flagged": bool(detect_leakage(df, x, [y])),
           "D": target_decades(df[y]), "U/N": u / n}
    for log in [False, True]:                           
        pred = predict_oof(df, x, y, "Gradient Boosting", params("Gradient Boosting", log_target=log),
                           random_folds(len(df)))
        row["CV MAPE log10" if log else "CV MAPE raw"] = 100 * np.mean(np.abs(pred - df[y]) / df[y])
    if g is not None:                                   
        p = params("Gradient Boosting", log_target=row["D"] >= DECADES_WARN)
        r_logo = MLEngine._group_validate(df, x, [y], "Gradient Boosting", p, g).loc[y, "RMSE"]
        r_cv = MLEngine._random_cv_validate(df, x, [y], "Gradient Boosting", p).loc[y, "RMSE"]
        rng, shuffled = np.random.RandomState(0), []
        for _ in range(10):                             
            d = df.copy(); d[g] = rng.permutation(d[g].values)
            shuffled.append(MLEngine._group_validate(d, x, [y], "Gradient Boosting", p, g).loc[y, "RMSE"] / r_cv)
        row.update({"LOGO/CV RMSE": r_logo / r_cv, "shuffled groups": np.mean(shuffled)})
        if p["log_target"]:                             
            a = predict_oof(df, x, y, "Gradient Boosting", p, logo_folds(df[g]))
            b = predict_oof(df, x, y, "Gradient Boosting", p, random_folds(len(df)))
            ly = np.log10(df[y])
            row["LOGO/CV RMSE (log10 scale)"] = rmse(np.log10(a), ly) / rmse(np.log10(b), ly)
    rows.append(row)

t = pd.DataFrame(rows).round(4)
t.to_csv(OUT / "table9_safeguards.csv", index=False)
print(f"Thresholds: |r| > {LEAK_R}, D >= {DECADES_WARN}, U/N <= {REPLICATE_MAX_UNIQUE_FRAC}, ratio >= {GROUP_GAP_FACTOR}")
print(t.to_string(index=False))
