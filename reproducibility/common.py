from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from arborml.app import MLEngine, FeaturePreprocessor, MODEL_SPECS
import matplotlib.pyplot as plt

plt.switch_backend("Agg")                     

DATA = Path(__file__).resolve().parent.parent / "datasets"
OUT = Path(__file__).resolve().parent / "results"
OUT.mkdir(exist_ok=True)


def load(name):
    if name == "SMC":
        df = pd.read_excel(DATA / "Bures_SMC.xlsx")
        return df, list(df.columns[:5]), df.columns[5], None
    if name == "Tensile":
        df = pd.read_excel(DATA / "Gerritzen_Tensile.xlsx")
        return df, list(df.columns[1:7]), "stress_max_MPa", "group_series"
    if name == "Fatigue":
        df = pd.read_excel(DATA / "Azadi_HCF_testing_raw_data.xlsx", skiprows=[1])  
        df.columns = df.columns.str.strip()
        x = ["Fretting force", "Lubrication", "Corrosion", "Nano-particles", "Heat-treating", "Stress"]
        df = df.astype({c: float for c in x + ["Lifetime"]})
        df["condition"] = df.groupby(x).ngroup()          
        return df, x, "Lifetime", "condition"
    if name == "PV":
        df = pd.read_excel(DATA / "Al_Mansur_PV.xlsx")
        return df, list(df.columns[2:6]), df.columns[6], None   
    raise ValueError(name)


def params(model, **changes):
    p = {q.key: q.default for q in MODEL_SPECS[model]["params"]}
    p.update(changes)
    return p


def random_folds(n, seed=42):
    return MLEngine._cv_splits(n, None, seed)


def group_folds(groups, seed=42):
    return MLEngine._cv_splits(len(groups), np.asarray(groups), seed)


def logo_folds(groups):
    groups = np.asarray(groups)
    return [(np.where(groups != g)[0], np.where(groups == g)[0]) for g in np.unique(groups)]


def predict_oof(df, x, y, model, p, folds):
    pred = np.zeros(len(df))
    for tr, te in folds:
        pipe = Pipeline([("scale", FeaturePreprocessor(use_native_cat=(model == "XGBoost"))),
                         ("model", MLEngine._build_estimator(model, p, 1))])
        pipe.fit(df[x].iloc[tr], df[y].iloc[tr].to_numpy())
        pred[te] = pipe.predict(df[x].iloc[te])
    return pred


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))
