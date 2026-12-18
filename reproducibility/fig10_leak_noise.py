from common import *
from arborml.app import detect_leakage
rng = np.random.default_rng(42)
DATASETS = {n: load(n) for n in ["SMC", "Tensile", "Fatigue", "PV"]}
LEVELS = {"multiplicative noise (% of y)": np.arange(0, 20.05, 0.1),
          "additive noise (% of mean y)": np.arange(0, 20.05, 0.1),
          "rounding step (% of mean y)": np.arange(0, 60.05, 0.1)}


def degrade(v, kind, level):
    if kind.startswith("mult"):
        return v * (1 + rng.normal(0, level / 100, len(v)))
    if kind.startswith("add"):
        return v + rng.normal(0, level / 100 * v.mean(), len(v))
    step = level / 100 * v.mean()
    return v if step == 0 else np.maximum(np.round(v / step) * step, step)


def alert(name, kind, level):
    df, x, y, _ = DATASETS[name]
    if name == "PV":
        x = [df.columns[4], df.columns[5]]
        d = df.assign(**{y: degrade(df[y].to_numpy(float), kind, level)})
        return bool(detect_leakage(d, x, [y]))
    d = df.assign(leak=degrade(df[y].to_numpy(float), kind, level))
    return bool(detect_leakage(d, x + ["leak"], [y]))


rows = [(n, k, lv, 100 * np.mean([alert(n, k, lv) for _ in range(100 if lv > 0 and not k.startswith("round") else 1)]))
        for n in DATASETS for k, lvs in LEVELS.items() for lv in lvs]
t = pd.DataFrame(rows, columns=["Dataset", "Degradation", "Level", "Alert rate (%)"])
t.to_csv(OUT / "fig10_leak_noise.csv", index=False)

colors = {"PV": "purple", "Tensile": "tab:blue", "Fatigue": "tab:orange", "SMC": "tab:green"}
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
for ax, kind in zip(axs, LEVELS):
    for n, c in colors.items():
        s = t[(t.Dataset == n) & (t.Degradation == kind)]
        ax.plot(s.Level, s["Alert rate (%)"], color=c, label=n, lw=2)
    ax.set_xlabel(kind); ax.grid(alpha=0.3)
axs[0].set_ylabel("Leak flagged (%)"); axs[0].legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "fig10_leak_noise.png", dpi=200)

print(t[t["Alert rate (%)"] >= 50].groupby(["Degradation", "Dataset"]).Level.max().unstack().round(2))
