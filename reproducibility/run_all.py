import importlib.metadata as md
import platform
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ["fig1_benchmark.py", "fig4_fig7_tensile.py", "fig6_tensile_models.py", "table6_tensile.py", "table7_fatigue.py", "table8_smc.py",
           "table9_safeguards.py", "false_alarms_pv.py", "check_scaling.py", "fig10_leak_noise.py"]

(HERE / "results").mkdir(exist_ok=True)
with open(HERE / "results" / "versions.txt", "w") as f:
    f.write(f"Python {platform.python_version()} on {platform.platform()}\n")
    for pkg in ["arborml", "numpy", "pandas", "scikit-learn", "xgboost", "matplotlib", "openpyxl"]:
        f.write(f"{pkg} {md.version(pkg)}\n")
print((HERE / "results" / "versions.txt").read_text())
