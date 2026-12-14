<div align="center">

# ArborML

**A Python-based GUI application for tree-based machine learning prediction of material properties**

[![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/arborml/ArborML/blob/main/LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey)]()
[![PyPI](https://img.shields.io/pypi/v/arborml)](https://pypi.org/project/arborml/)
[![Languages](https://img.shields.io/badge/UI%20languages-7-orange)]()
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22694720.svg)](https://doi.org/10.5281/zenodo.22694720)

</div>

---

## Overview

Machine learning is now routine in materials science, but using it still usually means writing code. **ArborML** (from *arbor*, Latin for tree, and *ML*) closes that gap. It is a cross-platform desktop application that provides a complete, code-free workflow for **tree-based machine learning on tabular experimental data**.

Starting from a standard spreadsheet, ArborML takes you through:

- data exploration;
- model training;
- model interpretation;
- on-demand prediction;
- automated PDF reporting.

Everything is driven from a single vertical sidebar.

Unlike general-purpose platforms, ArborML is deliberately narrow in scope. It focuses on **tabular regression with tree-based and linear models**, so the standard sequence of a materials-science ML study becomes the default path rather than something you have to assemble yourself.

ArborML also includes **validation safeguards** that warn you before a model looks better than it really is. They cover target leakage, targets spanning several orders of magnitude, and replicate specimens split between training and test sets. See [Validation safeguards](#validation-safeguards).

## Table of contents

- [Key features](#key-features)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Workflow in detail](#workflow-in-detail)
- [Supported data formats](#supported-data-formats)
- [Available models](#available-models)
- [Validation safeguards](#validation-safeguards)
- [Example datasets](#example-datasets)
- [Repository structure](#repository-structure)
- [Worked example: soft magnetic composites](#worked-example-soft-magnetic-composites)
- [Interface languages](#interface-languages)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [Citation](#citation)
- [License](#license)
- [Contact](#contact)

## Key features

| | |
|---|---|
| - **Multi-format import** | `.xlsx`, `.xls`, `.csv`, `.txt`, `.dat`, plus a dedicated button for `.json` |
| - **Data exploration** | Per-variable histograms and Pearson correlation heatmaps in one click |
| - **Four tree-based models** | Decision Tree, Random Forest, Gradient Boosting, XGBoost |
| - **Linear regression baseline** | Check whether your variables are linearly dependent before going further |
| - **Editable hyperparameters** | Sensible defaults suggested for every model, all of them adjustable before training |
| - **Model interpretation** | True vs. predicted plots, R², RMSE, MSE, MAE, MAPE, R² (log), feature importance, SHAP values |
| - **Validation safeguards** | Target-leakage check, log10 suggestion for multi-decade targets, replicate detection, group-aware and leave-one-group-out validation |
| - **On-demand prediction** | Enter input values, click **Predict**, read the predicted response, no batch file needed |
| - **Model export** | Save a trained model to a self-contained `.arborml` file and reload it later |
| - **PDF report** | Figures, data summary, hyperparameters, metrics, safeguard warnings, timestamp and all session predictions in one document |
| - **Seven UI languages** | English, Spanish, French, German, Chinese, Japanese, Korean |
| - **Dark / light mode** | Switchable at any time |

## Installation

### Requirements

- **Python** 3.9 or later
- **OS**: Windows 10/11, macOS 12+, or Linux (tested on Ubuntu 26.04.1 LTS)
- **CPU**: x86-64 or ARM64
- **RAM**: 8 GB recommended
- **GPU**: not required

### System prerequisites (macOS and Linux)

Two system packages cannot be installed by pip, so `pip install arborml` does not install them.

- **macOS**: XGBoost needs the OpenMP runtime. Install it once with `brew install libomp`. Without it, ArborML still starts but the XGBoost model is disabled, and a message in the terminal explains how to enable it.
- **Linux**: the graphical interface needs Tk, for example `sudo apt install python3-tk` on Debian/Ubuntu.

The python.org installers for Windows and macOS already include Tk. See [INSTALL.md](https://github.com/arborml/ArborML/blob/main/INSTALL.md) for all system packages, platform-specific steps and tested configurations.

### Install with pip (recommended)

```bash
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate

pip install arborml
arborml
```

`arborml` launches the graphical interface (`python -m arborml` works too).
Upgrade later with `pip install --upgrade arborml`.

### Install from source

```bash
git clone https://github.com/arborml/ArborML.git
cd ArborML
python -m venv .venv
# activate it as above, then:
pip install -e .
arborml
```

`python run_arborml.py` still works from the repository root once the
dependencies are installed (`pip install -r requirements.txt`).

### Dependencies

```
customtkinter
pillow
pandas
numpy
openpyxl
xlrd
scikit-learn
joblib
xgboost
shap
matplotlib
seaborn
reportlab
```

`tkinter` cannot be installed with pip. It ships with the python.org installers for Windows and macOS. On Debian/Ubuntu, and with Homebrew's Python, install it separately:

```bash
sudo apt install python3-tk   # Debian / Ubuntu
brew install python-tk        # macOS, Homebrew Python
```

## Quick start

1. **Launch** ArborML.
2. Click **Load a file** and select your dataset. The interface displays the file name, the number of rows and columns, and the column names read from the first line (these can be renamed). To try ArborML right away, use one of the files in [`datasets`](https://github.com/arborml/ArborML/blob/main/datasets).
3. In **Explore**, click **Histograms** and **Correlation heatmap** to inspect the data.
4. In **Modeling**, pick a model, select the inputs and the output, review the hyperparameters and the analysis options, and click **Train the model**. If your file contains replicates, declare a group column (see [Validation safeguards](#validation-safeguards)).
5. Read the true-vs-predicted plot, the metrics, the feature importances, the SHAP summary and any safeguard warning.
6. Click **Simulate results**, enter your input values, click **Predict** and read the prediction.
7. Click **PDF report** to export everything to PDF.

## Workflow in detail

### 1. Import

The dataset is expected as a standard tabular file: one row per sample, one column per variable, variable names on the first line. After loading, ArborML reports the dimensions of the dataset and lists the detected columns, which you can rename directly in the interface.

Text columns are encoded automatically:

- columns with 3 to 10 categories are one-hot encoded;
- binary columns and columns with many categories (names, identifiers) are ordinal encoded.

Rows with missing or non-numeric values are removed, and ArborML tells you how many.

### 2. Explore

- **Histograms**: distribution of each individual variable, useful for spotting gaps, imbalance, or discretised parameters.
- **Correlation heatmap**: Pearson correlation coefficients between all variables, on a -1 to 1 scale.

### 3. Train

Select the input variables, the output variable and the model. Default hyperparameters are proposed for each estimator and can be edited before training. All estimators are wrapped behind a common interface, so switching between a decision tree and XGBoost changes nothing in your workflow.

The model window also offers these analysis options:

- **Cross-validation (5 folds)**;
- **SHAP analysis**;
- **Train on log10(y)**, for targets spanning several decades;
- **Group column (leakage-safe split)**, to keep replicates together.

When you click **Train the model**, ArborML first runs its target-leakage and log10 checks. After training, it runs its replicate and group checks. See [Validation safeguards](#validation-safeguards).

After training, ArborML displays:

- the **true vs. predicted** scatter plot on the held-out subset;
- the **performance metrics**: R², RMSE, MSE and MAE, plus MAPE and R² (log) when the target is strictly positive, and cross-validation mean ± SD when selected;
- the **feature importance** bar chart;
- the **SHAP** summary, showing how each input variable pushes the prediction;
- any **safeguard warning**.

Feature importance uses each model's built-in measure and is scaled to sum to 100 %. For tree-based models, it is the reduction of the prediction error brought by each variable when the trees split the data. For linear regression, it is the magnitude of each coefficient, computed on standardised inputs.

Trained models can be exported to a `.arborml` file with **Export model** and reloaded with **Import model**. An `.arborml` file is a joblib file that contains:

- the fitted model;
- the fitted pre-processing;
- the variable names;
- the hyperparameters;
- the validation metrics;
- the log10 option.

Only load `.arborml` files that you trust: like any pickle-based file, they can execute code when opened.

### 4. Predict on demand

This is the part that makes ArborML an exploratory tool rather than a batch predictor. The **Simulate results** window exposes one field per input variable. Enter the values, click **Predict**, and read the predicted response. There is no need to prepare a file of candidate conditions in advance.

Every prediction made during the session is buffered in memory and carried into the final report.

Always keep your inputs inside the range covered by the training dataset, and preferably close to combinations that were actually measured. Tree-based models do not extrapolate!

### 5. Report

The PDF report assembles, in one self-contained document:

- the date and time of generation;
- a data summary;
- all figures produced during the session;
- the model configuration and hyperparameters;
- the performance metrics and the validation scheme used;
- the safeguard warnings, including any leakage warning that was ignored;
- every interactive prediction made.

The report is intended for archiving, sharing with colleagues, and reuse when writing a paper or preparing slides. It also addresses a common source of irreproducibility: the data file, hyperparameters and timestamps are usually specified in scripts but omitted from the outputs.

## Supported data formats

| Format | Extension | Import |
|---|---|---|
| Excel | `.xlsx`, `.xls` | Load a file |
| Comma-separated | `.csv` | Load a file |
| Text / data | `.txt`, `.dat` | Load a file |
| JSON | `.json` | Import JSON (the loaded dataset can also be saved with **Export to JSON**) |
| Saved ArborML model | `.arborml` | Import model |

## Available models

| Model | Library | Typical use |
|---|---|---|
| Decision Tree | scikit-learn | Fast, fully interpretable baseline |
| Random Forest | scikit-learn | Robust general-purpose ensemble |
| Gradient Boosting | scikit-learn | Strong accuracy on small tabular datasets |
| XGBoost | xgboost | Regularised boosting, efficient on larger tables |
| Linear Regression | scikit-learn | Reference model to test linear dependence |

The default hyperparameters follow scikit-learn, with two exceptions:

- the ensemble models use more trees (200);
- XGBoost uses more conservative settings: learning rate 0.05, and row and column subsampling of 0.8.

> The current version supports **regression on tabular data of moderate size**. Classification is not supported yet.

## Validation safeguards

Experimental materials datasets are usually small. They often contain replicate specimens and can span several orders of magnitude. Under these conditions, a model can look excellent and still fail on new data. ArborML runs three checks to catch the most common causes:

| Safeguard | Triggered when | When it runs | What ArborML does |
|---|---|---|---|
| **Target leakage** | an input (or the ratio or product of two inputs) reproduces the target with \|r\| > 0.999 | when you click **Train the model**, before fitting | names the variables and asks whether to continue |
| **Target spanning several decades** | the target is strictly positive and D = log10(max/min) ≥ 2 | when you click **Train the model**, before fitting | suggests training on log10(y) |
| **Replicates / grouped data** | no group column is declared and distinct input combinations ≤ 80 % of the rows | after training | suggests a group column |
| **Group gap** | a group column is declared and the leave-one-group-out RMSE is at least 1.5 × the random 5-fold CV RMSE | after training | warns that random-split metrics are optimistic |

Every safeguard is **advisory**: it never blocks the analysis, and the final decision stays with you. All warnings are shown in the interface and reproduced in the PDF report. If you ignore a leakage warning, the report says so. The thresholds are fixed defaults; their sensitivity on four public datasets is documented in the ArborML paper.

### 1. Target-leakage check

Leakage means the model is given information that would not be available when predicting a genuinely new sample. A typical case is a target that is computed from the inputs. Such a model looks almost perfect, but it is useless in practice.

When you click **Train the model**, ArborML checks every numeric input with more than two distinct values. Non-numeric and binary columns are skipped. An input *x* is flagged when

```
max( |r(x, y)| , |r(ln x, ln y)| ) > 0.999
```

where *r* is the Pearson correlation coefficient. The log-scale term is used only when *x* and *y* are strictly positive. Using it means power laws (y ≈ C·x^k) are caught as well as linear relations.

For every pair of strictly positive inputs (*a*, *b*), the same criterion is applied in log space to their ratio and their product:

```
|r(ln a − ln b, ln y)| > 0.999   →  "y is proportional to a / b"
|r(ln a + ln b, ln y)| > 0.999   →  "y is proportional to a × b"
```

Here *proportional* means y ≈ C·(a/b)^k or y ≈ C·(a·b)^k for some constant C and exponent k. The exponent does not have to be 1. This catches, for example, a stress computed from a load and a cross-section, or a power computed from a voltage and a current.

If something is flagged, a **Possible target leakage** dialog lists each relation with its |r|:

- **No** returns to the model window, so you can untick the input.
- **Yes** trains anyway, and the warning is written at the top of the report.

> **Limits.** The check is designed for exact or near-exact leaks: copies, unit conversions, formulas. With |r| > 0.999, noise larger than about 4.5 % of the target's standard deviation is enough to hide a leak. A strong but physically legitimate relation can also be flagged. Treat the warning as a prompt to think about where each input comes from.

### 2. Targets spanning several orders of magnitude (log10 suggestion)

When a target covers several decades, absolute metrics are dominated by the largest values. Examples are fatigue lives from 10² to 10⁶ cycles, or frequencies from 1 to 3000 kHz. A model can then reach R² ≈ 0.99 while being wrong by more than 100 % on the small values.

For each strictly positive target, ArborML computes the dynamic range

```
D = log10( max(y) / min(y) )
```

If **D ≥ 2**, a dialog appears before training, for example: *"Lifetime" spans 3.4 decades (500 to 1.4e+06)… Train on log10(Lifetime)?*

- **Yes** trains on log10(y) and ticks the option **Train on log10(y) (targets spanning several decades)**.
- **No** trains on the raw values.
- **Cancel** stops.

You can also tick this option yourself before training. It is refused if the target contains zero or negative values.

When log10(y) is used, predictions are transformed back to the original scale. This applies to the hold-out test, cross-validation, the simulation window and the saved model. R², RMSE, MSE and MAE are therefore always in the target's own units.

Whenever the target is strictly positive, ArborML also reports two **relative metrics**. They give small and large values the same weight:

- **MAPE (%)**: the mean absolute percentage error;
- **R² (log)**: R² computed on log10(y) and log10(prediction).

For a multi-decade target, compare models on MAPE and R² (log) as well as on R².

### 3. Replicates, group column and leave-one-group-out validation

Many experimental files contain **replicates**: several specimens tested under the same conditions. With a random split, some replicates of a condition land in the training set and others in the test set. The model then only has to reproduce a condition it has already seen, so the metrics measure the scatter between replicates rather than the ability to predict a new condition.

#### Replicate detection

After training, if **no group column** is declared, ArborML counts the number *U* of distinct input combinations among the *N* rows. If

```
U / N ≤ 0.8      (at least 20 % of the rows repeat an existing combination)
```

a tip is shown in the results and in the report. It reads, for example: *187 rows but only 43 distinct input combinations… Declare a group column that identifies them (not used as an input).*

ArborML also looks for a **candidate group column** among the columns that are neither inputs nor targets. A column is proposed when it has at least two levels, fewer levels than rows, and each of its levels corresponds to a single input combination. A test-series or batch identifier is the typical case.

#### Declaring a group column

In the model window, select the column in **Group column (leakage-safe split)**. The column must not be ticked as an input or an output. Typical group columns are a test series, a batch, a specimen plate or a heat number. The column must already exist in your file: ArborML does not create groups automatically.

Once a group column is declared:

- **Hold-out split by group.** The test set is made of whole groups. The test size applies to the share of groups, not of rows.
- **Cross-validation by group** (when **Cross-validation (5 folds)** is ticked). The groups are shuffled with the random seed and divided into 5 folds, or fewer if there are fewer than 5 groups. All rows of a group are always in the same fold.
- **Leave-One-Group-Out (LOGO).** Each group is held out in turn and predicted by a model trained on all the others. This is the most realistic estimate of the error for a condition that has never been measured.
- **Comparison with random 5-fold CV.** The same model is also evaluated with an ordinary random 5-fold CV. ArborML then compares the two RMSE values:

```
RMSE(LOGO) / RMSE(random 5-fold CV) ≥ 1.5   →  warning
```

- A ratio **≥ 1.5** gives a ⚠ warning: random-split metrics are optimistic for a level that was never measured.
- A smaller ratio gives a confirmation that no leakage between groups is visible.

Both RMSE values and their ratio are reported in the results window and in the PDF report.

#### Example

`datasets/Gerritzen_Tensile.xlsx` contains 187 uniaxial tensile tests on HCT590X steel and EN-AW 6014 aluminium (T4, T6). They correspond to 43 test conditions with 3 to 5 replicates each, and the `group_series` column identifies the test series.

1. Load the file and open **Gradient Boosting** with its default hyperparameters.
2. Tick `material_code`, `geometry_DIN50125`, `thickness_mm`, `orientation_deg`, `log10_strain_rate` and `temperature_C` as inputs, and `stress_max_MPa` as the output. Leave `group_series` unticked.
3. Train with the group column set to **(none)**. The metrics look almost perfect (R² ≈ 0.999), and ArborML suggests `group_series` as a group column.
4. Select `group_series` in **Group column (leakage-safe split)** and train again. The random 5-fold CV RMSE is about 5 MPa, close to the scatter between replicates. The LOGO RMSE is about 10 MPa. The ratio of about 2 triggers the warning.

Predicting a new test condition is therefore about twice as inaccurate as a random split suggests.

## Example datasets

The [`datasets`](https://github.com/arborml/ArborML/blob/main/datasets) folder contains the four public datasets used in the ArborML paper. Each one illustrates a different safeguard and can be opened directly with **Load a file**. Column descriptions, units, levels and data notes are given in [`datasets/README.md`](https://github.com/arborml/ArborML/blob/main/datasets/README.md).

| File | Material system | Rows | Target | Used to illustrate |
|---|---|---|---|---|
| [`Bures_SMC.xlsx`](https://github.com/arborml/ArborML/blob/main/datasets/Bures_SMC.xlsx) | Fe–3 wt% MgO soft magnetic composites | 282 | Resonance frequency (kHz), 0.9–3300 | Benchmark, log10 suggestion |
| [`Gerritzen_Tensile.xlsx`](https://github.com/arborml/ArborML/blob/main/datasets/Gerritzen_Tensile.xlsx) | HCT590X steel, EN-AW 6014 T4/T6 aluminium, uniaxial tension | 187 | Ultimate tensile strength (MPa) | Replicate detection, group column, LOGO |
| [`Azadi_HCF_testing_raw_data.xlsx`](https://github.com/arborml/ArborML/blob/main/datasets/Azadi_HCF_testing_raw_data.xlsx) | AlSi12CuNiMg piston alloy, high-cycle fatigue | 147 | Fatigue life (cycles), 500–1.4 × 10⁶ | log10 suggestion |
| [`Al_Mansur_PV.xlsx`](https://github.com/arborml/ArborML/blob/main/datasets/Al_Mansur_PV.xlsx) | Aged photovoltaic modules (10, 40, 80, 250 W) | 160 | Maximum power Pm (W) | Target-leakage check (Pm = Vmp × Imp) |

These files are copies of openly published data, redistributed for reproducibility. **If you use them, cite the original publications:**

**Soft magnetic composites (`Bures_SMC.xlsx`)**

- Milyutin V., Bures R., Faberova M., *et al.* (2024). *The first experimentally obtained data set on processing parameters and properties of soft magnetic composites* [Dataset]. Figshare. https://doi.org/10.6084/m9.figshare.25975198.v1
- Bures R., Milyutin V.A., Faberova M., Bircakova Z., Kollar P., Fuzer J. (2025). The first experimentally obtained dataset on processing parameters and properties of soft magnetic composites. *Scientific Data*, 12, 8. https://doi.org/10.1038/s41597-024-04286-w

**Tensile tests (`Gerritzen_Tensile.xlsx`)**

- Gerritzen J., Schlichter M., Goetz S., Kupfer R. (2026). Comprehensive dataset of temperature and strain-rate dependent material behavior of HCT590X and EN-AW 6014. *Data in Brief*, 69, 113245. https://doi.org/10.1016/j.dib.2026.113245
- Schlichter M., Böhnke M., Meschut G., Bobbert M., Gerritzen J., Kupfer R. (2026). *Mechanical response data of HCT590X and EN AW-6014 across temperatures and strain rates* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21390267

**High-cycle fatigue (`Azadi_HCF_testing_raw_data.xlsx`)**

- Azadi M., Aghareb Parast M.S. (2022). Data analysis of high-cycle fatigue testing on piston aluminum-silicon alloys under various conditions: Wear, lubrication, corrosion, nano-particles, heat-treating, and stress. *Data in Brief*, 41, 107984. https://doi.org/10.1016/j.dib.2022.107984
- Azadi M., Matin M. (2024). Interpretation of fatigue lifetime prediction by machine learning modeling in piston aluminum alloys under different manufacturing and loading conditions. *Frattura ed Integrità Strutturale*, 18(68), 357–370. https://doi.org/10.3221/IGF-ESIS.68.24

**Photovoltaic modules (`Al_Mansur_PV.xlsx`)**

- Al Mansur A., Amin M.R., Islam M.I., Shihavuddin A.S.M. (2023). Electrical data of 10W, 40W, 80W, and 250W photovoltaic modules under the aging condition: Tested by a Solar Manufacturer Company in Bangladesh. *Data in Brief*, 47, 108989. https://doi.org/10.1016/j.dib.2023.108989

## Repository structure

```
ArborML/
├── arborml/              # Python package (application code, CLI entry point)
├── datasets/             # Four example datasets used in the paper
│   ├── README.md         # Columns, units, levels and references of each file
│   ├── Al_Mansur_PV.xlsx
│   ├── Azadi_HCF_testing_raw_data.xlsx
│   ├── Bures_SMC.xlsx
│   └── Gerritzen_Tensile.xlsx
├── run_arborml.py         # Launcher for running from the repository root
├── INSTALL.md            # Detailed installation guide
├── LICENSE               # GPL-3.0
├── README.md
├── pyproject.toml
└── requirements.txt
```

## Worked example: soft magnetic composites

This example uses `datasets/Bures_SMC.xlsx`, based on the openly available dataset of Milyutin, Bureš *et al.* Soft magnetic composites (SMCs) were produced from an Fe-3wt% MgO powder mixture by dry mixing, cold pressing and sintering, with five processing parameters varied:

| Parameter | Range |
|---|---|
| MgO particle size | 10 to 1000 nm |
| Compaction pressure | 600 to 1250 MPa |
| Sintering temperature | 350 to 900 °C |
| Sintering time | 0 to 60 min |
| Sintering atmosphere | label encoded: 1 = air, 2 = no annealing, 3 = nitrogen |

This gives **282 samples** covering 274 distinct parameter combinations. The **resonance frequency** is used as the target variable, and only the six relevant columns are kept.

The resonance frequency spans 0.9 to 3300 kHz (3.6 decades), so ArborML suggests training on log10(y) as soon as you click **Train the model**.

### Results with Gradient Boosting

| Metric | Value |
|---|---|
| R² | 0.9939 |
| RMSE | 58.12 kHz |
| MSE | 3378 kHz² |
| MAE | 31.3 kHz |

These values reproduce those obtained previously with a non-GUI, script-based analysis of the same dataset (R² = 0.994, RMSE = 58.12 kHz, MAE = 31.304 kHz), confirming that moving the analytical core into a graphical interface preserves the original results. As expected, **sintering time and temperature** dominate the feature importance ranking.

Because the target spans several decades, these absolute metrics are dominated by the highest frequencies. Check MAPE and R² (log) as well, and compare with a model trained on log10(y) (see [Validation safeguards](#2-targets-spanning-several-orders-of-magnitude-log10-suggestion)).

### On-demand prediction

For a composite with 1000 nm MgO particles, pressed at 800 MPa and annealed in air at 400°C for 50 min, the gradient boosting model predicts a resonance frequency of **92.8 kHz**, consistent with the low-frequency regime expected at that temperature and annealing time.

Data sources: see [Example datasets](#example-datasets).

## Interface languages

The entire interface is available in seven languages, with English as the default:

🇬🇧 English 🇪🇸 Español 🇫🇷 Français 🇩🇪 Deutsch 🇨🇳 Chinese 🇯🇵 Japanese 🇰🇷 Korean

The language can be changed at any time from the interface.

## Roadmap

- [ ] Neural network models
- [ ] Classification tasks
- [ ] Validation on additional materials systems and target properties
- [ ] Numerical fatigue datasets (collaboration with the Department of Mechanical Engineering, Tokyo Denki University, Japan)
- [ ] Tribological test datasets
- [ ] Pedagogical assessment of installation and use by students

## Contributing

Issues and pull requests are welcome.

## Citation

If ArborML contributes to work you publish, please cite the software paper:

```bibtex
@article{Sadat_ArborML,
  author  = {Sadat, Tarik},
  title   = {ArborML: An Open-Source GUI with built-in validation safeguards
             for Tree-Based Machine Learning Prediction of Material Properties},
  year    = {2026},
  note    = {Software available at https://github.com/arborml/ArborML}
}
```

You can also cite the archived software: https://doi.org/10.5281/zenodo.22694720

### Related work using the ArborML analytical core

1. T. Sadat, *Prediction of Concrete Peak Load and Compressive Failure Strength Using Machine Learning*, Key Eng. Mater. **938** (2022) 235-245. https://doi.org/10.4028/p-crmx3f
2. T. Sadat, *Predicting the Average Composition of an AlFeNiTiVZr-Cr Alloy with Machine Learning and X-ray Spectroscopy*, Compounds **3** (2023) 224-232. https://doi.org/10.3390/compounds3010018
3. T. Sadat, *Machine Learning-Assisted Tensile Modulus Prediction for Flax Fiber/Shape Memory Epoxy Hygromorph Composites*, Appl. Mech. **4** (2023) 752-762. https://doi.org/10.3390/applmech4020038
4. T. Sadat, *A comparative study of machine learning approaches for predicting viscosity in Sacran/CNF solutions*, Chem. Phys. Lett. **836** (2024) 141022. https://doi.org/10.1016/j.cplett.2023.141022
5. T. Sadat, *A machine learning approach to predicting resonance frequency in soft magnetic composites*, Appl. Phys. A **132** (2026) 5. https://doi.org/10.1007/s00339-025-09175-6

## License

Distributed under the **GNU General Public License v3.0 (GPL-3.0-only)**. See [`LICENSE`](https://github.com/arborml/ArborML/blob/main/LICENSE) for details.

ArborML is academic open-source software and is not currently used in a commercial setting.

## Contact

**Tarik Sadat**
Laboratoire d'Automatique, de Mécanique et d'Informatique Industrielles et Humaines (LAMIH), UMR CNRS 8201
Université Polytechnique Hauts-de-France, Valenciennes 59313, France

[tarik.sadat@uphf.fr](mailto:tarik.sadat@uphf.fr)

---

<div align="center">
<sub>Built for experimentalists who log their results in a spreadsheet.</sub>
</div>
