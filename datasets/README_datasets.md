# Example datasets

This folder contains the four public datasets used in the ArborML paper. They are copies of openly published data, redistributed here so that the examples and figures of the paper can be reproduced. The original authors keep all rights: **if you use these files, cite the original publications listed below.**

All files are Excel workbooks with one row per sample and variable names on the first line. They can be opened directly with **Load a file**.

| File | Material system | Rows | Inputs | Target | Main safeguard illustrated |
|---|---|---|---|---|---|
| [`Bures_SMC.xlsx`](Bures_SMC.xlsx) | Fe–3 wt% MgO soft magnetic composites | 282 | 5 processing parameters | Resonance frequency (kHz) | log10 suggestion (benchmark dataset) |
| [`Gerritzen_Tensile.xlsx`](Gerritzen_Tensile.xlsx) | HCT590X steel, EN-AW 6014 T4/T6 aluminium | 187 | 6 test conditions | Ultimate tensile strength (MPa) | Replicate detection, group column, LOGO |
| [`Azadi_HCF_testing_raw_data.xlsx`](Azadi_HCF_testing_raw_data.xlsx) | AlSi12CuNiMg piston alloy | 147 | 6 test conditions | Fatigue life (cycles) | log10 suggestion |
| [`Al_Mansur_PV.xlsx`](Al_Mansur_PV.xlsx) | Aged photovoltaic modules | 160 | 4 electrical parameters | Maximum power Pm (W) | Target-leakage check |

---

## 1. `Bures_SMC.xlsx`: soft magnetic composites

Soft magnetic composites (SMCs) produced from an Fe–3 wt% MgO powder mixture by dry mixing, cold pressing and sintering. Only the five processing parameters and the resonance frequency are kept from the original dataset.

| Column | Role | Values |
|---|---|---|
| `MgO size (nm)` | input | 10, 30, 50, 60, 100, 300, 600, 1000 |
| `Pressure (MPa)` | input | 600, 800, 1000, 1250 |
| `Temperature (°C)` | input | 0 (no annealing), 350, 500, 600, 700, 800, 900 |
| `Time (min)` | input | 0 (no annealing), 15, 30, 60 |
| `Atmosphere` | input | 1 = air, 2 = no annealing, 3 = nitrogen |
| `Resonance frequency (kHz)` | **target** | 0.9 to 3300 (D ≈ 3.6 decades, median 7.8) |

- **Rows:** 282 samples, 274 distinct parameter combinations.
- **What it shows in ArborML:** benchmark against ASCENDS, Helix, Orange and WEKA. Because the target spans 3.6 decades, ArborML suggests training on log10(y).

**References**

- Milyutin V., Bures R., Faberova M., *et al.* (2024). *The first experimentally obtained data set on processing parameters and properties of soft magnetic composites* [Dataset]. Figshare. https://doi.org/10.6084/m9.figshare.25975198.v1
- Bures R., Milyutin V.A., Faberova M., Bircakova Z., Kollar P., Fuzer J. (2025). The first experimentally obtained dataset on processing parameters and properties of soft magnetic composites. *Scientific Data*, 12, 8. https://doi.org/10.1038/s41597-024-04286-w

Previous analysis of the same data with the ArborML analytical core:

- Sadat T. (2026). A machine learning approach to predicting resonance frequency in soft magnetic composites. *Applied Physics A*, 132, 5. https://doi.org/10.1007/s00339-025-09175-6

---

## 2. `Gerritzen_Tensile.xlsx`: uniaxial tensile tests on automotive sheet metals

Uniaxial tensile tests on the dual-phase steel HCT590X and the hardenable aluminium alloy EN-AW 6014 (T4 and T6), at several strain rates and temperatures. The raw curves were reduced to one row per specimen, keeping the maximum engineering stress.

| Column | Role | Values |
|---|---|---|
| `group_series` | **group column** (not an input) | 1 to 43, one level per test series |
| `material_code` | input | 1 = HCT590X, 2 = EN-AW 6014 T4, 3 = EN-AW 6014 T6 |
| `geometry_DIN50125` | input | 0 = SEP 1230, 1 = DIN 50125 (DIN 50125 for HCT590X only) |
| `thickness_mm` | input | 0.8, 1.0, 1.5 (HCT590X), 2.0 (EN-AW 6014) |
| `orientation_deg` | input | 0, 45, 90 (angle to the rolling direction) |
| `log10_strain_rate` | input | log10 of the strain rate: −3, −2.52, −2, 1, 2, 2.38, i.e. 0.001, 0.003, 0.01, 10, 100 and 240 s⁻¹ |
| `temperature_C` | input | 23, 100, 150, 200 (100 to 200 °C for HCT590X and T4 only) |
| `stress_max_MPa` | **target** | 167.5 to 676.6 (median 278.6) |

- **Rows:** 187 specimens: 66 HCT590X, 67 EN-AW 6014 T4 and 54 EN-AW 6014 T6.
- **Test series:** 43, with 3 to 5 replicates each (16, 15 and 12 series respectively).
- **What it shows in ArborML:** with a random split, replicates of the same series end up on both sides, and R² ≈ 0.999. ArborML detects the replicates (43 distinct combinations for 187 rows) and suggests `group_series` as a group column. With that column declared, the leave-one-group-out RMSE is about twice the random 5-fold CV RMSE. See [Validation safeguards](../README.md#validation-safeguards).

**References**

- Gerritzen J., Schlichter M., Goetz S., Kupfer R. (2026). Comprehensive dataset of temperature and strain-rate dependent material behavior of HCT590X and EN-AW 6014. *Data in Brief*, 69, 113245. https://doi.org/10.1016/j.dib.2026.113245
- Schlichter M., Böhnke M., Meschut G., Bobbert M., Gerritzen J., Kupfer R. (2026). *Mechanical response data of HCT590X and EN AW-6014 across temperatures and strain rates* [Dataset]. Zenodo. https://doi.org/10.5281/zenodo.21390267

---

## 3. `Azadi_HCF_testing_raw_data.xlsx`: high-cycle fatigue of a piston aluminium alloy

Stress-controlled, fully reversed rotary-bending fatigue tests on an AlSi12CuNiMg piston alloy, under various combinations of fretting, lubrication, pre-corrosion, nano-clay reinforcement and heat treatment.

| Column | Unit | Role | Values |
|---|---|---|---|
| `Sample` | – | identifier (do not use as input) | 1 to 147 |
| `Test type` | – | label (not used as input) | PF = pure fatigue, FF = fretting fatigue, CF = corrosion fatigue, CFF = corrosion-fretting fatigue |
| `Fretting force` | N | input | 0, 10, 15, 20 |
| `Lubrication` | – | input | 0 = no, 1 = yes |
| `Corrosion` | h | input | pre-corrosion time: 0, 100, 200 |
| `Nano-particles` | wt% | input | 0, 1 (nano-clay) |
| `Heat-treating` | – | input | 0 = as cast, 1 = T6 |
| `Stress` | MPa | input | 90, 120, 150, 180, 210 |
| `Lifetime` | cycles | **target** | 500 to 1.4 × 10⁶ (D ≈ 3.4 decades, median 1.24 × 10⁴) |

- **Rows:** 147 specimens, 58 distinct test conditions.
- **What it shows in ArborML:** the fatigue life spans 3.4 decades, so ArborML suggests training on log10(Lifetime). With the hyperparameters of Azadi and Matin (2024), training on log10(y) raises the cross-validated R² (log) from strongly negative values to about 0.87 and divides the MAPE by more than five.

> **File format.** The second line of the file holds the units, as in the original data. ArborML removes this line on load, because it is not numeric, and reports it as one removed row. The column names `Stress` and `Lifetime` end with a space in the file.

**References**

- Azadi M., Aghareb Parast M.S. (2022). Data analysis of high-cycle fatigue testing on piston aluminum-silicon alloys under various conditions: Wear, lubrication, corrosion, nano-particles, heat-treating, and stress. *Data in Brief*, 41, 107984. https://doi.org/10.1016/j.dib.2022.107984. The raw data are deposited on Mendeley Data; the link is given in the article.

Machine-learning analysis of the same data, used for comparison in the ArborML paper:

- Azadi M., Matin M. (2024). Interpretation of fatigue lifetime prediction by machine learning modeling in piston aluminum alloys under different manufacturing and loading conditions. *Frattura ed Integrità Strutturale*, 18(68), 357–370. https://doi.org/10.3221/IGF-ESIS.68.24

---

## 4. `Al_Mansur_PV.xlsx`: electrical data of aged photovoltaic modules

Electrical characteristics of four-year-aged photovoltaic modules, 40 modules for each of four power ratings, measured with a commercial sun simulator.

| Column | Role | Values |
|---|---|---|
| `W` | label | power rating: 10, 40, 80, 250 W |
| `PV Module No.` | identifier | 1 to 40 within each rating |
| `Open Circuit Voltage, Voc (Volt)` | input | 9.9 to 40.8 |
| `Short Circuit Current, Isc (Amp)` | input | 1.25 to 7.86 |
| `Maximum Power Voltage, Vmp (Volt)` | input (leaky) | 8.0 to 34.4 |
| `Maximum Power Current, Imp (Amp)` | input (leaky) | 1.15 to 7.34 |
| `Maximum Power, Pm (Watt)` | **target** | 9.2 to 247.7 (median 56.4) |
| `Fill Factor (FF)` | not used | see note below |

- **Rows:** 160 modules.
- **What it shows in ArborML:** the maximum power is, by definition, Pm = Vmp × Imp. If Vmp and Imp are selected as inputs, the target is computed from them and the model is useless. The leakage check flags the product Vmp × Imp (|r| ≈ 0.99999) before training. With Voc and Isc only, the check also reports Pm ≈ Voc × Isc (|r| ≈ 0.9996): this relation is physical (Pm = FF·Voc·Isc with a nearly constant fill factor), which illustrates the false positives discussed in the paper.

> **Note on `Fill Factor (FF)`.** As in the source data, this column is given as a fraction (0.67 to 0.79) for the 10 W modules and as a percentage (69 to 81) for the 40, 80 and 250 W modules. It is not used in the examples. Multiply the 10 W values by 100 before using it.

**References**

- Al Mansur A., Amin M.R., Islam M.I., Shihavuddin A.S.M. (2023). Electrical data of 10W, 40W, 80W, and 250W photovoltaic modules under the aging condition: Tested by a Solar Manufacturer Company in Bangladesh. *Data in Brief*, 47, 108989. https://doi.org/10.1016/j.dib.2023.108989. The raw data are deposited on Harvard Dataverse; the link is given in the article.

---

## How to cite

If you use one of these datasets, cite the original publications above. If you use them together with ArborML, cite the ArborML paper as well; see [Citation](../README.md#citation).
