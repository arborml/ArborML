"""
ArborML 2.0.2
Works on macOS, Windows & Linux 
GPL-3.0 license
https://github.com/arborml/arborml
Copyright (C) 2026 Tarik Sadat (tarik.sadat@uphf.fr)
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from io import BytesIO
import tkinter as tk
from tkinter import filedialog, messagebox
from tkinter import font as tkfont

import customtkinter as ctk
import numpy as np
import pandas as pd

import math

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import joblib
import textwrap

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (GroupShuffleSplit, KFold,
                                     cross_validate, train_test_split)
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

XGB_IMPORT_ERROR: str | None = None
try:
    from xgboost import XGBRegressor
    XGB_AVAILABLE = True
except Exception as _xgb_exc:
    # Not only ImportError: on macOS, when the OpenMP runtime is missing,
    # importing xgboost raises xgboost.core.XGBoostError ("libomp.dylib
    # could not be loaded"), which used to crash ArborML at start-up.
    # The application now starts without the XGBoost model instead.
    XGB_AVAILABLE = False
    if not isinstance(_xgb_exc, ImportError):
        XGB_IMPORT_ERROR = str(_xgb_exc).strip().splitlines()[0] \
            if str(_xgb_exc).strip() else type(_xgb_exc).__name__

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False

from PIL import Image, ImageDraw
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.cidfonts import UnicodeCIDFont
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import Table, TableStyle

try:
    from arborml import __version__
except ImportError:
    # Run as a standalone script (python app.py) outside the installed
    # package: fall back to the installed distribution's metadata, then to
    # the version written in this file's header.
    try:
        from importlib.metadata import version as _dist_version
        __version__ = _dist_version("arborml")
    except Exception:
        __version__ = "2.0.2"

APP_NAME = "ArborML"
APP_VERSION = __version__
ACCENT = "#2E7D5B"
ACCENT_HOVER = "#256B4C"
CONFIG_PATH = os.path.join(os.path.expanduser("~"), ".arborml_config.json")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")

logger = logging.getLogger(APP_NAME)


def asset(*parts: str) -> str:
    path = os.path.join(ASSETS_DIR, *parts)
    if not os.path.exists(path):
        fallback = os.path.join(BASE_DIR, *parts)
        if os.path.exists(fallback):
            return fallback
    return path


IS_WINDOWS = sys.platform.startswith("win")
IS_MACOS = sys.platform == "darwin"
IS_LINUX = sys.platform.startswith("linux")

ICON_STYLE = "auto"

ICON_SPECS: dict[str, tuple[str, str, str]] = {
    "load":    ("\U0001F4C2", "\u25A4", "[+]"),
    "save":    ("\U0001F4BE", "\u21E7", "->"),
    "import":  ("\U0001F4E5", "\u21E9", "<-"),
    "hist":    ("\U0001F4CA", "\u25A5", "|||"),
    "heat":    ("\U0001F525", "\u25A6", "##"),
    "tree":    ("\U0001F332", "\u2756", "*"),
    "linear":  ("\U0001F4C8", "\u2197", "/"),
    "predict": ("\U0001F3AF", "\u25CE", "()"),
    "export":  ("\U0001F4E4", "\u21E7", "->"),
    "report":  ("\U0001F4C4", "\u25A4", "="),
    "lang":    ("\U0001F310", "\u2295", "@"),
    "sun":     ("\u2600",     "\u2600", "O"),
    "moon":    ("\U0001F319", "\u263E", "C"),
    "ok":      ("\u2714",     "\u2714", "OK"),
    "warn":    ("\u26A0",     "\u26A0", "!"),
}


def _tk_patchlevel(root) -> tuple[int, int, int]:
    try:
        parts = str(root.tk.call("info", "patchlevel")).split(".")
    except Exception:
        return (0, 0, 0)
    out = []
    for part in parts[:3]:
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    while len(out) < 3:
        out.append(0)
    return tuple(out)


class _GlyphProbe:
    def __init__(self, root):
        self.font = None
        self.missing = None
        try:
            self.font = tkfont.Font(root=root, font="TkDefaultFont")
            w1 = self.font.measure("\uFFFF")
            w2 = self.font.measure("\uE0FF")
            if w1 == w2 and w1 > 0:
                self.missing = w1
        except Exception:
            self.font = None

    def ok(self, ch: str) -> bool:
        if not ch:
            return False
        if self.font is None:
            return max(ord(c) for c in ch) <= 0xFFFF
        try:
            width = self.font.measure(ch)
        except tk.TclError:
            return False
        if width <= 0:
            return False
        return self.missing is None or width != self.missing


class IconTheme:
    def __init__(self) -> None:
        self.mode = "text"
        self.astral_ok = False
        self._icons = {name: spec[2] for name, spec in ICON_SPECS.items()}

    def configure(self, root, preferred: str = "auto") -> None:
        version = _tk_patchlevel(root)
        probe = _GlyphProbe(root)
        self.astral_ok = version >= (8, 6, 10) and probe.ok("\U0001F332")

        families = set()
        try:
            families = {f.lower() for f in tkfont.families(root)}
        except Exception:
            pass

        mode = preferred if preferred in ("emoji", "symbols", "text") \
            else self._auto_mode(version, families)
        self.mode = mode

        icons = {}
        for name, (emoji, symbol, plain) in ICON_SPECS.items():
            chosen = plain
            if mode == "emoji" and self.astral_ok and probe.ok(emoji):
                chosen = emoji
            elif mode in ("emoji", "symbols") and probe.ok(symbol):
                chosen = symbol
            icons[name] = chosen
        self._icons = icons
        logger.debug("Icones : mode=%s, Tk=%s, hors-BMP=%s",
                     mode, version, self.astral_ok)

    def _auto_mode(self, version, families) -> str:
        if not self.astral_ok:
            return "symbols"
        if IS_MACOS:
            return "emoji"
        if IS_WINDOWS and version >= (8, 6, 12) and "segoe ui emoji" in families:
            return "emoji"
        return "symbols"

    def __call__(self, name: str) -> str:
        return self._icons.get(name, "")

    def label(self, name: str, text: str) -> str:
        icon = self(name)
        return f"{icon}  {text}" if icon else text


ICONS = IconTheme()


def tk_safe(text: str) -> str:
    if not text or ICONS.astral_ok:
        return text
    return "".join(c if ord(c) <= 0xFFFF else "\uFFFD" for c in text)


LOGO_LEAF = ACCENT
LOGO_TRUNK = "#6B4A2F"
_RESAMPLE = getattr(getattr(Image, "Resampling", Image), "LANCZOS",
                    Image.BICUBIC)


def render_logo(size: int = 256) -> Image.Image:
    side = max(int(size), 16)
    ss = 4
    px = side * ss
    img = Image.new("RGBA", (px, px), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    u = px / 64.0
    draw.rectangle([28 * u, 42 * u, 36 * u, 60 * u], fill=LOGO_TRUNK)
    for top, half, base in ((3, 14, 26), (13, 21, 41), (24, 27, 55)):
        draw.polygon([(32 * u, top * u),
                      ((32 - half) * u, base * u),
                      ((32 + half) * u, base * u)], fill=LOGO_LEAF)
    return img.resize((side, side), _RESAMPLE)


def app_logo_ctk(size: tuple[int, int] = (30, 30)):
    try:
        source = render_logo(max(size) * 8)
        return ctk.CTkImage(light_image=source, dark_image=source, size=size)
    except Exception as exc:
        logger.debug("Logo indisponible : %s", exc)
        return None


def set_window_icon(win) -> None:
    try:
        png = os.path.join(tempfile.gettempdir(), "arborml_icon.png")
        render_logo(256).save(png)
        photo = tk.PhotoImage(master=win, file=png)
        win.iconphoto(True, photo)
        win._app_icon = photo
    except Exception as exc:
        logger.debug("iconphoto indisponible : %s", exc)
    if IS_WINDOWS:
        try:
            ico = os.path.join(tempfile.gettempdir(), "arborml_icon.ico")
            render_logo(256).save(ico, sizes=[(16, 16), (32, 32), (48, 48),
                                              (64, 64), (128, 128), (256, 256)])
            win.iconbitmap(default=ico)
        except Exception as exc:
            logger.debug("iconbitmap indisponible : %s", exc)


def windows_taskbar_identity() -> None:
    if not IS_WINDOWS:
        return
    try:
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            f"{APP_NAME}.{APP_NAME}.{APP_VERSION}")
    except Exception as exc:
        logger.debug("AppUserModelID indisponible : %s", exc)


MONO_CANDIDATES = ("Menlo", "SF Mono", "Consolas", "Cascadia Mono",
                   "DejaVu Sans Mono", "Liberation Mono", "Ubuntu Mono",
                   "Courier New", "Courier")

UI_FONT_CANDIDATES = {
    "zh": ["Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC",
           "Hiragino Sans GB", "Noto Sans CJK SC", "Source Han Sans SC",
           "WenQuanYi Micro Hei", "SimHei"],
    "ja": ["Yu Gothic UI", "Meiryo UI", "Hiragino Sans",
           "Hiragino Kaku Gothic Pro", "Noto Sans CJK JP",
           "Source Han Sans JP", "TakaoPGothic", "IPAPGothic"],
    "ko": ["Malgun Gothic", "Apple SD Gothic Neo", "AppleGothic",
           "Noto Sans CJK KR", "Source Han Sans KR", "NanumGothic"],
}
_DEFAULT_UI_FAMILY: str | None = None


def _available_families(root) -> dict[str, str]:
    try:
        return {f.lower(): f for f in tkfont.families(root)}
    except Exception:
        return {}


def mono_font(root, size: int = 12) -> tuple[str, int]:
    families = _available_families(root)
    for candidate in MONO_CANDIDATES:
        if candidate.lower() in families:
            return (families[candidate.lower()], size)
    try:
        return (tkfont.nametofont("TkFixedFont").actual("family"), size)
    except Exception:
        return ("Courier", size)


def _ctk_font_nodes() -> list[dict]:
    node = ctk.ThemeManager.theme.get("CTkFont")
    if not isinstance(node, dict):
        return []
    if "family" in node:
        return [node]
    return [v for v in node.values() if isinstance(v, dict) and "family" in v]


def apply_ui_font(root) -> None:
    global _DEFAULT_UI_FAMILY
    nodes = _ctk_font_nodes()
    if not nodes:
        return
    if _DEFAULT_UI_FAMILY is None:
        _DEFAULT_UI_FAMILY = nodes[0].get("family")
    family = _DEFAULT_UI_FAMILY
    candidates = UI_FONT_CANDIDATES.get(CURRENT_LANG)
    if candidates:
        families = _available_families(root)
        for candidate in candidates:
            if candidate.lower() in families:
                family = families[candidate.lower()]
                break
    for node in nodes:
        node["family"] = family


LANGUAGES = {
    "en": "English",
    "es": "Espa\u00f1ol",
    "fr": "Fran\u00e7ais",
    "de": "Deutsch",
    "zh": "\u4e2d\u6587",
    "ja": "\u65e5\u672c\u8a9e",
    "ko": "\ud55c\uad6d\uc5b4",
}
DEFAULT_LANG = "en"
CURRENT_LANG = DEFAULT_LANG

TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "error": "Error", "success": "Success", "auto": "auto",
        "language": "Language", "theme": "Theme",
        "sec_data": "DATA", "sec_explore": "EXPLORE", "sec_model": "MODELING",
        "load_file": "Load a file", "export_json": "Export to JSON",
        "import_json": "Import JSON", "histograms": "Histograms",
        "heatmap": "Correlation heatmap", "simulate": "Simulate results",
        "export_model": "Export model", "import_model": "Import model",
        "pdf_report": "PDF report",
        "status_none": "No data loaded. Start with \u201cLoad a file\u201d.",
        "status_loaded": "{file} \u2014 {rows} rows, {cols} columns",
        "last_model": "last model: {name}",
        "rows_hidden": "\u2026 ({n} rows hidden)",
        "rename_cols": "Rename columns:", "new_name": "new name",
        "apply_names": "Apply names",
        "dup_names": "Two columns cannot have the same name.",
        "sep_title": "Separator",
        "sep_msg": "File separator (e.g. ; , tab) \u2014 leave empty for "
                   "auto-detection:",
        "bad_format": "Unsupported format: {ext}",
        "no_numeric": "No usable numeric data found.",
        "too_many_cols": "Too many columns detected ({n}). This usually "
                         "means the file separator was not recognised. "
                         "Try loading again and specifying the separator.",
        "data_cleaned": "{r} row(s) and {c} column(s) removed on load "
                        "(missing or non-numeric values)",
        "load_err": "Loading error",
        "data_saved": "Data saved:\n{path}",
        "hyperparams": "Hyperparameters", "options": "Analysis options",
        "cv_check": "Cross-validation (5 folds)", "shap_check": "SHAP analysis",
        "shap_missing": "SHAP analysis (shap module not installed)",
        "x_vars": "Input variables (X)", "y_vars": "Output variables (y)",
        "need_xy": "Select at least one X column and one y column.",
        "xy_overlap": "The same column cannot be both X and y.",
        "p_group_col": "Group column (leakage-safe split)",
        "group_none": "(none)",
        "group_overlap": "The group column cannot also be used as X or y.",
        "bad_params": "Invalid parameters", "train_err": "Training error",
        "train_done": "Training complete",
        "cv_line": "Cross-validation (5 folds)",
        "results": "Results \u2014 {name}",
        "train": "Train the model", "close": "Close",
        "sim_title": "Simulation ({name})", "in_values": "Input values",
        "out_values": "Predicted values", "predict": "Predict",
        "all_numeric": "All inputs must be numeric.",
        "model_saved": "Model exported:\n{path}",
        "model_loaded_title": "Model imported",
        "model_loaded_msg": "Inputs: {x}\nOutputs: {y}\n\n"
                            "You can now run \u201cSimulate results\u201d.",
        "bad_model": "Invalid model file:\n{err}",
        "report_saved": "Report generated:\n{path}",
        "report_err": "Could not generate the PDF:\n{err}",
        "tab_chart": "Chart {i}", "tab_dist": "Distributions",
        "tab_heat": "Heatmap", "tab_imp": "Importances", "tab_y": "y: {t}",
        "real": "(actual)", "predicted": "(predicted)",
        "ideal_line": "Ideal line", "count": "Count",
        "corr_title": "Correlation matrix (Pearson)",
        "imp_title": "Feature importance", "imp_axis": "Importance",
        "shap_title": "SHAP analysis \u2014 {t}",
        "pdf_summary": "Data summary", "pdf_source": "Source file: {file}",
        "pdf_dims": "{r} rows \u00d7 {c} columns",
        "pdf_variable": "Variable", "pdf_min": "Min", "pdf_max": "Max",
        "pdf_mean": "Mean", "pdf_std": "Std dev",
        "pdf_corr": "Correlations", "pdf_model": "Model: {name}",
        "pdf_hparam": "Hyperparameter", "pdf_value": "Value",
        "pdf_none": "None", "pdf_inputs": "Inputs (X)",
        "pdf_outputs": "Outputs (y)", "pdf_target": "Target",
        "pdf_pred_page": "Predictions vs actual values",
        "ft_all": "All formats", "ft_text": "Text",
        "ft_model": "ArborML model", "ft_allfiles": "All files",
        "p_test_size": "Test size", "p_random_state": "Random seed",
        "p_max_depth": "Max depth", "p_min_split": "Min samples split",
        "p_min_leaf": "Min samples leaf", "p_n_estimators": "Number of trees",
        "p_max_features": "Max features (0\u20131)",
        "p_bootstrap": "Bootstrap (yes/no)",
        "p_learning_rate": "Learning rate", "p_subsample": "Subsample",
        "p_fit_intercept": "Fit intercept (yes/no)",
        "p_positive": "Positive coefficients (yes/no)",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u201c{label}\u201d: invalid value ({raw}).",
        "val_min": "\u201c{label}\u201d must be \u2265 {v}.",
        "val_max": "\u201c{label}\u201d must be \u2264 {v}.",
        "pdf_sims": "Simulations run", "pdf_sim_n": "#",
        "pdf_sim_time": "Time",
        "pdf_sim_ask": "Include the {n} simulation(s) run in this session "
                       "in the report?",
        "sim_count": "{n} simulation(s) recorded",
        "sim_clear": "Clear the simulation history",
        "sim_cleared": "Simulation history cleared.",
        "prog_read": "Reading the file",
        "prog_clean": "Filtering numeric data",
        "prog_display": "Updating the display",
        "prog_write": "Writing the file",
        "prog_prepare": "Preparing the data",
        "prog_fit": "Fitting the model",
        "prog_figure": "Chart: {t}",
        "prog_figures": "Building the charts",
        "prog_importance": "Feature importance",
        "prog_cv": "Cross-validation",
        "prog_shap": "SHAP: {t}",
        "prog_compute": "Computing",
        "prog_pdf_data": "Data pages",
        "prog_pdf_model": "Model pages",
        "prog_pdf_sim": "Simulation pages",
        "prog_pdf_save": "Finalizing the PDF",
        "prog_save_model": "Saving the model",
        "prog_load_model": "Loading the model",
        "prog_done": "Done",
        "encoding_title": "Non-numeric columns",
        "encoding_intro": "Choose how non-numeric columns should be "
                          "handled before training. Numeric columns are "
                          "left untouched.",
        "encoding_auto": "Auto",
        "encoding_auto_desc": "Ordinal for low-cardinality columns, "
                              "one-hot for the others.",
        "encoding_ordinal": "Ordinal",
        "encoding_ordinal_desc": "Each category becomes an integer "
                                 "(0, 1, 2\u2026). Fast, suited to "
                                 "tree-based models.",
        "encoding_onehot": "One-hot",
        "encoding_onehot_desc": "One binary column per category. Best "
                                "for linear models; increases the number "
                                "of features.",
        "encoding_native": "Native",
        "encoding_native_desc": "Keep the category dtype. Used natively "
                                "by XGBoost; other models fall back to "
                                "ordinal.",
        "ok": "OK",
    },
    "es": {
        "error": "Error", "success": "\u00c9xito", "auto": "auto",
        "language": "Idioma", "theme": "Tema",
        "sec_data": "DATOS", "sec_explore": "EXPLORACI\u00d3N",
        "sec_model": "MODELIZACI\u00d3N",
        "load_file": "Cargar un archivo", "export_json": "Exportar a JSON",
        "import_json": "Importar JSON", "histograms": "Histogramas",
        "heatmap": "Mapa de correlaciones",
        "simulate": "Simular resultados",
        "export_model": "Exportar el modelo",
        "import_model": "Importar un modelo",
        "pdf_report": "Informe PDF",
        "status_none": "Ning\u00fan dato cargado. Empiece por "
                       "\u00abCargar un archivo\u00bb.",
        "status_loaded": "{file} \u2014 {rows} filas, {cols} columnas",
        "last_model": "\u00faltimo modelo: {name}",
        "rows_hidden": "\u2026 ({n} filas ocultas)",
        "rename_cols": "Renombrar columnas:", "new_name": "nuevo nombre",
        "apply_names": "Aplicar nombres",
        "dup_names": "Dos columnas no pueden tener el mismo nombre.",
        "sep_title": "Separador",
        "sep_msg": "Separador del archivo (ej. ; , tab) \u2014 dejar vac\u00edo "
                   "para detecci\u00f3n autom\u00e1tica:",
        "bad_format": "Formato no compatible: {ext}",
        "no_numeric": "No se encontraron datos num\u00e9ricos utilizables.",
        "too_many_cols": "Demasiadas columnas detectadas ({n}). Esto suele "
                         "indicar que el separador no se reconoci\u00f3. "
                         "Vuelva a cargar indicando el separador.",
        "data_cleaned": "{r} fila(s) y {c} columna(s) eliminadas al "
                        "cargar (valores ausentes o no num\u00e9ricos)",
        "load_err": "Error de carga",
        "data_saved": "Datos guardados:\n{path}",
        "hyperparams": "Hiperpar\u00e1metros", "options": "Opciones de an\u00e1lisis",
        "cv_check": "Validaci\u00f3n cruzada (5 pliegues)",
        "shap_check": "An\u00e1lisis SHAP",
        "shap_missing": "An\u00e1lisis SHAP (m\u00f3dulo shap no instalado)",
        "x_vars": "Variables de entrada (X)",
        "y_vars": "Variables de salida (y)",
        "need_xy": "Seleccione al menos una columna X y una columna y.",
        "xy_overlap": "Una misma columna no puede ser X e y a la vez.",
        "bad_params": "Par\u00e1metros no v\u00e1lidos",
        "train_err": "Error de entrenamiento",
        "train_done": "Entrenamiento terminado",
        "cv_line": "Validaci\u00f3n cruzada (5 pliegues)",
        "results": "Resultados \u2014 {name}",
        "train": "Entrenar el modelo", "close": "Cerrar",
        "sim_title": "Simulaci\u00f3n ({name})", "in_values": "Valores de entrada",
        "out_values": "Valores predichos", "predict": "Predecir",
        "all_numeric": "Todas las entradas deben ser num\u00e9ricas.",
        "model_saved": "Modelo exportado:\n{path}",
        "model_loaded_title": "Modelo importado",
        "model_loaded_msg": "Entradas: {x}\nSalidas: {y}\n\n"
                            "Puede lanzar \u00abSimular resultados\u00bb.",
        "bad_model": "Archivo de modelo no v\u00e1lido:\n{err}",
        "report_saved": "Informe generado:\n{path}",
        "report_err": "No se pudo generar el PDF:\n{err}",
        "tab_chart": "Gr\u00e1fico {i}", "tab_dist": "Distribuciones",
        "tab_heat": "Mapa de calor", "tab_imp": "Importancias",
        "tab_y": "y: {t}",
        "real": "(real)", "predicted": "(predicho)",
        "ideal_line": "L\u00ednea ideal", "count": "Frecuencia",
        "corr_title": "Matriz de correlaci\u00f3n (Pearson)",
        "imp_title": "Importancia de las variables", "imp_axis": "Importancia",
        "shap_title": "An\u00e1lisis SHAP \u2014 {t}",
        "pdf_summary": "S\u00edntesis de los datos",
        "pdf_source": "Archivo fuente: {file}",
        "pdf_dims": "{r} filas \u00d7 {c} columnas",
        "pdf_variable": "Variable", "pdf_min": "M\u00edn", "pdf_max": "M\u00e1x",
        "pdf_mean": "Media", "pdf_std": "Desv. t\u00edpica",
        "pdf_corr": "Correlaciones", "pdf_model": "Modelo: {name}",
        "pdf_hparam": "Hiperpar\u00e1metro", "pdf_value": "Valor",
        "pdf_none": "Ninguno", "pdf_inputs": "Entradas (X)",
        "pdf_outputs": "Salidas (y)", "pdf_target": "Objetivo",
        "pdf_pred_page": "Predicciones vs valores reales",
        "ft_all": "Todos los formatos", "ft_text": "Texto",
        "ft_model": "Modelo ArborML", "ft_allfiles": "Todos los archivos",
        "p_test_size": "Tama\u00f1o del test", "p_random_state": "Semilla aleatoria",
        "p_max_depth": "Profundidad m\u00e1x",
        "p_min_split": "M\u00edn. muestras split",
        "p_min_leaf": "M\u00edn. muestras hoja",
        "p_n_estimators": "N\u00famero de \u00e1rboles",
        "p_max_features": "M\u00e1x. features (0\u20131)",
        "p_bootstrap": "Bootstrap (s\u00ed/no)",
        "p_learning_rate": "Tasa de aprendizaje", "p_subsample": "Submuestreo",
        "p_fit_intercept": "Ajustar intercepto (s\u00ed/no)",
        "p_positive": "Coeficientes positivos (s\u00ed/no)",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alfa (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u00ab{label}\u00bb: valor no v\u00e1lido ({raw}).",
        "val_min": "\u00ab{label}\u00bb debe ser \u2265 {v}.",
        "val_max": "\u00ab{label}\u00bb debe ser \u2264 {v}.",
        "pdf_sims": "Simulaciones realizadas", "pdf_sim_n": "N.\u00ba",
        "pdf_sim_time": "Hora",
        "pdf_sim_ask": "\u00bfIncluir en el informe las {n} simulaci\u00f3n(es) "
                       "de esta sesi\u00f3n?",
        "sim_count": "{n} simulaci\u00f3n(es) registrada(s)",
        "sim_clear": "Borrar el historial de simulaciones",
        "sim_cleared": "Historial de simulaciones borrado.",
        "prog_read": "Lectura del archivo",
        "prog_clean": "Filtrado de datos num\u00e9ricos",
        "prog_display": "Actualizaci\u00f3n de la vista",
        "prog_write": "Escritura del archivo",
        "prog_prepare": "Preparaci\u00f3n de los datos",
        "prog_fit": "Ajuste del modelo",
        "prog_figure": "Gr\u00e1fico: {t}",
        "prog_figures": "Creaci\u00f3n de los gr\u00e1ficos",
        "prog_importance": "Importancia de las variables",
        "prog_cv": "Validaci\u00f3n cruzada",
        "prog_shap": "SHAP: {t}",
        "prog_compute": "Calculando",
        "prog_pdf_data": "P\u00e1ginas de datos",
        "prog_pdf_model": "P\u00e1ginas del modelo",
        "prog_pdf_sim": "P\u00e1ginas de simulaciones",
        "prog_pdf_save": "Finalizaci\u00f3n del PDF",
        "prog_save_model": "Guardando el modelo",
        "prog_load_model": "Cargando el modelo",
        "prog_done": "Terminado",
        "encoding_title": "Columnas no num\u00e9ricas",
        "encoding_intro": "Elija c\u00f3mo tratar las columnas no num\u00e9ricas "
                          "antes del entrenamiento. Las columnas num\u00e9ricas "
                          "no se modifican.",
        "encoding_auto": "Auto",
        "encoding_auto_desc": "Ordinal para columnas de baja cardinalidad, "
                              "one-hot para las dem\u00e1s.",
        "encoding_ordinal": "Ordinal",
        "encoding_ordinal_desc": "Cada categor\u00eda se convierte en un entero "
                                 "(0, 1, 2\u2026). R\u00e1pido, ideal para "
                                 "modelos de \u00e1rboles.",
        "encoding_onehot": "One-hot",
        "encoding_onehot_desc": "Una columna binaria por categor\u00eda. "
                                "Ideal para modelos lineales; aumenta el "
                                "n\u00famero de variables.",
        "encoding_native": "Native",
        "encoding_native_desc": "Conserva el tipo categor\u00eda. Usado "
                                "nativamente por XGBoost; los dem\u00e1s "
                                "modelos vuelven a ordinal.",
        "ok": "OK",
    },
    "fr": {
        "error": "Erreur", "success": "Succ\u00e8s", "auto": "auto",
        "language": "Langue", "theme": "Th\u00e8me",
        "sec_data": "DONN\u00c9ES", "sec_explore": "EXPLORATION",
        "sec_model": "MOD\u00c9LISATION",
        "load_file": "Charger un fichier", "export_json": "Exporter en JSON",
        "import_json": "Importer un JSON", "histograms": "Histogrammes",
        "heatmap": "Heatmap corr\u00e9lations",
        "simulate": "Simuler des r\u00e9sultats",
        "export_model": "Exporter le mod\u00e8le",
        "import_model": "Importer un mod\u00e8le",
        "pdf_report": "Rapport PDF",
        "status_none": "Aucune donn\u00e9e charg\u00e9e. Commencez par "
                       "\u00ab Charger un fichier \u00bb.",
        "status_loaded": "{file} \u2014 {rows} lignes, {cols} colonnes",
        "last_model": "dernier mod\u00e8le : {name}",
        "rows_hidden": "\u2026 ({n} lignes masqu\u00e9es)",
        "rename_cols": "Renommer les colonnes :", "new_name": "nouveau nom",
        "apply_names": "Appliquer les noms",
        "dup_names": "Deux colonnes ne peuvent pas porter le m\u00eame nom.",
        "sep_title": "S\u00e9parateur",
        "sep_msg": "S\u00e9parateur du fichier (ex. ; , tab) \u2014 laissez "
                   "vide pour d\u00e9tection automatique :",
        "bad_format": "Format non pris en charge : {ext}",
        "no_numeric": "Aucune donn\u00e9e num\u00e9rique exploitable trouv\u00e9e.",
        "too_many_cols": "Trop de colonnes d\u00e9tect\u00e9es ({n}). Cela "
                         "signifie g\u00e9n\u00e9ralement que le s\u00e9parateur "
                         "n'a pas \u00e9t\u00e9 reconnu. Rechargez le fichier "
                         "en pr\u00e9cisant le s\u00e9parateur.",
        "data_cleaned": "{r} ligne(s) et {c} colonne(s) \u00e9cart\u00e9e(s) au "
                        "chargement (valeurs manquantes ou non "
                        "num\u00e9riques)",
        "load_err": "Erreur de chargement",
        "data_saved": "Donn\u00e9es enregistr\u00e9es :\n{path}",
        "hyperparams": "Hyperparam\u00e8tres", "options": "Options d'analyse",
        "cv_check": "Validation crois\u00e9e (5 folds)",
        "shap_check": "Analyse SHAP",
        "shap_missing": "Analyse SHAP (module shap non install\u00e9)",
        "x_vars": "Variables d'entr\u00e9e (X)",
        "y_vars": "Variables de sortie (y)",
        "need_xy": "S\u00e9lectionnez au moins une colonne X et une colonne y.",
        "xy_overlap": "Une m\u00eame colonne ne peut pas \u00eatre \u00e0 la fois X et y.",
        "p_group_col": "Colonne de groupe (split sans fuite)",
        "group_none": "(aucune)",
        "group_overlap": "La colonne de groupe ne peut pas aussi \u00eatre X ou y.",
        "bad_params": "Param\u00e8tres invalides",
        "train_err": "Erreur d'entra\u00eenement",
        "train_done": "Entra\u00eenement termin\u00e9",
        "cv_line": "Validation crois\u00e9e (5 folds)",
        "results": "R\u00e9sultats \u2014 {name}",
        "train": "Entra\u00eener le mod\u00e8le", "close": "Fermer",
        "sim_title": "Simulation ({name})", "in_values": "Valeurs d'entr\u00e9e",
        "out_values": "Valeurs pr\u00e9dites", "predict": "Pr\u00e9dire",
        "all_numeric": "Toutes les entr\u00e9es doivent \u00eatre num\u00e9riques.",
        "model_saved": "Mod\u00e8le export\u00e9 :\n{path}",
        "model_loaded_title": "Mod\u00e8le import\u00e9",
        "model_loaded_msg": "Entr\u00e9es : {x}\nSorties : {y}\n\n"
                            "Vous pouvez lancer \u00ab Simuler des r\u00e9sultats \u00bb.",
        "bad_model": "Fichier de mod\u00e8le invalide :\n{err}",
        "report_saved": "Rapport g\u00e9n\u00e9r\u00e9 :\n{path}",
        "report_err": "G\u00e9n\u00e9ration du PDF impossible :\n{err}",
        "tab_chart": "Graphique {i}", "tab_dist": "Distributions",
        "tab_heat": "Heatmap", "tab_imp": "Importances", "tab_y": "y : {t}",
        "real": "(r\u00e9el)", "predicted": "(pr\u00e9dit)",
        "ideal_line": "Droite id\u00e9ale", "count": "Effectif",
        "corr_title": "Matrice de corr\u00e9lation (Pearson)",
        "imp_title": "Importance des variables", "imp_axis": "Importance",
        "shap_title": "Analyse SHAP \u2014 {t}",
        "pdf_summary": "Synth\u00e8se des donn\u00e9es",
        "pdf_source": "Fichier source : {file}",
        "pdf_dims": "{r} lignes \u00d7 {c} colonnes",
        "pdf_variable": "Variable", "pdf_min": "Min", "pdf_max": "Max",
        "pdf_mean": "Moyenne", "pdf_std": "\u00c9cart-type",
        "pdf_corr": "Corr\u00e9lations", "pdf_model": "Mod\u00e8le : {name}",
        "pdf_hparam": "Hyperparam\u00e8tre", "pdf_value": "Valeur",
        "pdf_none": "Aucune", "pdf_inputs": "Entr\u00e9es (X)",
        "pdf_outputs": "Sorties (y)", "pdf_target": "Cible",
        "pdf_pred_page": "Pr\u00e9dictions vs valeurs r\u00e9elles",
        "ft_all": "Tous les formats", "ft_text": "Texte",
        "ft_model": "Mod\u00e8le ArborML", "ft_allfiles": "Tous les fichiers",
        "p_test_size": "Taille du test", "p_random_state": "Random state",
        "p_max_depth": "Profondeur max",
        "p_min_split": "Min samples split",
        "p_min_leaf": "Min samples leaf",
        "p_n_estimators": "Nombre d'arbres",
        "p_max_features": "Max features (0\u20131)",
        "p_bootstrap": "Bootstrap (oui/non)",
        "p_learning_rate": "Learning rate", "p_subsample": "Subsample",
        "p_fit_intercept": "Ordonn\u00e9e \u00e0 l'origine (oui/non)",
        "p_positive": "Coefficients positifs (oui/non)",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u00ab {label} \u00bb : valeur invalide ({raw}).",
        "val_min": "\u00ab {label} \u00bb doit \u00eatre \u2265 {v}.",
        "val_max": "\u00ab {label} \u00bb doit \u00eatre \u2264 {v}.",
        "pdf_sims": "Simulations r\u00e9alis\u00e9es", "pdf_sim_n": "N\u00b0",
        "pdf_sim_time": "Heure",
        "pdf_sim_ask": "Inclure dans le rapport les {n} simulation(s) "
                       "r\u00e9alis\u00e9e(s) pendant la session ?",
        "sim_count": "{n} simulation(s) enregistr\u00e9e(s)",
        "sim_clear": "Vider l'historique des simulations",
        "sim_cleared": "Historique des simulations vid\u00e9.",
        "prog_read": "Lecture du fichier",
        "prog_clean": "Filtrage des donn\u00e9es num\u00e9riques",
        "prog_display": "Mise \u00e0 jour de l'affichage",
        "prog_write": "\u00c9criture du fichier",
        "prog_prepare": "Pr\u00e9paration des donn\u00e9es",
        "prog_fit": "Ajustement du mod\u00e8le",
        "prog_figure": "Graphique : {t}",
        "prog_figures": "Construction des graphiques",
        "prog_importance": "Importance des variables",
        "prog_cv": "Validation crois\u00e9e",
        "prog_shap": "SHAP : {t}",
        "prog_compute": "Calcul en cours",
        "prog_pdf_data": "Pages de donn\u00e9es",
        "prog_pdf_model": "Pages du mod\u00e8le",
        "prog_pdf_sim": "Pages de simulations",
        "prog_pdf_save": "Finalisation du PDF",
        "prog_save_model": "Enregistrement du mod\u00e8le",
        "prog_load_model": "Chargement du mod\u00e8le",
        "prog_done": "Termin\u00e9",
        "encoding_title": "Colonnes non num\u00e9riques",
        "encoding_intro": "Choisissez comment traiter les colonnes non "
                          "num\u00e9riques avant l'entra\u00eenement. Les "
                          "colonnes num\u00e9riques ne sont pas modifi\u00e9es.",
        "encoding_auto": "Auto",
        "encoding_auto_desc": "Ordinal pour les colonnes \u00e0 faible "
                              "cardinalit\u00e9, one-hot sinon.",
        "encoding_ordinal": "Ordinal",
        "encoding_ordinal_desc": "Chaque cat\u00e9gorie devient un entier "
                                 "(0, 1, 2\u2026). Rapide, adapt\u00e9 aux "
                                 "mod\u00e8les d'arbres.",
        "encoding_onehot": "One-hot",
        "encoding_onehot_desc": "Une colonne binaire par cat\u00e9gorie. "
                                "Id\u00e9al pour les mod\u00e8les lin\u00e9aires ; "
                                "augmente le nombre de variables.",
        "encoding_native": "Native",
        "encoding_native_desc": "Conserve le type cat\u00e9gorie. Utilis\u00e9 "
                                "nativement par XGBoost ; les autres "
                                "mod\u00e8les reviennent \u00e0 l'ordinal.",
        "ok": "OK",
    },
    "de": {
        "error": "Fehler", "success": "Erfolg", "auto": "auto",
        "language": "Sprache", "theme": "Design",
        "sec_data": "DATEN", "sec_explore": "ERKUNDUNG",
        "sec_model": "MODELLIERUNG",
        "load_file": "Datei laden", "export_json": "Als JSON exportieren",
        "import_json": "JSON importieren", "histograms": "Histogramme",
        "heatmap": "Korrelations-Heatmap",
        "simulate": "Ergebnisse simulieren",
        "export_model": "Modell exportieren",
        "import_model": "Modell importieren",
        "pdf_report": "PDF-Bericht",
        "status_none": "Keine Daten geladen. Beginnen Sie mit "
                       "\u201eDatei laden\u201c.",
        "status_loaded": "{file} \u2014 {rows} Zeilen, {cols} Spalten",
        "last_model": "letztes Modell: {name}",
        "rows_hidden": "\u2026 ({n} Zeilen ausgeblendet)",
        "rename_cols": "Spalten umbenennen:", "new_name": "neuer Name",
        "apply_names": "Namen \u00fcbernehmen",
        "dup_names": "Zwei Spalten d\u00fcrfen nicht denselben Namen tragen.",
        "sep_title": "Trennzeichen",
        "sep_msg": "Trennzeichen der Datei (z. B. ; , tab) \u2014 leer "
                   "lassen f\u00fcr automatische Erkennung:",
        "bad_format": "Nicht unterst\u00fctztes Format: {ext}",
        "no_numeric": "Keine verwertbaren numerischen Daten gefunden.",
        "too_many_cols": "Zu viele Spalten erkannt ({n}). Das bedeutet "
                         "meist, dass das Trennzeichen nicht erkannt "
                         "wurde. Bitte erneut laden und das Trennzeichen "
                         "angeben.",
        "data_cleaned": "{r} Zeile(n) und {c} Spalte(n) beim Laden "
                        "entfernt (fehlende oder nicht numerische "
                        "Werte)",
        "load_err": "Fehler beim Laden",
        "data_saved": "Daten gespeichert:\n{path}",
        "hyperparams": "Hyperparameter", "options": "Analyseoptionen",
        "cv_check": "Kreuzvalidierung (5 Folds)",
        "shap_check": "SHAP-Analyse",
        "shap_missing": "SHAP-Analyse (Modul shap nicht installiert)",
        "x_vars": "Eingabevariablen (X)",
        "y_vars": "Ausgabevariablen (y)",
        "need_xy": "W\u00e4hlen Sie mindestens eine X- und eine y-Spalte.",
        "xy_overlap": "Eine Spalte kann nicht gleichzeitig X und y sein.",
        "bad_params": "Ung\u00fcltige Parameter", "train_err": "Trainingsfehler",
        "train_done": "Training abgeschlossen",
        "cv_line": "Kreuzvalidierung (5 Folds)",
        "results": "Ergebnisse \u2014 {name}",
        "train": "Modell trainieren", "close": "Schlie\u00dfen",
        "sim_title": "Simulation ({name})", "in_values": "Eingabewerte",
        "out_values": "Vorhergesagte Werte", "predict": "Vorhersagen",
        "all_numeric": "Alle Eingaben m\u00fcssen numerisch sein.",
        "model_saved": "Modell exportiert:\n{path}",
        "model_loaded_title": "Modell importiert",
        "model_loaded_msg": "Eingaben: {x}\nAusgaben: {y}\n\n"
                            "Sie k\u00f6nnen \u201eErgebnisse simulieren\u201c "
                            "starten.",
        "bad_model": "Ung\u00fcltige Modelldatei:\n{err}",
        "report_saved": "Bericht erstellt:\n{path}",
        "report_err": "PDF konnte nicht erstellt werden:\n{err}",
        "tab_chart": "Diagramm {i}", "tab_dist": "Verteilungen",
        "tab_heat": "Heatmap", "tab_imp": "Wichtigkeiten", "tab_y": "y: {t}",
        "real": "(tats\u00e4chlich)", "predicted": "(vorhergesagt)",
        "ideal_line": "Ideallinie", "count": "H\u00e4ufigkeit",
        "corr_title": "Korrelationsmatrix (Pearson)",
        "imp_title": "Variablenwichtigkeit", "imp_axis": "Wichtigkeit",
        "shap_title": "SHAP-Analyse \u2014 {t}",
        "pdf_summary": "Daten\u00fcbersicht",
        "pdf_source": "Quelldatei: {file}",
        "pdf_dims": "{r} Zeilen \u00d7 {c} Spalten",
        "pdf_variable": "Variable", "pdf_min": "Min", "pdf_max": "Max",
        "pdf_mean": "Mittelwert", "pdf_std": "Std.-Abw.",
        "pdf_corr": "Korrelationen", "pdf_model": "Modell: {name}",
        "pdf_hparam": "Hyperparameter", "pdf_value": "Wert",
        "pdf_none": "Keine", "pdf_inputs": "Eingaben (X)",
        "pdf_outputs": "Ausgaben (y)", "pdf_target": "Ziel",
        "pdf_pred_page": "Vorhersagen vs. tats\u00e4chliche Werte",
        "ft_all": "Alle Formate", "ft_text": "Text",
        "ft_model": "ArborML-Modell", "ft_allfiles": "Alle Dateien",
        "p_test_size": "Testanteil", "p_random_state": "Zufalls-Seed",
        "p_max_depth": "Max. Tiefe",
        "p_min_split": "Min. Samples Split",
        "p_min_leaf": "Min. Samples Leaf",
        "p_n_estimators": "Anzahl B\u00e4ume",
        "p_max_features": "Max. Features (0\u20131)",
        "p_bootstrap": "Bootstrap (ja/nein)",
        "p_learning_rate": "Lernrate", "p_subsample": "Subsample",
        "p_fit_intercept": "Achsenabschnitt (ja/nein)",
        "p_positive": "Positive Koeffizienten (ja/nein)",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u201e{label}\u201c: ung\u00fcltiger Wert ({raw}).",
        "val_min": "\u201e{label}\u201c muss \u2265 {v} sein.",
        "val_max": "\u201e{label}\u201c muss \u2264 {v} sein.",
        "pdf_sims": "Durchgef\u00fchrte Simulationen", "pdf_sim_n": "Nr.",
        "pdf_sim_time": "Zeit",
        "pdf_sim_ask": "Die {n} Simulation(en) dieser Sitzung in den "
                       "Bericht aufnehmen?",
        "sim_count": "{n} Simulation(en) gespeichert",
        "sim_clear": "Simulationsverlauf l\u00f6schen",
        "sim_cleared": "Simulationsverlauf gel\u00f6scht.",
        "prog_read": "Datei wird gelesen",
        "prog_clean": "Numerische Daten werden gefiltert",
        "prog_display": "Anzeige wird aktualisiert",
        "prog_write": "Datei wird geschrieben",
        "prog_prepare": "Daten werden vorbereitet",
        "prog_fit": "Modell wird angepasst",
        "prog_figure": "Diagramm: {t}",
        "prog_figures": "Diagramme werden erstellt",
        "prog_importance": "Variablenwichtigkeit",
        "prog_cv": "Kreuzvalidierung",
        "prog_shap": "SHAP: {t}",
        "prog_compute": "Berechnung l\u00e4uft",
        "prog_pdf_data": "Datenseiten",
        "prog_pdf_model": "Modellseiten",
        "prog_pdf_sim": "Simulationsseiten",
        "prog_pdf_save": "PDF wird finalisiert",
        "prog_save_model": "Modell wird gespeichert",
        "prog_load_model": "Modell wird geladen",
        "prog_done": "Fertig",
        "encoding_title": "Nicht numerische Spalten",
        "encoding_intro": "W\u00e4hlen Sie, wie nicht numerische Spalten vor "
                          "dem Training behandelt werden. Numerische "
                          "Spalten bleiben unver\u00e4ndert.",
        "encoding_auto": "Auto",
        "encoding_auto_desc": "Ordinal f\u00fcr Spalten mit niedriger "
                              "Kardinalit\u00e4t, sonst One-Hot.",
        "encoding_ordinal": "Ordinal",
        "encoding_ordinal_desc": "Jede Kategorie wird zu einer ganzen Zahl "
                                 "(0, 1, 2\u2026). Schnell, ideal f\u00fcr "
                                 "Baummodelle.",
        "encoding_onehot": "One-Hot",
        "encoding_onehot_desc": "Eine bin\u00e4re Spalte pro Kategorie. "
                                "Ideal f\u00fcr lineare Modelle; erh\u00f6ht "
                                "die Anzahl der Merkmale.",
        "encoding_native": "Native",
        "encoding_native_desc": "Beh\u00e4lt den Kategorie-Datentyp. Wird "
                                "nativ von XGBoost genutzt; andere Modelle "
                                "verwenden Ordinal.",
        "ok": "OK",
    },
    "zh": {
        "error": "\u9519\u8bef", "success": "\u6210\u529f", "auto": "\u81ea\u52a8",
        "language": "\u8bed\u8a00", "theme": "\u4e3b\u9898",
        "sec_data": "\u6570\u636e", "sec_explore": "\u6570\u636e\u63a2\u7d22", "sec_model": "\u5efa\u6a21",
        "load_file": "\u52a0\u8f7d\u6587\u4ef6", "export_json": "\u5bfc\u51fa\u4e3a JSON",
        "import_json": "\u5bfc\u5165 JSON", "histograms": "\u76f4\u65b9\u56fe",
        "heatmap": "\u76f8\u5173\u6027\u70ed\u56fe", "simulate": "\u7ed3\u679c\u6a21\u62df",
        "export_model": "\u5bfc\u51fa\u6a21\u578b", "import_model": "\u5bfc\u5165\u6a21\u578b",
        "pdf_report": "PDF \u62a5\u544a",
        "status_none": "\u5c1a\u672a\u52a0\u8f7d\u6570\u636e\u3002\u8bf7\u5148\u4f7f\u7528\u201c\u52a0\u8f7d\u6587\u4ef6\u201d\u3002",
        "status_loaded": "{file} \u2014 {rows} \u884c \u00d7 {cols} \u5217",
        "last_model": "\u6700\u8fd1\u6a21\u578b\uff1a{name}",
        "rows_hidden": "\u2026\uff08\u9690\u85cf {n} \u884c\uff09",
        "rename_cols": "\u91cd\u547d\u540d\u5217\uff1a", "new_name": "\u65b0\u540d\u79f0",
        "apply_names": "\u5e94\u7528\u540d\u79f0",
        "dup_names": "\u4e24\u5217\u4e0d\u80fd\u4f7f\u7528\u76f8\u540c\u7684\u540d\u79f0\u3002",
        "sep_title": "\u5206\u9694\u7b26",
        "sep_msg": "\u6587\u4ef6\u5206\u9694\u7b26\uff08\u5982 ; , tab\uff09\u2014\u7559\u7a7a\u81ea\u52a8\u68c0\u6d4b\uff1a",
        "bad_format": "\u4e0d\u652f\u6301\u7684\u683c\u5f0f\uff1a{ext}",
        "no_numeric": "\u672a\u627e\u5230\u53ef\u7528\u7684\u6570\u503c\u6570\u636e\u3002",
        "too_many_cols": "\u68c0\u6d4b\u5230\u592a\u591a\u5217 ({n})\u3002\u901a\u5e38\u610f\u5473\u7740\u5206\u9694\u7b26\u672a\u8bc6\u522b\u3002"
                         "\u8bf7\u91cd\u65b0\u52a0\u8f7d\u5e76\u6307\u5b9a\u5206\u9694\u7b26\u3002",
        "data_cleaned": "\u52a0\u8f7d\u65f6\u5df2\u5254\u9664 {r} \u884c\u3001{c} \u5217"
                        "\uff08\u7f3a\u5931\u503c\u6216\u975e\u6570\u503c\uff09",
        "load_err": "\u52a0\u8f7d\u9519\u8bef",
        "data_saved": "\u6570\u636e\u5df2\u4fdd\u5b58\uff1a\n{path}",
        "hyperparams": "\u8d85\u53c2\u6570", "options": "\u5206\u6790\u9009\u9879",
        "cv_check": "\u4ea4\u53c9\u9a8c\u8bc1\uff085 \u6298\uff09", "shap_check": "SHAP \u5206\u6790",
        "shap_missing": "SHAP \u5206\u6790\uff08\u672a\u5b89\u88c5 shap \u6a21\u5757\uff09",
        "x_vars": "\u8f93\u5165\u53d8\u91cf (X)", "y_vars": "\u8f93\u51fa\u53d8\u91cf (y)",
        "need_xy": "\u8bf7\u81f3\u5c11\u9009\u62e9\u4e00\u5217 X \u548c\u4e00\u5217 y\u3002",
        "xy_overlap": "\u540c\u4e00\u5217\u4e0d\u80fd\u540c\u65f6\u4f5c\u4e3a X \u548c y\u3002",
        "bad_params": "\u53c2\u6570\u65e0\u6548", "train_err": "\u8bad\u7ec3\u9519\u8bef",
        "train_done": "\u8bad\u7ec3\u5b8c\u6210",
        "cv_line": "\u4ea4\u53c9\u9a8c\u8bc1\uff085 \u6298\uff09",
        "results": "\u7ed3\u679c \u2014 {name}",
        "train": "\u8bad\u7ec3\u6a21\u578b", "close": "\u5173\u95ed",
        "sim_title": "\u6a21\u62df\uff08{name}\uff09", "in_values": "\u8f93\u5165\u503c",
        "out_values": "\u9884\u6d4b\u503c", "predict": "\u9884\u6d4b",
        "all_numeric": "\u6240\u6709\u8f93\u5165\u5fc5\u987b\u4e3a\u6570\u503c\u3002",
        "model_saved": "\u6a21\u578b\u5df2\u5bfc\u51fa\uff1a\n{path}",
        "model_loaded_title": "\u6a21\u578b\u5df2\u5bfc\u5165",
        "model_loaded_msg": "\u8f93\u5165\uff1a{x}\n\u8f93\u51fa\uff1a{y}\n\n\u73b0\u5728\u53ef\u4ee5\u4f7f\u7528\u201c\u7ed3\u679c\u6a21\u62df\u201d\u3002",
        "bad_model": "\u65e0\u6548\u7684\u6a21\u578b\u6587\u4ef6\uff1a\n{err}",
        "report_saved": "\u62a5\u544a\u5df2\u751f\u6210\uff1a\n{path}",
        "report_err": "\u65e0\u6cd5\u751f\u6210 PDF\uff1a\n{err}",
        "tab_chart": "\u56fe {i}", "tab_dist": "\u5206\u5e03",
        "tab_heat": "\u70ed\u56fe", "tab_imp": "\u91cd\u8981\u6027", "tab_y": "y\uff1a{t}",
        "real": "\uff08\u5b9e\u9645\uff09", "predicted": "\uff08\u9884\u6d4b\uff09",
        "ideal_line": "\u7406\u60f3\u7ebf", "count": "\u9891\u6570",
        "corr_title": "\u76f8\u5173\u77e9\u9635\uff08Pearson\uff09",
        "imp_title": "\u53d8\u91cf\u91cd\u8981\u6027", "imp_axis": "\u91cd\u8981\u6027",
        "shap_title": "SHAP \u5206\u6790 \u2014 {t}",
        "pdf_summary": "\u6570\u636e\u6982\u89c8", "pdf_source": "\u6e90\u6587\u4ef6\uff1a{file}",
        "pdf_dims": "{r} \u884c \u00d7 {c} \u5217",
        "pdf_variable": "\u53d8\u91cf", "pdf_min": "\u6700\u5c0f\u503c", "pdf_max": "\u6700\u5927\u503c",
        "pdf_mean": "\u5747\u503c", "pdf_std": "\u6807\u51c6\u5dee",
        "pdf_corr": "\u76f8\u5173\u6027", "pdf_model": "\u6a21\u578b\uff1a{name}",
        "pdf_hparam": "\u8d85\u53c2\u6570", "pdf_value": "\u503c",
        "pdf_none": "\u65e0", "pdf_inputs": "\u8f93\u5165 (X)",
        "pdf_outputs": "\u8f93\u51fa (y)", "pdf_target": "\u76ee\u6807",
        "pdf_pred_page": "\u9884\u6d4b\u503c vs \u5b9e\u9645\u503c",
        "ft_all": "\u6240\u6709\u683c\u5f0f", "ft_text": "\u6587\u672c",
        "ft_model": "ArborML \u6a21\u578b", "ft_allfiles": "\u6240\u6709\u6587\u4ef6",
        "p_test_size": "\u6d4b\u8bd5\u96c6\u6bd4\u4f8b", "p_random_state": "\u968f\u673a\u79cd\u5b50",
        "p_max_depth": "\u6700\u5927\u6df1\u5ea6",
        "p_min_split": "\u6700\u5c0f\u5206\u88c2\u6837\u672c\u6570",
        "p_min_leaf": "\u6700\u5c0f\u53f6\u6837\u672c\u6570",
        "p_n_estimators": "\u6811\u7684\u6570\u91cf",
        "p_max_features": "\u6700\u5927\u7279\u5f81\u6bd4\u4f8b (0\u20131)",
        "p_bootstrap": "Bootstrap\uff08\u662f/\u5426\uff09",
        "p_learning_rate": "\u5b66\u4e60\u7387", "p_subsample": "\u5b50\u91c7\u6837",
        "p_fit_intercept": "\u62df\u5408\u622a\u8ddd\uff08\u662f/\u5426\uff09",
        "p_positive": "\u7cfb\u6570\u4e3a\u6b63\uff08\u662f/\u5426\uff09",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u201c{label}\u201d\uff1a\u65e0\u6548\u503c\uff08{raw}\uff09\u3002",
        "val_min": "\u201c{label}\u201d\u5fc5\u987b \u2265 {v}\u3002",
        "val_max": "\u201c{label}\u201d\u5fc5\u987b \u2264 {v}\u3002",
        "pdf_sims": "\u5df2\u6267\u884c\u7684\u6a21\u62df", "pdf_sim_n": "\u5e8f\u53f7",
        "pdf_sim_time": "\u65f6\u95f4",
        "pdf_sim_ask": "\u662f\u5426\u5c06\u672c\u6b21\u4f1a\u8bdd\u4e2d\u7684 {n} \u6b21\u6a21\u62df\u5199\u5165\u62a5\u544a\uff1f",
        "sim_count": "\u5df2\u8bb0\u5f55 {n} \u6b21\u6a21\u62df",
        "sim_clear": "\u6e05\u7a7a\u6a21\u62df\u8bb0\u5f55",
        "sim_cleared": "\u6a21\u62df\u8bb0\u5f55\u5df2\u6e05\u7a7a\u3002",
        "prog_read": "\u6b63\u5728\u8bfb\u53d6\u6587\u4ef6",
        "prog_clean": "\u6b63\u5728\u7b5b\u9009\u6570\u503c\u6570\u636e",
        "prog_display": "\u6b63\u5728\u66f4\u65b0\u663e\u793a",
        "prog_write": "\u6b63\u5728\u5199\u5165\u6587\u4ef6",
        "prog_prepare": "\u6b63\u5728\u51c6\u5907\u6570\u636e",
        "prog_fit": "\u6b63\u5728\u62df\u5408\u6a21\u578b",
        "prog_figure": "\u56fe\u8868\uff1a{t}",
        "prog_figures": "\u6b63\u5728\u751f\u6210\u56fe\u8868",
        "prog_importance": "\u53d8\u91cf\u91cd\u8981\u6027",
        "prog_cv": "\u4ea4\u53c9\u9a8c\u8bc1",
        "prog_shap": "SHAP\uff1a{t}",
        "prog_compute": "\u6b63\u5728\u8ba1\u7b97",
        "prog_pdf_data": "\u6570\u636e\u9875",
        "prog_pdf_model": "\u6a21\u578b\u9875",
        "prog_pdf_sim": "\u6a21\u62df\u9875",
        "prog_pdf_save": "\u6b63\u5728\u751f\u6210 PDF",
        "prog_save_model": "\u6b63\u5728\u4fdd\u5b58\u6a21\u578b",
        "prog_load_model": "\u6b63\u5728\u52a0\u8f7d\u6a21\u578b",
        "prog_done": "\u5b8c\u6210",
        "encoding_title": "\u975e\u6570\u503c\u5217",
        "encoding_intro": "\u9009\u62e9\u5728\u8bad\u7ec3\u524d\u5982\u4f55\u5904\u7406\u975e\u6570\u503c\u5217\u3002"
                          "\u6570\u503c\u5217\u4fdd\u6301\u4e0d\u53d8\u3002",
        "encoding_auto": "\u81ea\u52a8",
        "encoding_auto_desc": "\u4f4e\u57fa\u6570\u5217\u4f7f\u7528\u6709\u5e8f\u7f16\u7801\uff0c"
                              "\u5176\u4f59\u4f7f\u7528\u72ec\u70ed\u7f16\u7801\u3002",
        "encoding_ordinal": "\u6709\u5e8f",
        "encoding_ordinal_desc": "\u6bcf\u4e2a\u7c7b\u522b\u8f6c\u4e3a\u6574\u6570 (0, 1, 2\u2026)\u3002"
                                 "\u5feb\u901f\uff0c\u9002\u5408\u6811\u6a21\u578b\u3002",
        "encoding_onehot": "\u72ec\u70ed",
        "encoding_onehot_desc": "\u6bcf\u4e2a\u7c7b\u522b\u4e00\u4e2a\u4e8c\u8fdb\u5236\u5217\u3002"
                                "\u9002\u5408\u7ebf\u6027\u6a21\u578b\uff1b\u589e\u52a0\u7279\u5f81\u6570\u3002",
        "encoding_native": "\u539f\u751f",
        "encoding_native_desc": "\u4fdd\u7559\u7c7b\u522b\u7c7b\u578b\u3002"
                                "XGBoost \u539f\u751f\u652f\u6301\uff1b"
                                "\u5176\u4ed6\u6a21\u578b\u56de\u9000\u5230\u6709\u5e8f\u7f16\u7801\u3002",
        "ok": "\u786e\u5b9a",
    },
    "ja": {
        "error": "\u30a8\u30e9\u30fc", "success": "\u6210\u529f", "auto": "\u81ea\u52d5",
        "language": "\u8a00\u8a9e", "theme": "\u30c6\u30fc\u30de",
        "sec_data": "\u30c7\u30fc\u30bf", "sec_explore": "\u63a2\u7d22", "sec_model": "\u30e2\u30c7\u30ea\u30f3\u30b0",
        "load_file": "\u30d5\u30a1\u30a4\u30eb\u3092\u8aad\u307f\u8fbc\u3080", "export_json": "JSON \u306b\u30a8\u30af\u30b9\u30dd\u30fc\u30c8",
        "import_json": "JSON \u3092\u30a4\u30f3\u30dd\u30fc\u30c8", "histograms": "\u30d2\u30b9\u30c8\u30b0\u30e9\u30e0",
        "heatmap": "\u76f8\u95a2\u30d2\u30fc\u30c8\u30de\u30c3\u30d7", "simulate": "\u7d50\u679c\u3092\u30b7\u30df\u30e5\u30ec\u30fc\u30c8",
        "export_model": "\u30e2\u30c7\u30eb\u3092\u30a8\u30af\u30b9\u30dd\u30fc\u30c8",
        "import_model": "\u30e2\u30c7\u30eb\u3092\u30a4\u30f3\u30dd\u30fc\u30c8",
        "pdf_report": "PDF \u30ec\u30dd\u30fc\u30c8",
        "status_none": "\u30c7\u30fc\u30bf\u304c\u8aad\u307f\u8fbc\u307e\u308c\u3066\u3044\u307e\u305b\u3093\u3002"
                       "\u300c\u30d5\u30a1\u30a4\u30eb\u3092\u8aad\u307f\u8fbc\u3080\u300d\u304b\u3089\u59cb\u3081\u3066\u304f\u3060\u3055\u3044\u3002",
        "status_loaded": "{file} \u2014 {rows} \u884c \u00d7 {cols} \u5217",
        "last_model": "\u6700\u65b0\u30e2\u30c7\u30eb\uff1a{name}",
        "rows_hidden": "\u2026\uff08{n} \u884c\u3092\u7701\u7565\uff09",
        "rename_cols": "\u5217\u540d\u306e\u5909\u66f4\uff1a", "new_name": "\u65b0\u3057\u3044\u540d\u524d",
        "apply_names": "\u540d\u524d\u3092\u9069\u7528",
        "dup_names": "\u540c\u3058\u540d\u524d\u306e\u5217\u3092 2 \u3064\u4f5c\u308b\u3053\u3068\u306f\u3067\u304d\u307e\u305b\u3093\u3002",
        "sep_title": "\u533a\u5207\u308a\u6587\u5b57",
        "sep_msg": "\u30d5\u30a1\u30a4\u30eb\u306e\u533a\u5207\u308a\u6587\u5b57\uff08\u4f8b\uff1a; , tab\uff09"
                   "\u2014 \u7a7a\u6b04\u3067\u81ea\u52d5\u691c\u51fa\uff1a",
        "bad_format": "\u672a\u5bfe\u5fdc\u306e\u5f62\u5f0f\uff1a{ext}",
        "no_numeric": "\u5229\u7528\u53ef\u80fd\u306a\u6570\u5024\u30c7\u30fc\u30bf\u304c\u898b\u3064\u304b\u308a\u307e\u305b\u3093\u3002",
        "too_many_cols": "\u5217\u304c\u591a\u3059\u304e\u307e\u3059 ({n})\u3002"
                         "\u533a\u5207\u308a\u6587\u5b57\u304c\u8a8d\u8b58\u3055\u308c\u3066\u3044\u306a\u3044"
                         "\u53ef\u80fd\u6027\u304c\u3042\u308a\u307e\u3059\u3002"
                         "\u533a\u5207\u308a\u6587\u5b57\u3092\u6307\u5b9a\u3057\u3066\u518d\u8aad\u307f\u8fbc\u307f"
                         "\u3057\u3066\u304f\u3060\u3055\u3044\u3002",
        "data_cleaned": "\u8aad\u307f\u8fbc\u307f\u6642\u306b {r} \u884c\u30fb{c} \u5217\u3092\u9664\u5916"
                        "\uff08\u6b20\u640d\u5024\u307e\u305f\u306f\u975e\u6570\u5024\uff09",
        "load_err": "\u8aad\u307f\u8fbc\u307f\u30a8\u30e9\u30fc",
        "data_saved": "\u30c7\u30fc\u30bf\u3092\u4fdd\u5b58\u3057\u307e\u3057\u305f\uff1a\n{path}",
        "hyperparams": "\u30cf\u30a4\u30d1\u30fc\u30d1\u30e9\u30e1\u30fc\u30bf", "options": "\u5206\u6790\u30aa\u30d7\u30b7\u30e7\u30f3",
        "cv_check": "\u4ea4\u5dee\u691c\u8a3c\uff085 \u5206\u5272\uff09", "shap_check": "SHAP \u5206\u6790",
        "shap_missing": "SHAP \u5206\u6790\uff08shap \u30e2\u30b8\u30e5\u30fc\u30eb\u672a\u30a4\u30f3\u30b9\u30c8\u30fc\u30eb\uff09",
        "x_vars": "\u5165\u529b\u5909\u6570 (X)", "y_vars": "\u51fa\u529b\u5909\u6570 (y)",
        "need_xy": "X \u5217\u3068 y \u5217\u3092\u5c11\u306a\u304f\u3068\u3082 1 \u3064\u305a\u3064\u9078\u629e\u3057\u3066\u304f\u3060\u3055\u3044\u3002",
        "xy_overlap": "\u540c\u3058\u5217\u3092 X \u3068 y \u306e\u4e21\u65b9\u306b\u306f\u3067\u304d\u307e\u305b\u3093\u3002",
        "bad_params": "\u7121\u52b9\u306a\u30d1\u30e9\u30e1\u30fc\u30bf", "train_err": "\u5b66\u7fd2\u30a8\u30e9\u30fc",
        "train_done": "\u5b66\u7fd2\u5b8c\u4e86",
        "cv_line": "\u4ea4\u5dee\u691c\u8a3c\uff085 \u5206\u5272\uff09",
        "results": "\u7d50\u679c \u2014 {name}",
        "train": "\u30e2\u30c7\u30eb\u3092\u5b66\u7fd2", "close": "\u9589\u3058\u308b",
        "sim_title": "\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\uff08{name}\uff09", "in_values": "\u5165\u529b\u5024",
        "out_values": "\u4e88\u6e2c\u5024", "predict": "\u4e88\u6e2c",
        "all_numeric": "\u3059\u3079\u3066\u306e\u5165\u529b\u306f\u6570\u5024\u3067\u3042\u308b\u5fc5\u8981\u304c\u3042\u308a\u307e\u3059\u3002",
        "model_saved": "\u30e2\u30c7\u30eb\u3092\u30a8\u30af\u30b9\u30dd\u30fc\u30c8\u3057\u307e\u3057\u305f\uff1a\n{path}",
        "model_loaded_title": "\u30e2\u30c7\u30eb\u3092\u30a4\u30f3\u30dd\u30fc\u30c8\u3057\u307e\u3057\u305f",
        "model_loaded_msg": "\u5165\u529b\uff1a{x}\n\u51fa\u529b\uff1a{y}\n\n"
                            "\u300c\u7d50\u679c\u3092\u30b7\u30df\u30e5\u30ec\u30fc\u30c8\u300d\u3092\u5b9f\u884c\u3067\u304d\u307e\u3059\u3002",
        "bad_model": "\u7121\u52b9\u306a\u30e2\u30c7\u30eb\u30d5\u30a1\u30a4\u30eb\uff1a\n{err}",
        "report_saved": "\u30ec\u30dd\u30fc\u30c8\u3092\u751f\u6210\u3057\u307e\u3057\u305f\uff1a\n{path}",
        "report_err": "PDF \u3092\u751f\u6210\u3067\u304d\u307e\u305b\u3093\uff1a\n{err}",
        "tab_chart": "\u30b0\u30e9\u30d5 {i}", "tab_dist": "\u5206\u5e03",
        "tab_heat": "\u30d2\u30fc\u30c8\u30de\u30c3\u30d7", "tab_imp": "\u91cd\u8981\u5ea6", "tab_y": "y\uff1a{t}",
        "real": "\uff08\u5b9f\u6e2c\uff09", "predicted": "\uff08\u4e88\u6e2c\uff09",
        "ideal_line": "\u7406\u60f3\u76f4\u7dda", "count": "\u5ea6\u6570",
        "corr_title": "\u76f8\u95a2\u884c\u5217\uff08Pearson\uff09",
        "imp_title": "\u5909\u6570\u306e\u91cd\u8981\u5ea6", "imp_axis": "\u91cd\u8981\u5ea6",
        "shap_title": "SHAP \u5206\u6790 \u2014 {t}",
        "pdf_summary": "\u30c7\u30fc\u30bf\u6982\u8981", "pdf_source": "\u30bd\u30fc\u30b9\u30d5\u30a1\u30a4\u30eb\uff1a{file}",
        "pdf_dims": "{r} \u884c \u00d7 {c} \u5217",
        "pdf_variable": "\u5909\u6570", "pdf_min": "\u6700\u5c0f", "pdf_max": "\u6700\u5927",
        "pdf_mean": "\u5e73\u5747", "pdf_std": "\u6a19\u6e96\u504f\u5dee",
        "pdf_corr": "\u76f8\u95a2", "pdf_model": "\u30e2\u30c7\u30eb\uff1a{name}",
        "pdf_hparam": "\u30cf\u30a4\u30d1\u30fc\u30d1\u30e9\u30e1\u30fc\u30bf", "pdf_value": "\u5024",
        "pdf_none": "\u306a\u3057", "pdf_inputs": "\u5165\u529b (X)",
        "pdf_outputs": "\u51fa\u529b (y)", "pdf_target": "\u76ee\u7684\u5909\u6570",
        "pdf_pred_page": "\u4e88\u6e2c\u5024 vs \u5b9f\u6e2c\u5024",
        "ft_all": "\u3059\u3079\u3066\u306e\u5f62\u5f0f", "ft_text": "\u30c6\u30ad\u30b9\u30c8",
        "ft_model": "ArborML \u30e2\u30c7\u30eb", "ft_allfiles": "\u3059\u3079\u3066\u306e\u30d5\u30a1\u30a4\u30eb",
        "p_test_size": "\u30c6\u30b9\u30c8\u5272\u5408", "p_random_state": "\u4e71\u6570\u30b7\u30fc\u30c9",
        "p_max_depth": "\u6700\u5927\u6df1\u3055",
        "p_min_split": "\u5206\u5272\u6700\u5c0f\u30b5\u30f3\u30d7\u30eb\u6570",
        "p_min_leaf": "\u8449\u306e\u6700\u5c0f\u30b5\u30f3\u30d7\u30eb\u6570",
        "p_n_estimators": "\u6728\u306e\u672c\u6570",
        "p_max_features": "\u6700\u5927\u7279\u5fb4\u91cf\u5272\u5408 (0\u20131)",
        "p_bootstrap": "\u30d6\u30fc\u30c8\u30b9\u30c8\u30e9\u30c3\u30d7\uff08\u306f\u3044/\u3044\u3044\u3048\uff09",
        "p_learning_rate": "\u5b66\u7fd2\u7387", "p_subsample": "\u30b5\u30d6\u30b5\u30f3\u30d7\u30eb",
        "p_fit_intercept": "\u5207\u7247\u3092\u63a8\u5b9a\uff08\u306f\u3044/\u3044\u3044\u3048\uff09",
        "p_positive": "\u4fc2\u6570\u3092\u975e\u8ca0\u306b\uff08\u306f\u3044/\u3044\u3044\u3048\uff09",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\u300c{label}\u300d\uff1a\u7121\u52b9\u306a\u5024\uff08{raw}\uff09\u3002",
        "val_min": "\u300c{label}\u300d\u306f {v} \u4ee5\u4e0a\u306b\u3057\u3066\u304f\u3060\u3055\u3044\u3002",
        "val_max": "\u300c{label}\u300d\u306f {v} \u4ee5\u4e0b\u306b\u3057\u3066\u304f\u3060\u3055\u3044\u3002",
        "pdf_sims": "\u5b9f\u884c\u3057\u305f\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3", "pdf_sim_n": "\u756a\u53f7",
        "pdf_sim_time": "\u6642\u523b",
        "pdf_sim_ask": "\u3053\u306e\u30bb\u30c3\u30b7\u30e7\u30f3\u306e {n} \u4ef6\u306e\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\u3092"
                       "\u30ec\u30dd\u30fc\u30c8\u306b\u542b\u3081\u307e\u3059\u304b\uff1f",
        "sim_count": "{n} \u4ef6\u306e\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\u3092\u8a18\u9332",
        "sim_clear": "\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\u5c65\u6b74\u3092\u6d88\u53bb",
        "sim_cleared": "\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\u5c65\u6b74\u3092\u6d88\u53bb\u3057\u307e\u3057\u305f\u3002",
        "prog_read": "\u30d5\u30a1\u30a4\u30eb\u3092\u8aad\u307f\u8fbc\u307f\u4e2d",
        "prog_clean": "\u6570\u5024\u30c7\u30fc\u30bf\u3092\u62bd\u51fa\u4e2d",
        "prog_display": "\u8868\u793a\u3092\u66f4\u65b0\u4e2d",
        "prog_write": "\u30d5\u30a1\u30a4\u30eb\u3092\u66f8\u304d\u8fbc\u307f\u4e2d",
        "prog_prepare": "\u30c7\u30fc\u30bf\u3092\u6e96\u5099\u4e2d",
        "prog_fit": "\u30e2\u30c7\u30eb\u3092\u5b66\u7fd2\u4e2d",
        "prog_figure": "\u30b0\u30e9\u30d5\uff1a{t}",
        "prog_figures": "\u30b0\u30e9\u30d5\u3092\u4f5c\u6210\u4e2d",
        "prog_importance": "\u5909\u6570\u306e\u91cd\u8981\u5ea6",
        "prog_cv": "\u4ea4\u5dee\u691c\u8a3c",
        "prog_shap": "SHAP\uff1a{t}",
        "prog_compute": "\u8a08\u7b97\u4e2d",
        "prog_pdf_data": "\u30c7\u30fc\u30bf\u30da\u30fc\u30b8",
        "prog_pdf_model": "\u30e2\u30c7\u30eb\u30da\u30fc\u30b8",
        "prog_pdf_sim": "\u30b7\u30df\u30e5\u30ec\u30fc\u30b7\u30e7\u30f3\u306e\u30da\u30fc\u30b8",
        "prog_pdf_save": "PDF \u3092\u4ed5\u4e0a\u3052\u4e2d",
        "prog_save_model": "\u30e2\u30c7\u30eb\u3092\u4fdd\u5b58\u4e2d",
        "prog_load_model": "\u30e2\u30c7\u30eb\u3092\u8aad\u307f\u8fbc\u307f\u4e2d",
        "prog_done": "\u5b8c\u4e86",
        "encoding_title": "\u975e\u6570\u5024\u5217",
        "encoding_intro": "\u5b66\u7fd2\u524d\u306b\u975e\u6570\u5024\u5217\u3092\u3069\u3046\u6271\u3046\u304b"
                          "\u9078\u629e\u3057\u3066\u304f\u3060\u3055\u3044\u3002"
                          "\u6570\u5024\u5217\u306f\u5909\u66f4\u3055\u308c\u307e\u305b\u3093\u3002",
        "encoding_auto": "\u81ea\u52d5",
        "encoding_auto_desc": "\u4f4e\u30ab\u30fc\u30c7\u30a3\u30ca\u30ea\u30c6\u30a3\u306f\u9806\u5e8f\u30a8\u30f3\u30b3\u30fc\u30c9\u3001"
                              "\u305d\u306e\u4ed6\u306f\u30ef\u30f3\u30db\u30c3\u30c8\u3002",
        "encoding_ordinal": "\u9806\u5e8f",
        "encoding_ordinal_desc": "\u5404\u30ab\u30c6\u30b4\u30ea\u3092\u6574\u6570 (0, 1, 2\u2026) \u306b\u5909\u63db\u3002"
                                 "\u9ad8\u901f\u3067\u6728\u30e2\u30c7\u30eb\u306b\u9069\u3057\u307e\u3059\u3002",
        "encoding_onehot": "\u30ef\u30f3\u30db\u30c3\u30c8",
        "encoding_onehot_desc": "\u5404\u30ab\u30c6\u30b4\u30ea\u306b1\u3064\u306e\u30d0\u30a4\u30ca\u30ea\u5217\u3002"
                                "\u7dda\u5f62\u30e2\u30c7\u30eb\u306b\u6700\u9069\u3002"
                                "\u7279\u5fb4\u91cf\u304c\u5897\u3048\u307e\u3059\u3002",
        "encoding_native": "\u30cd\u30a4\u30c6\u30a3\u30d6",
        "encoding_native_desc": "\u30ab\u30c6\u30b4\u30ea\u578b\u3092\u4fdd\u6301\u3002"
                                "XGBoost \u304c\u30cd\u30a4\u30c6\u30a3\u30d6\u5bfe\u5fdc\u3002"
                                "\u4ed6\u306e\u30e2\u30c7\u30eb\u306f\u9806\u5e8f\u306b\u5f8c\u9000\u3002",
        "ok": "OK",
    },
    "ko": {
        "error": "\uc624\ub958", "success": "\uc131\uacf5", "auto": "\uc790\ub3d9",
        "language": "\uc5b8\uc5b4", "theme": "\ud14c\ub9c8",
        "sec_data": "\ub370\uc774\ud130", "sec_explore": "\ud0d0\uc0c9", "sec_model": "\ubaa8\ub378\ub9c1",
        "load_file": "\ud30c\uc77c \ubd88\ub7ec\uc624\uae30", "export_json": "JSON\uc73c\ub85c \ub0b4\ubcf4\ub0b4\uae30",
        "import_json": "JSON \uac00\uc838\uc624\uae30", "histograms": "\ud788\uc2a4\ud1a0\uadf8\ub7a8",
        "heatmap": "\uc0c1\uad00\uad00\uacc4 \ud788\ud2b8\ub9f5", "simulate": "\uacb0\uacfc \uc2dc\ubbac\ub808\uc774\uc158",
        "export_model": "\ubaa8\ub378 \ub0b4\ubcf4\ub0b4\uae30", "import_model": "\ubaa8\ub378 \uac00\uc838\uc624\uae30",
        "pdf_report": "PDF \ubcf4\uace0\uc11c",
        "status_none": "\ubd88\ub7ec\uc628 \ub370\uc774\ud130\uac00 \uc5c6\uc2b5\ub2c8\ub2e4. "
                       "\"\ud30c\uc77c \ubd88\ub7ec\uc624\uae30\"\ubd80\ud130 \uc2dc\uc791\ud558\uc138\uc694.",
        "status_loaded": "{file} \u2014 {rows}\ud589 \u00d7 {cols}\uc5f4",
        "last_model": "\ucd5c\uadfc \ubaa8\ub378: {name}",
        "rows_hidden": "\u2026 ({n}\ud589 \uc228\uae40)",
        "rename_cols": "\uc5f4 \uc774\ub984 \ubc14\uafb8\uae30:", "new_name": "\uc0c8 \uc774\ub984",
        "apply_names": "\uc774\ub984 \uc801\uc6a9",
        "dup_names": "\ub450 \uc5f4\uc774 \uac19\uc740 \uc774\ub984\uc744 \uac00\uc9c8 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.",
        "sep_title": "\uad6c\ubd84\uc790",
        "sep_msg": "\ud30c\uc77c \uad6c\ubd84\uc790 (\uc608: ; , tab) \u2014 "
                   "\ube44\uc6cc \ub450\uba74 \uc790\ub3d9 \uac10\uc9c0:",
        "bad_format": "\uc9c0\uc6d0\ud558\uc9c0 \uc54a\ub294 \ud615\uc2dd: {ext}",
        "no_numeric": "\uc0ac\uc6a9 \uac00\ub2a5\ud55c \uc22b\uc790 \ub370\uc774\ud130\uac00 \uc5c6\uc2b5\ub2c8\ub2e4.",
        "too_many_cols": "\uc5f4\uc774 \ub108\ubb34 \ub9ce\uc2b5\ub2c8\ub2e4 ({n}). "
                         "\uad6c\ubd84\uc790\uac00 \uc778\uc2dd\ub418\uc9c0 \uc54a\uc740 "
                         "\uac83 \uac19\uc2b5\ub2c8\ub2e4. \uad6c\ubd84\uc790\ub97c "
                         "\uc9c0\uc815\ud574 \ub2e4\uc2dc \ubd88\ub7ec\uc624\uc138\uc694.",
        "data_cleaned": "\ubd88\ub7ec\uc624\ub294 \uc911 {r}\ud589 \u00b7 {c}\uc5f4 \uc81c\uc678"
                        "(\uacb0\uce21\uce58 \ub610\ub294 \ube44\uc22b\uc790 \uac12)",
        "load_err": "\ubd88\ub7ec\uc624\uae30 \uc624\ub958",
        "data_saved": "\ub370\uc774\ud130 \uc800\uc7a5 \uc644\ub8cc:\n{path}",
        "hyperparams": "\ud558\uc774\ud37c\ud30c\ub77c\ubbf8\ud130", "options": "\ubd84\uc11d \uc635\uc158",
        "cv_check": "\uad50\ucc28 \uac80\uc99d (5-\ud3f4\ub4dc)", "shap_check": "SHAP \ubd84\uc11d",
        "shap_missing": "SHAP \ubd84\uc11d (shap \ubaa8\ub4c8 \ubbf8\uc124\uce58)",
        "x_vars": "\uc785\ub825 \ubcc0\uc218 (X)", "y_vars": "\ucd9c\ub825 \ubcc0\uc218 (y)",
        "need_xy": "X \uc5f4\uacfc y \uc5f4\uc744 \uac01\uac01 \ucd5c\uc18c \ud558\ub098 \uc120\ud0dd\ud558\uc138\uc694.",
        "xy_overlap": "\uac19\uc740 \uc5f4\uc744 X\uc640 y\ub85c \ub3d9\uc2dc\uc5d0 \uc0ac\uc6a9\ud560 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4.",
        "bad_params": "\uc798\ubabb\ub41c \ud30c\ub77c\ubbf8\ud130", "train_err": "\ud559\uc2b5 \uc624\ub958",
        "train_done": "\ud559\uc2b5 \uc644\ub8cc",
        "cv_line": "\uad50\ucc28 \uac80\uc99d (5-\ud3f4\ub4dc)",
        "results": "\uacb0\uacfc \u2014 {name}",
        "train": "\ubaa8\ub378 \ud559\uc2b5", "close": "\ub2eb\uae30",
        "sim_title": "\uc2dc\ubbac\ub808\uc774\uc158 ({name})", "in_values": "\uc785\ub825\uac12",
        "out_values": "\uc608\uce21\uac12", "predict": "\uc608\uce21",
        "all_numeric": "\ubaa8\ub4e0 \uc785\ub825\uc740 \uc22b\uc790\uc5ec\uc57c \ud569\ub2c8\ub2e4.",
        "model_saved": "\ubaa8\ub378 \ub0b4\ubcf4\ub0b4\uae30 \uc644\ub8cc:\n{path}",
        "model_loaded_title": "\ubaa8\ub378 \uac00\uc838\uc624\uae30 \uc644\ub8cc",
        "model_loaded_msg": "\uc785\ub825: {x}\n\ucd9c\ub825: {y}\n\n"
                            "\"\uacb0\uacfc \uc2dc\ubbac\ub808\uc774\uc158\"\uc744 \uc2e4\ud589\ud560 \uc218 \uc788\uc2b5\ub2c8\ub2e4.",
        "bad_model": "\uc798\ubabb\ub41c \ubaa8\ub378 \ud30c\uc77c:\n{err}",
        "report_saved": "\ubcf4\uace0\uc11c \uc0dd\uc131 \uc644\ub8cc:\n{path}",
        "report_err": "PDF\ub97c \uc0dd\uc131\ud560 \uc218 \uc5c6\uc2b5\ub2c8\ub2e4:\n{err}",
        "tab_chart": "\uadf8\ub798\ud504 {i}", "tab_dist": "\ubd84\ud3ec",
        "tab_heat": "\ud788\ud2b8\ub9f5", "tab_imp": "\uc911\uc694\ub3c4", "tab_y": "y: {t}",
        "real": "(\uc2e4\uc81c)", "predicted": "(\uc608\uce21)",
        "ideal_line": "\uc774\uc0c1\uc120", "count": "\ube48\ub3c4",
        "corr_title": "\uc0c1\uad00 \ud589\ub82c (Pearson)",
        "imp_title": "\ubcc0\uc218 \uc911\uc694\ub3c4", "imp_axis": "\uc911\uc694\ub3c4",
        "shap_title": "SHAP \ubd84\uc11d \u2014 {t}",
        "pdf_summary": "\ub370\uc774\ud130 \uc694\uc57d", "pdf_source": "\uc6d0\ubcf8 \ud30c\uc77c: {file}",
        "pdf_dims": "{r}\ud589 \u00d7 {c}\uc5f4",
        "pdf_variable": "\ubcc0\uc218", "pdf_min": "\ucd5c\uc18c", "pdf_max": "\ucd5c\ub300",
        "pdf_mean": "\ud3c9\uade0", "pdf_std": "\ud45c\uc900\ud3b8\ucc28",
        "pdf_corr": "\uc0c1\uad00\uad00\uacc4", "pdf_model": "\ubaa8\ub378: {name}",
        "pdf_hparam": "\ud558\uc774\ud37c\ud30c\ub77c\ubbf8\ud130", "pdf_value": "\uac12",
        "pdf_none": "\uc5c6\uc74c", "pdf_inputs": "\uc785\ub825 (X)",
        "pdf_outputs": "\ucd9c\ub825 (y)", "pdf_target": "\ubaa9\ud45c",
        "pdf_pred_page": "\uc608\uce21\uac12 vs \uc2e4\uc81c\uac12",
        "ft_all": "\ubaa8\ub4e0 \ud615\uc2dd", "ft_text": "\ud14d\uc2a4\ud2b8",
        "ft_model": "ArborML \ubaa8\ub378", "ft_allfiles": "\ubaa8\ub4e0 \ud30c\uc77c",
        "p_test_size": "\ud14c\uc2a4\ud2b8 \ube44\uc728", "p_random_state": "\ub79c\ub364 \uc2dc\ub4dc",
        "p_max_depth": "\ucd5c\ub300 \uae4a\uc774",
        "p_min_split": "\ucd5c\uc18c \ubd84\ud560 \uc0d8\ud50c \uc218",
        "p_min_leaf": "\ucd5c\uc18c \ub9ac\ud504 \uc0d8\ud50c \uc218",
        "p_n_estimators": "\ud2b8\ub9ac \uac1c\uc218",
        "p_max_features": "\ucd5c\ub300 \ud2b9\uc131 \ube44\uc728 (0\u20131)",
        "p_bootstrap": "\ubd80\ud2b8\uc2a4\ud2b8\ub7a9 (\uc608/\uc544\ub2c8\uc624)",
        "p_learning_rate": "\ud559\uc2b5\ub960", "p_subsample": "\uc11c\ube0c\uc0d8\ud50c",
        "p_fit_intercept": "\uc808\ud3b8 \uc801\ud569 (\uc608/\uc544\ub2c8\uc624)",
        "p_positive": "\uc591\uc218 \uacc4\uc218 (\uc608/\uc544\ub2c8\uc624)",
        "p_colsample": "Colsample bytree", "p_reg_alpha": "Alpha (L1)",
        "p_reg_lambda": "Lambda (L2)",
        "val_invalid": "\"{label}\": \uc798\ubabb\ub41c \uac12 ({raw}).",
        "val_min": "\"{label}\"\uc740(\ub294) {v} \uc774\uc0c1\uc774\uc5b4\uc57c \ud569\ub2c8\ub2e4.",
        "val_max": "\"{label}\"\uc740(\ub294) {v} \uc774\ud558\uc5ec\uc57c \ud569\ub2c8\ub2e4.",
        "pdf_sims": "\uc2e4\ud589\ud55c \uc2dc\ubbac\ub808\uc774\uc158", "pdf_sim_n": "\ubc88\ud638",
        "pdf_sim_time": "\uc2dc\uac01",
        "pdf_sim_ask": "\uc774 \uc138\uc158\uc758 \uc2dc\ubbac\ub808\uc774\uc158 {n}\uac74\uc744 \ubcf4\uace0\uc11c\uc5d0 \ud3ec\ud568\ud560\uae4c\uc694?",
        "sim_count": "\uc2dc\ubbac\ub808\uc774\uc158 {n}\uac74 \uae30\ub85d\ub428",
        "sim_clear": "\uc2dc\ubbac\ub808\uc774\uc158 \uae30\ub85d \uc9c0\uc6b0\uae30",
        "sim_cleared": "\uc2dc\ubbac\ub808\uc774\uc158 \uae30\ub85d\uc744 \uc9c0\uc6e0\uc2b5\ub2c8\ub2e4.",
        "prog_read": "\ud30c\uc77c\uc744 \uc77d\ub294 \uc911",
        "prog_clean": "\uc22b\uc790 \ub370\uc774\ud130 \uc120\ubcc4 \uc911",
        "prog_display": "\ud654\uba74 \uac31\uc2e0 \uc911",
        "prog_write": "\ud30c\uc77c \uc800\uc7a5 \uc911",
        "prog_prepare": "\ub370\uc774\ud130 \uc900\ube44 \uc911",
        "prog_fit": "\ubaa8\ub378 \ud559\uc2b5 \uc911",
        "prog_figure": "\uadf8\ub798\ud504: {t}",
        "prog_figures": "\uadf8\ub798\ud504 \uc0dd\uc131 \uc911",
        "prog_importance": "\ubcc0\uc218 \uc911\uc694\ub3c4",
        "prog_cv": "\uad50\ucc28 \uac80\uc99d",
        "prog_shap": "SHAP: {t}",
        "prog_compute": "\uacc4\uc0b0 \uc911",
        "prog_pdf_data": "\ub370\uc774\ud130 \ud398\uc774\uc9c0",
        "prog_pdf_model": "\ubaa8\ub378 \ud398\uc774\uc9c0",
        "prog_pdf_sim": "\uc2dc\ubbac\ub808\uc774\uc158 \ud398\uc774\uc9c0",
        "prog_pdf_save": "PDF \ub9c8\ubb34\ub9ac \uc911",
        "prog_save_model": "\ubaa8\ub378 \uc800\uc7a5 \uc911",
        "prog_load_model": "\ubaa8\ub378 \ubd88\ub7ec\uc624\ub294 \uc911",
        "prog_done": "\uc644\ub8cc",
        "encoding_title": "\ube44\uc22b\uc790 \uc5f4",
        "encoding_intro": "\ud559\uc2b5 \uc804\uc5d0 \ube44\uc22b\uc790 \uc5f4\uc744 \uc5b4\ub5bb\uac8c "
                          "\ucc98\ub9ac\ud560\uc9c0 \uc120\ud0dd\ud558\uc138\uc694. "
                          "\uc22b\uc790 \uc5f4\uc740 \ubcc0\uacbd\ub418\uc9c0 \uc54a\uc2b5\ub2c8\ub2e4.",
        "encoding_auto": "\uc790\ub3d9",
        "encoding_auto_desc": "\uae30\ubcf8 \uc218\uac00 \ub0ae\uc740 \uc5f4\uc740 \uc21c\uc11c \uc778\ucf54\ub529, "
                              "\uadf8 \uc678\ub294 \uc6d0-\ud56b \uc778\ucf54\ub529.",
        "encoding_ordinal": "\uc21c\uc11c",
        "encoding_ordinal_desc": "\uac01 \uce74\ud14c\uace0\ub9ac\ub97c \uc815\uc218 (0, 1, 2\u2026)\ub85c "
                                 "\ubcc0\ud658. \ube60\ub974\uace0 \ud2b8\ub9ac \ubaa8\ub378\uc5d0 "
                                 "\uc801\ud569\ud569\ub2c8\ub2e4.",
        "encoding_onehot": "\uc6d0-\ud56b",
        "encoding_onehot_desc": "\uce74\ud14c\uace0\ub9ac\ub2f9 \ud558\ub098\uc758 \uc774\uc9c4 \uc5f4. "
                                "\uc120\ud615 \ubaa8\ub378\uc5d0 \uc801\ud569; "
                                "\ud2b9\uc131 \uc218\uac00 \ub298\uc5b4\ub0a9\ub2c8\ub2e4.",
        "encoding_native": "\ub124\uc774\ud2f0\ube0c",
        "encoding_native_desc": "\uce74\ud14c\uace0\ub9ac \ud0c0\uc785\uc744 \uc720\uc9c0. "
                                "XGBoost\uac00 \ub124\uc774\ud2f0\ube0c\ub85c \uc9c0\uc6d0. "
                                "\ub2e4\ub978 \ubaa8\ub378\uc740 \uc21c\uc11c\ub85c \ub300\uccb4.",
        "ok": "\ud655\uc778",
    },
}


_DIAG_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "log_check": "Train on log10(y) (targets spanning several decades)",
        "leak_title": "Possible target leakage",
        "leak_single": "\u2022 \u201c{x}\u201d reproduces \u201c{y}\u201d almost exactly (|r| = {r:.4f}).",
        "leak_pair": "\u2022 \u201c{y}\u201d is proportional to {expr} (|r| = {r:.5f}).",
        "leak_ask": "These inputs probably contain the target (it is computed from them): "
                    "the model would look perfect but would be useless.\n\nContinue anyway?",
        "decades_title": "Target spanning several decades",
        "decades_ask": "\u201c{t}\u201d spans {d:.1f} decades ({lo:.3g} to {hi:.3g}). R\u00b2, RMSE and MAE "
                       "are then dominated by the largest values and hide the errors on the "
                       "small ones.\n\nTrain on log10({t})? (recommended)\n\n"
                       "Yes: log10 scale    No: raw values    Cancel: stop",
        "log_used": "Targets fitted on the log10 scale; all metrics are computed on the original scale.",
        "rel_note": "MAPE and R\u00b2 (log) are relative metrics: they weight small and large values equally.",
        "prog_group": "Group validation: {g} = {v}",
        "group_line": "Group validation (one \u201c{g}\u201d level left out at a time, {n} levels)",
        "pdf_diag": "Validation diagnostics",
        "pdf_group": "Group validation \u2014 {g}",
        "pdf_leak_ignored": "Target-leakage warning shown before training and ignored:",
        "log_nonpositive": "log10 impossible: \u201c{t}\u201d contains zero or negative values.",
    },
    "fr": {
        "log_check": "Entra\u00eener sur log10(y) (cibles sur plusieurs d\u00e9cades)",
        "leak_title": "Fuite possible de la cible",
        "leak_single": "\u2022 \u00ab {x} \u00bb reproduit presque exactement \u00ab {y} \u00bb (|r| = {r:.4f}).",
        "leak_pair": "\u2022 \u00ab {y} \u00bb est proportionnelle \u00e0 {expr} (|r| = {r:.5f}).",
        "leak_ask": "Ces entr\u00e9es contiennent probablement la cible (elle est calcul\u00e9e \u00e0 partir "
                    "d'elles) : le mod\u00e8le para\u00eetrait parfait mais serait inutilisable.\n\n"
                    "Continuer quand m\u00eame ?",
        "decades_title": "Cible sur plusieurs d\u00e9cades",
        "decades_ask": "\u00ab {t} \u00bb couvre {d:.1f} d\u00e9cades ({lo:.3g} \u00e0 {hi:.3g}). Le R\u00b2, le RMSE et la "
                       "MAE sont alors domin\u00e9s par les plus grandes valeurs et masquent les erreurs "
                       "sur les petites.\n\nEntra\u00eener sur log10({t}) ? (recommand\u00e9)\n\n"
                       "Oui : \u00e9chelle log10    Non : valeurs brutes    Annuler : arr\u00eater",
        "log_used": "Cibles ajust\u00e9es en \u00e9chelle log10 ; toutes les m\u00e9triques sont calcul\u00e9es sur "
                    "l'\u00e9chelle d'origine.",
        "rel_note": "MAPE et R\u00b2 (log) sont des m\u00e9triques relatives : elles donnent le m\u00eame poids aux "
                    "petites et aux grandes valeurs.",
        "prog_group": "Validation par groupe : {g} = {v}",
        "group_line": "Validation par groupe (un niveau de \u00ab {g} \u00bb retir\u00e9 \u00e0 la fois, {n} niveaux)",
        "pdf_diag": "Diagnostics de validation",
        "pdf_group": "Validation par groupe \u2014 {g}",
        "pdf_leak_ignored": "Alerte de fuite de la cible affich\u00e9e avant l'entra\u00eenement et ignor\u00e9e :",
        "log_nonpositive": "log10 impossible : \u00ab {t} \u00bb contient des valeurs nulles ou n\u00e9gatives.",
    },
    "es": {
        "log_check": "Entrenar sobre log10(y) (objetivos en varias d\u00e9cadas)",
        "leak_title": "Posible fuga del objetivo",
        "leak_single": "\u2022 \u00ab{x}\u00bb reproduce casi exactamente \u00ab{y}\u00bb (|r| = {r:.4f}).",
        "leak_pair": "\u2022 \u00ab{y}\u00bb es proporcional a {expr} (|r| = {r:.5f}).",
        "leak_ask": "Estas entradas probablemente contienen el objetivo (se calcula a partir de "
                    "ellas): el modelo parecer\u00eda perfecto pero ser\u00eda in\u00fatil.\n\n\u00bfContinuar de todos modos?",
        "decades_title": "Objetivo que abarca varias d\u00e9cadas",
        "decades_ask": "\u00ab{t}\u00bb abarca {d:.1f} d\u00e9cadas ({lo:.3g} a {hi:.3g}). R\u00b2, RMSE y MAE quedan "
                       "dominados por los valores m\u00e1s grandes y ocultan los errores en los peque\u00f1os."
                       "\n\n\u00bfEntrenar sobre log10({t})? (recomendado)\n\n"
                       "S\u00ed: escala log10    No: valores brutos    Cancelar: detener",
        "log_used": "Objetivos ajustados en escala log10; todas las m\u00e9tricas se calculan en la "
                    "escala original.",
        "rel_note": "MAPE y R\u00b2 (log) son m\u00e9tricas relativas: dan el mismo peso a los valores "
                    "peque\u00f1os y grandes.",
        "prog_group": "Validaci\u00f3n por grupos: {g} = {v}",
        "group_line": "Validaci\u00f3n por grupos (un nivel de \u00ab{g}\u00bb excluido cada vez, {n} niveles)",
        "pdf_diag": "Diagn\u00f3sticos de validaci\u00f3n",
        "pdf_group": "Validaci\u00f3n por grupos \u2014 {g}",
        "pdf_leak_ignored": "Alerta de fuga del objetivo mostrada antes del entrenamiento e ignorada:",
        "log_nonpositive": "log10 imposible: \u00ab{t}\u00bb contiene valores nulos o negativos.",
    },
    "de": {
        "log_check": "Auf log10(y) trainieren (Zielgr\u00f6\u00dfen \u00fcber mehrere Dekaden)",
        "leak_title": "M\u00f6gliches Target-Leakage",
        "leak_single": "\u2022 \u201e{x}\u201c gibt \u201e{y}\u201c fast exakt wieder (|r| = {r:.4f}).",
        "leak_pair": "\u2022 \u201e{y}\u201c ist proportional zu {expr} (|r| = {r:.5f}).",
        "leak_ask": "Diese Eing\u00e4nge enthalten wahrscheinlich die Zielgr\u00f6\u00dfe (sie wird daraus "
                    "berechnet): Das Modell w\u00fcrde perfekt aussehen, w\u00e4re aber nutzlos.\n\n"
                    "Trotzdem fortfahren?",
        "decades_title": "Zielgr\u00f6\u00dfe \u00fcber mehrere Dekaden",
        "decades_ask": "\u201e{t}\u201c umfasst {d:.1f} Dekaden ({lo:.3g} bis {hi:.3g}). R\u00b2, RMSE und MAE "
                       "werden von den gr\u00f6\u00dften Werten dominiert und verbergen die Fehler bei den "
                       "kleinen.\n\nAuf log10({t}) trainieren? (empfohlen)\n\n"
                       "Ja: log10-Skala    Nein: Rohwerte    Abbrechen: stoppen",
        "log_used": "Zielgr\u00f6\u00dfen auf der log10-Skala angepasst; alle Metriken werden auf der "
                    "Originalskala berechnet.",
        "rel_note": "MAPE und R\u00b2 (log) sind relative Metriken: Sie gewichten kleine und gro\u00dfe Werte gleich.",
        "prog_group": "Gruppenvalidierung: {g} = {v}",
        "group_line": "Gruppenvalidierung (jeweils eine Stufe von \u201e{g}\u201c ausgelassen, {n} Stufen)",
        "pdf_diag": "Validierungsdiagnosen",
        "pdf_group": "Gruppenvalidierung \u2014 {g}",
        "pdf_leak_ignored": "Vor dem Training angezeigte und ignorierte Leakage-Warnung:",
        "log_nonpositive": "log10 nicht m\u00f6glich: \u201e{t}\u201c enth\u00e4lt Null- oder negative Werte.",
    },
    "zh": {
        "log_check": "\u5728 log10(y) \u4e0a\u8bad\u7ec3\uff08\u8de8\u8d8a\u591a\u4e2a\u6570\u91cf\u7ea7\u7684\u76ee\u6807\uff09",
        "leak_title": "\u53ef\u80fd\u5b58\u5728\u76ee\u6807\u6cc4\u6f0f",
        "leak_single": "\u2022 \u201c{x}\u201d \u51e0\u4e4e\u5b8c\u5168\u590d\u73b0 \u201c{y}\u201d\uff08|r| = {r:.4f}\uff09\u3002",
        "leak_pair": "\u2022 \u201c{y}\u201d \u4e0e {expr} \u6210\u6b63\u6bd4\uff08|r| = {r:.5f}\uff09\u3002",
        "leak_ask": "\u8fd9\u4e9b\u8f93\u5165\u5f88\u53ef\u80fd\u5305\u542b\u76ee\u6807\uff08\u76ee\u6807\u7531\u5b83\u4eec\u8ba1\u7b97\u5f97\u51fa\uff09\uff1a\u6a21\u578b\u770b\u8d77\u6765\u5b8c\u7f8e\uff0c\u4f46\u5b9e\u9645\u4e0a\u65e0\u7528\u3002\n\n\u4ecd\u7136\u7ee7\u7eed\u5417\uff1f",
        "decades_title": "\u76ee\u6807\u8de8\u8d8a\u591a\u4e2a\u6570\u91cf\u7ea7",
        "decades_ask": "\u201c{t}\u201d \u8de8\u8d8a {d:.1f} \u4e2a\u6570\u91cf\u7ea7\uff08{lo:.3g} \u81f3 {hi:.3g}\uff09\u3002R\u00b2\u3001RMSE \u548c MAE \u7531\u6700\u5927\u503c\u4e3b\u5bfc\uff0c"
                       "\u4f1a\u63a9\u76d6\u5c0f\u503c\u4e0a\u7684\u8bef\u5dee\u3002\n\n\u662f\u5426\u5728 log10({t}) \u4e0a\u8bad\u7ec3\uff1f\uff08\u63a8\u8350\uff09\n\n"
                       "\u662f\uff1alog10 \u5c3a\u5ea6    \u5426\uff1a\u539f\u59cb\u503c    \u53d6\u6d88\uff1a\u505c\u6b62",
        "log_used": "\u76ee\u6807\u5728 log10 \u5c3a\u5ea6\u4e0a\u62df\u5408\uff1b\u6240\u6709\u6307\u6807\u5747\u5728\u539f\u59cb\u5c3a\u5ea6\u4e0a\u8ba1\u7b97\u3002",
        "rel_note": "MAPE \u548c R\u00b2 (log) \u662f\u76f8\u5bf9\u6307\u6807\uff1a\u5bf9\u5927\u503c\u548c\u5c0f\u503c\u8d4b\u4e88\u76f8\u540c\u6743\u91cd\u3002",
        "prog_group": "\u5206\u7ec4\u9a8c\u8bc1\uff1a{g} = {v}",
        "group_line": "\u5206\u7ec4\u9a8c\u8bc1\uff08\u6bcf\u6b21\u7559\u51fa \u201c{g}\u201d \u7684\u4e00\u4e2a\u6c34\u5e73\uff0c\u5171 {n} \u4e2a\u6c34\u5e73\uff09",
        "pdf_diag": "\u9a8c\u8bc1\u8bca\u65ad",
        "pdf_group": "\u5206\u7ec4\u9a8c\u8bc1 \u2014 {g}",
        "pdf_leak_ignored": "\u8bad\u7ec3\u524d\u663e\u793a\u4f46\u88ab\u5ffd\u7565\u7684\u76ee\u6807\u6cc4\u6f0f\u8b66\u544a\uff1a",
        "log_nonpositive": "\u65e0\u6cd5\u53d6 log10\uff1a\u201c{t}\u201d \u542b\u6709\u96f6\u6216\u8d1f\u503c\u3002",
    },
    "ja": {
        "log_check": "log10(y) \u3067\u5b66\u7fd2\uff08\u8907\u6570\u6841\u306b\u308f\u305f\u308b\u76ee\u7684\u5909\u6570\uff09",
        "leak_title": "\u76ee\u7684\u5909\u6570\u306e\u30ea\u30fc\u30af\u306e\u53ef\u80fd\u6027",
        "leak_single": "\u2022\u300c{x}\u300d\u306f\u300c{y}\u300d\u3092\u307b\u307c\u5b8c\u5168\u306b\u518d\u73fe\u3057\u3066\u3044\u307e\u3059\uff08|r| = {r:.4f}\uff09\u3002",
        "leak_pair": "\u2022\u300c{y}\u300d\u306f {expr} \u306b\u6bd4\u4f8b\u3057\u3066\u3044\u307e\u3059\uff08|r| = {r:.5f}\uff09\u3002",
        "leak_ask": "\u3053\u308c\u3089\u306e\u5165\u529b\u306b\u306f\u76ee\u7684\u5909\u6570\u304c\u542b\u307e\u308c\u3066\u3044\u308b\u53ef\u80fd\u6027\u304c\u3042\u308a\u307e\u3059\uff08\u76ee\u7684\u5909\u6570\u306f\u305d\u308c\u3089\u304b\u3089\u8a08\u7b97\u3055\u308c\u307e\u3059\uff09\u3002"
                    "\u30e2\u30c7\u30eb\u306f\u5b8c\u74a7\u306b\u898b\u3048\u307e\u3059\u304c\u3001\u5b9f\u969b\u306b\u306f\u5f79\u306b\u7acb\u3061\u307e\u305b\u3093\u3002\n\n\u305d\u308c\u3067\u3082\u7d9a\u884c\u3057\u307e\u3059\u304b\uff1f",
        "decades_title": "\u8907\u6570\u6841\u306b\u308f\u305f\u308b\u76ee\u7684\u5909\u6570",
        "decades_ask": "\u300c{t}\u300d\u306f {d:.1f} \u6841\u306b\u308f\u305f\u308a\u307e\u3059\uff08{lo:.3g}\u301c{hi:.3g}\uff09\u3002R\u00b2\u3001RMSE\u3001MAE \u306f\u6700\u5927\u5024\u306b\u652f\u914d\u3055\u308c\u3001"
                       "\u5c0f\u3055\u3044\u5024\u306e\u8aa4\u5dee\u304c\u96a0\u308c\u307e\u3059\u3002\n\nlog10({t}) \u3067\u5b66\u7fd2\u3057\u307e\u3059\u304b\uff1f\uff08\u63a8\u5968\uff09\n\n"
                       "\u306f\u3044\uff1alog10 \u30b9\u30b1\u30fc\u30eb    \u3044\u3044\u3048\uff1a\u5143\u306e\u5024    \u30ad\u30e3\u30f3\u30bb\u30eb\uff1a\u4e2d\u6b62",
        "log_used": "\u76ee\u7684\u5909\u6570\u306f log10 \u30b9\u30b1\u30fc\u30eb\u3067\u5b66\u7fd2\u3057\u307e\u3057\u305f\u3002\u3059\u3079\u3066\u306e\u6307\u6a19\u306f\u5143\u306e\u30b9\u30b1\u30fc\u30eb\u3067\u8a08\u7b97\u3057\u3066\u3044\u307e\u3059\u3002",
        "rel_note": "MAPE \u3068 R\u00b2 (log) \u306f\u76f8\u5bfe\u6307\u6a19\u3067\u3001\u5c0f\u3055\u3044\u5024\u3068\u5927\u304d\u3044\u5024\u3092\u540c\u3058\u91cd\u307f\u3067\u6271\u3044\u307e\u3059\u3002",
        "prog_group": "\u30b0\u30eb\u30fc\u30d7\u691c\u8a3c\uff1a{g} = {v}",
        "group_line": "\u30b0\u30eb\u30fc\u30d7\u691c\u8a3c\uff08\u300c{g}\u300d\u306e\u6c34\u6e96\u3092 1 \u3064\u305a\u3064\u9664\u5916\u3001{n} \u6c34\u6e96\uff09",
        "pdf_diag": "\u691c\u8a3c\u306e\u8a3a\u65ad",
        "pdf_group": "\u30b0\u30eb\u30fc\u30d7\u691c\u8a3c \u2014 {g}",
        "pdf_leak_ignored": "\u5b66\u7fd2\u524d\u306b\u8868\u793a\u3055\u308c\u7121\u8996\u3055\u308c\u305f\u76ee\u7684\u5909\u6570\u30ea\u30fc\u30af\u306e\u8b66\u544a\uff1a",
        "log_nonpositive": "log10 \u306f\u4f7f\u3048\u307e\u305b\u3093\uff1a\u300c{t}\u300d\u306b\u30bc\u30ed\u307e\u305f\u306f\u8ca0\u306e\u5024\u304c\u542b\u307e\u308c\u3066\u3044\u307e\u3059\u3002",
    },
    "ko": {
        "log_check": "log10(y)\ub85c \ud559\uc2b5 (\uc5ec\ub7ec \uc790\ub9bf\uc218\uc5d0 \uac78\uce5c \ubaa9\ud45c \ubcc0\uc218)",
        "leak_title": "\ubaa9\ud45c \ubcc0\uc218 \ub204\ucd9c \uac00\ub2a5\uc131",
        "leak_single": "\u2022 \"{x}\"\uc774(\uac00) \"{y}\"\ub97c(\ub97c) \uac70\uc758 \uc815\ud655\ud788 \uc7ac\ud604\ud569\ub2c8\ub2e4 (|r| = {r:.4f}).",
        "leak_pair": "\u2022 \"{y}\"\uc740(\ub294) {expr}\uc5d0 \ube44\ub840\ud569\ub2c8\ub2e4 (|r| = {r:.5f}).",
        "leak_ask": "\uc774 \uc785\ub825\uc5d0\ub294 \ubaa9\ud45c \ubcc0\uc218\uac00 \ud3ec\ud568\ub418\uc5b4 \uc788\uc744 \uac00\ub2a5\uc131\uc774 \ud07d\ub2c8\ub2e4 (\ubaa9\ud45c \ubcc0\uc218\uac00 \uc774\ub4e4\ub85c\ubd80\ud130 \uacc4\uc0b0\ub428). "
                    "\ubaa8\ub378\uc740 \uc644\ubcbd\ud574 \ubcf4\uc774\uc9c0\ub9cc \uc2e4\uc81c\ub85c\ub294 \uc4f8\ubaa8\uac00 \uc5c6\uc2b5\ub2c8\ub2e4.\n\n\uadf8\ub798\ub3c4 \uacc4\uc18d\ud560\uae4c\uc694?",
        "decades_title": "\uc5ec\ub7ec \uc790\ub9bf\uc218\uc5d0 \uac78\uce5c \ubaa9\ud45c \ubcc0\uc218",
        "decades_ask": "\"{t}\"\uc740(\ub294) {d:.1f}\uc790\ub9bf\uc218\uc5d0 \uac78\uccd0 \uc788\uc2b5\ub2c8\ub2e4 ({lo:.3g} ~ {hi:.3g}). R\u00b2, RMSE, MAE\ub294 "
                       "\uac00\uc7a5 \ud070 \uac12\uc5d0 \uc9c0\ubc30\ub418\uc5b4 \uc791\uc740 \uac12\uc758 \uc624\ucc28\ub97c \uac00\ub9bd\ub2c8\ub2e4.\n\nlog10({t})\ub85c \ud559\uc2b5\ud560\uae4c\uc694? (\uad8c\uc7a5)\n\n"
                       "\uc608: log10 \ucc99\ub3c4    \uc544\ub2c8\uc624: \uc6d0\ub798 \uac12    \ucde8\uc18c: \uc911\uc9c0",
        "log_used": "\ubaa9\ud45c \ubcc0\uc218\ub294 log10 \ucc99\ub3c4\ub85c \ud559\uc2b5\ud588\uc73c\uba70, \ubaa8\ub4e0 \uc9c0\ud45c\ub294 \uc6d0\ub798 \ucc99\ub3c4\uc5d0\uc11c \uacc4\uc0b0\ub418\uc5c8\uc2b5\ub2c8\ub2e4.",
        "rel_note": "MAPE\uc640 R\u00b2 (log)\ub294 \uc0c1\ub300 \uc9c0\ud45c\ub85c, \uc791\uc740 \uac12\uacfc \ud070 \uac12\uc5d0 \uac19\uc740 \uac00\uc911\uce58\ub97c \ub451\ub2c8\ub2e4.",
        "prog_group": "\uadf8\ub8f9 \uac80\uc99d: {g} = {v}",
        "group_line": "\uadf8\ub8f9 \uac80\uc99d (\"{g}\" \uc218\uc900\uc744 \ud558\ub098\uc529 \uc81c\uc678, {n}\uac1c \uc218\uc900)",
        "pdf_diag": "\uac80\uc99d \uc9c4\ub2e8",
        "pdf_group": "\uadf8\ub8f9 \uac80\uc99d \u2014 {g}",
        "pdf_leak_ignored": "\ud559\uc2b5 \uc804 \ud45c\uc2dc\ub418\uc5c8\uc73c\ub098 \ubb34\uc2dc\ub41c \ubaa9\ud45c \ubcc0\uc218 \ub204\ucd9c \uacbd\uace0:",
        "log_nonpositive": "log10 \ubd88\uac00: \"{t}\"\uc5d0 0 \ub610\ub294 \uc74c\uc218 \uac12\uc774 \uc788\uc2b5\ub2c8\ub2e4.",
    },
}
for _lang, _entries in _DIAG_TRANSLATIONS.items():
    TRANSLATIONS[_lang].update(_entries)

_GROUP_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "group_warn": "⚠ “{t}”: leave-one-group-out RMSE = {rg:.4g}, {f:.1f}× the "
                      "random {k}-fold CV RMSE ({rr:.4g}). Rows of the same “{g}” level "
                      "fall on both sides of a random split, so random-split metrics "
                      "are optimistic for a level never measured.",
        "group_ok": "“{t}”: leave-one-group-out RMSE = {rg:.4g}, close to the random "
                    "{k}-fold CV RMSE ({rr:.4g}, {f:.1f}×): no sign of leakage between "
                    "“{g}” levels.",
        "rcv_line": "Random {k}-fold cross-validation (same model, rows shuffled, "
                    "out-of-fold predictions)",
        "group_hint": "Tip: {n} rows but only {u} distinct input combinations. Rows "
                      "sharing the same inputs (replicates) fall on both sides of a "
                      "random split, which makes its metrics optimistic. Declare a group "
                      "column that identifies them (not used as an input) to get a "
                      "leakage-safe split{cand}.",
        "group_hint_cand": " (candidate: {cols})",
        "cv_random": "Random cross-validation ({k} folds)",
        "cv_group": "Group cross-validation ({k} folds, “{g}”)",
        "prog_rcv": "Random cross-validation: fold {i}/{k}",
    },
    "fr": {
        "group_warn": "⚠ « {t} » : RMSE leave-one-group-out = {rg:.4g}, soit {f:.1f}× "
                      "celui de la validation croisée aléatoire à {k} folds ({rr:.4g}). "
                      "Des lignes d'un même niveau de « {g} » se retrouvent des deux "
                      "côtés d'un découpage aléatoire : ses métriques sont optimistes "
                      "pour un niveau jamais mesuré.",
        "group_ok": "« {t} » : RMSE leave-one-group-out = {rg:.4g}, proche de celui de "
                    "la validation croisée aléatoire à {k} folds ({rr:.4g}, {f:.1f}×) : "
                    "pas de signe de fuite entre niveaux de « {g} ».",
        "rcv_line": "Validation croisée aléatoire à {k} folds (même modèle, lignes "
                    "mélangées, prédictions hors pli)",
        "group_hint": "Conseil : {n} lignes mais seulement {u} combinaisons d'entrées "
                      "distinctes. Les lignes aux entrées identiques (répliques) se "
                      "retrouvent des deux côtés d'un découpage aléatoire, ce qui rend "
                      "ses métriques optimistes. Déclarez une colonne de groupe qui les "
                      "identifie (non utilisée comme entrée) pour un découpage sans "
                      "fuite{cand}.",
        "group_hint_cand": " (candidate : {cols})",
        "cv_random": "Validation croisée aléatoire ({k} folds)",
        "cv_group": "Validation croisée par groupe ({k} folds, « {g} »)",
        "prog_rcv": "Validation croisée aléatoire : fold {i}/{k}",
    },
    "es": {
        "p_group_col": "Columna de grupo (división sin fuga)",
        "group_none": "(ninguna)",
        "group_overlap": "La columna de grupo no puede ser también X o y.",
        "group_warn": "⚠ «{t}»: RMSE leave-one-group-out = {rg:.4g}, {f:.1f} veces el "
                      "RMSE de la validación cruzada aleatoria de {k} pliegues ({rr:.4g}). "
                      "Filas del mismo nivel de «{g}» quedan a ambos lados de una "
                      "división aleatoria: sus métricas son optimistas para un nivel "
                      "nunca medido.",
        "group_ok": "«{t}»: RMSE leave-one-group-out = {rg:.4g}, cercano al de la "
                    "validación cruzada aleatoria de {k} pliegues ({rr:.4g}, {f:.1f}×): "
                    "sin indicios de fuga entre niveles de «{g}».",
        "rcv_line": "Validación cruzada aleatoria de {k} pliegues (mismo modelo, filas "
                    "mezcladas, predicciones fuera del pliegue)",
        "group_hint": "Consejo: {n} filas pero solo {u} combinaciones de entradas "
                      "distintas. Las filas con entradas idénticas (réplicas) quedan a "
                      "ambos lados de una división aleatoria, lo que hace sus métricas "
                      "optimistas. Declare una columna de grupo que las identifique (no "
                      "usada como entrada) para una división sin fuga{cand}.",
        "group_hint_cand": " (candidata: {cols})",
        "cv_random": "Validación cruzada aleatoria ({k} pliegues)",
        "cv_group": "Validación cruzada por grupos ({k} pliegues, «{g}»)",
        "prog_rcv": "Validación cruzada aleatoria: pliegue {i}/{k}",
    },
    "de": {
        "p_group_col": "Gruppenspalte (leckfreie Aufteilung)",
        "group_none": "(keine)",
        "group_overlap": "Die Gruppenspalte darf nicht zugleich X oder y sein.",
        "group_warn": "⚠ „{t}“: Leave-One-Group-Out-RMSE = {rg:.4g}, das {f:.1f}-Fache "
                      "des RMSE der zufälligen {k}-fachen Kreuzvalidierung ({rr:.4g}). "
                      "Zeilen derselben Stufe von „{g}“ landen bei einer Zufallsaufteilung "
                      "auf beiden Seiten: deren Metriken sind für eine nie gemessene "
                      "Stufe zu optimistisch.",
        "group_ok": "„{t}“: Leave-One-Group-Out-RMSE = {rg:.4g}, nahe am RMSE der "
                    "zufälligen {k}-fachen Kreuzvalidierung ({rr:.4g}, {f:.1f}×): kein "
                    "Hinweis auf Leakage zwischen Stufen von „{g}“.",
        "rcv_line": "Zufällige {k}-fache Kreuzvalidierung (gleiches Modell, Zeilen "
                    "gemischt, Out-of-Fold-Vorhersagen)",
        "group_hint": "Tipp: {n} Zeilen, aber nur {u} verschiedene Eingabekombinationen. "
                      "Zeilen mit identischen Eingaben (Wiederholungen) landen bei einer "
                      "Zufallsaufteilung auf beiden Seiten, was deren Metriken zu "
                      "optimistisch macht. Geben Sie eine Gruppenspalte an, die sie "
                      "kennzeichnet (nicht als Eingabe verwendet), um leckfrei "
                      "aufzuteilen{cand}.",
        "group_hint_cand": " (Kandidat: {cols})",
        "cv_random": "Zufällige Kreuzvalidierung ({k} Folds)",
        "cv_group": "Gruppen-Kreuzvalidierung ({k} Folds, „{g}“)",
        "prog_rcv": "Zufällige Kreuzvalidierung: Fold {i}/{k}",
    },
    "zh": {
        "p_group_col": "分组列（无泄漏划分）",
        "group_none": "（无）",
        "group_overlap": "分组列不能同时作为 X 或 y。",
        "group_warn": "⚠ “{t}”：留一组验证 RMSE = {rg:.4g}，是随机 {k} 折交叉验证 RMSE"
                      "（{rr:.4g}）的 {f:.1f} 倍。同一 “{g}” 水平的行在随机划分中同时出现在"
                      "训练集和测试集中：对于从未测量过的水平，随机划分的指标过于乐观。",
        "group_ok": "“{t}”：留一组验证 RMSE = {rg:.4g}，与随机 {k} 折交叉验证 RMSE 相近"
                    "（{rr:.4g}，{f:.1f} 倍）：未发现 “{g}” 水平之间的泄漏迹象。",
        "rcv_line": "随机 {k} 折交叉验证（同一模型，行随机打乱，折外预测）",
        "group_hint": "提示：共 {n} 行，但只有 {u} 种不同的输入组合。输入相同的行（重复试样）"
                      "在随机划分中会同时出现在训练集和测试集中，使其指标过于乐观。请指定一个"
                      "标识这些行的分组列（不作为输入），以获得无泄漏的划分{cand}。",
        "group_hint_cand": "（候选：{cols}）",
        "cv_random": "随机交叉验证（{k} 折）",
        "cv_group": "分组交叉验证（{k} 折，“{g}”）",
        "prog_rcv": "随机交叉验证：第 {i}/{k} 折",
    },
    "ja": {
        "p_group_col": "グループ列（リークのない分割）",
        "group_none": "（なし）",
        "group_overlap": "グループ列を X または y として同時に使うことはできません。",
        "group_warn": "⚠「{t}」：Leave-One-Group-Out の RMSE = {rg:.4g} で、ランダム "
                      "{k} 分割交差検証の RMSE（{rr:.4g}）の {f:.1f} 倍です。同じ「{g}」"
                      "水準の行がランダム分割で学習側とテスト側の両方に入るため、未測定の"
                      "水準に対してはランダム分割の指標が楽観的になります。",
        "group_ok": "「{t}」：Leave-One-Group-Out の RMSE = {rg:.4g} は、ランダム {k} "
                    "分割交差検証の RMSE（{rr:.4g}、{f:.1f} 倍）に近い値です。「{g}」"
                    "水準間のリークの兆候はありません。",
        "rcv_line": "ランダム {k} 分割交差検証（同じモデル、行をシャッフル、"
                    "アウトオブフォールド予測）",
        "group_hint": "ヒント：{n} 行ありますが、入力の組み合わせは {u} 通りしかありません。"
                      "入力が同一の行（繰り返し試験）はランダム分割で学習側とテスト側の"
                      "両方に入り、指標が楽観的になります。リークのない分割のため、それらを"
                      "識別するグループ列（入力には使わない）を指定してください{cand}。",
        "group_hint_cand": "（候補：{cols}）",
        "cv_random": "ランダム交差検証（{k} 分割）",
        "cv_group": "グループ交差検証（{k} 分割、「{g}」）",
        "prog_rcv": "ランダム交差検証：{i}/{k} 分割目",
    },
    "ko": {
        "p_group_col": "그룹 열 (누출 없는 분할)",
        "group_none": "(없음)",
        "group_overlap": "그룹 열은 X나 y로 동시에 사용할 수 없습니다.",
        "group_warn": "⚠ \"{t}\": Leave-One-Group-Out RMSE = {rg:.4g}로, 무작위 {k}-폴드 "
                      "교차 검증 RMSE({rr:.4g})의 {f:.1f}배입니다. 같은 \"{g}\" 수준의 "
                      "행이 무작위 분할에서 학습 세트와 테스트 세트 양쪽에 들어가므로, "
                      "측정되지 않은 수준에 대해서는 무작위 분할의 지표가 낙관적입니다.",
        "group_ok": "\"{t}\": Leave-One-Group-Out RMSE = {rg:.4g}로, 무작위 {k}-폴드 교차 "
                    "검증 RMSE({rr:.4g}, {f:.1f}배)와 비슷합니다. \"{g}\" 수준 간 누출 "
                    "징후가 없습니다.",
        "rcv_line": "무작위 {k}-폴드 교차 검증 (같은 모델, 행 섞기, 폴드 외 예측)",
        "group_hint": "팁: {n}행이지만 서로 다른 입력 조합은 {u}개뿐입니다. 입력이 같은 "
                      "행(반복 시험)은 무작위 분할에서 학습 세트와 테스트 세트 양쪽에 "
                      "들어가 지표를 낙관적으로 만듭니다. 누출 없는 분할을 위해 이들을 "
                      "식별하는 그룹 열(입력으로 사용하지 않음)을 지정하세요{cand}.",
        "group_hint_cand": " (후보: {cols})",
        "cv_random": "무작위 교차 검증 ({k}-폴드)",
        "cv_group": "그룹 교차 검증 ({k}-폴드, \"{g}\")",
        "prog_rcv": "무작위 교차 검증: {i}/{k} 폴드",
    },
}
for _lang, _entries in _GROUP_TRANSLATIONS.items():
    TRANSLATIONS[_lang].update(_entries)

_ENCODING_TRANSLATIONS: dict[str, dict[str, str]] = {
    "en": {
        "encoding_auto_desc": "One-hot for columns with up to 10 categories; "
                              "ordinal for binary columns and for columns "
                              "with many categories (names, identifiers).",
        "onehot_too_wide": "One-hot encoding would create {n} columns "
                           "(limit: {max}). Columns with the most "
                           "categories: {cols}.\n\nEach category becomes a "
                           "column, so text columns such as names or "
                           "identifiers cannot be one-hot encoded. Choose "
                           "“Auto” or “Ordinal”, or "
                           "remove these columns from the file.",
    },
    "fr": {
        "encoding_auto_desc": "One-hot pour les colonnes ayant jusqu'à 10 "
                              "catégories ; ordinal pour les colonnes "
                              "binaires et celles à nombreuses "
                              "catégories (noms, identifiants).",
        "onehot_too_wide": "L'encodage one-hot créerait {n} colonnes "
                           "(limite : {max}). Colonnes ayant le plus de "
                           "catégories : {cols}.\n\nChaque "
                           "catégorie devient une colonne : des colonnes "
                           "de texte comme des noms ou des identifiants ne "
                           "peuvent pas être encodées en one-hot. "
                           "Choisissez « Auto » ou « Ordinal "
                           "», ou retirez ces colonnes du fichier.",
    },
    "es": {
        "encoding_auto_desc": "One-hot para columnas con hasta 10 "
                              "categorías; ordinal para columnas binarias "
                              "y para las de muchas categorías (nombres, "
                              "identificadores).",
        "onehot_too_wide": "La codificación one-hot crearía {n} "
                           "columnas (límite: {max}). Columnas con más "
                           "categorías: {cols}.\n\nCada categoría se "
                           "convierte en una columna, por lo que columnas de "
                           "texto como nombres o identificadores no pueden "
                           "codificarse en one-hot. Elija «Auto» o "
                           "«Ordinal», o elimine estas columnas del "
                           "archivo.",
    },
    "de": {
        "encoding_auto_desc": "One-Hot für Spalten mit bis zu 10 "
                              "Kategorien; Ordinal für binäre Spalten "
                              "und für Spalten mit vielen Kategorien "
                              "(Namen, Kennungen).",
        "onehot_too_wide": "Die One-Hot-Kodierung würde {n} Spalten "
                           "erzeugen (Grenze: {max}). Spalten mit den meisten "
                           "Kategorien: {cols}.\n\nJede Kategorie wird zu "
                           "einer Spalte; Textspalten wie Namen oder Kennungen "
                           "können daher nicht One-Hot-kodiert werden. "
                           "Wählen Sie „Auto“ oder "
                           "„Ordinal“ oder entfernen Sie diese "
                           "Spalten aus der Datei.",
    },
    "zh": {
        "encoding_auto_desc": "类别数不超过 10 的列使用独热编码；"
                              "二值列和类别很多的列（姓名、标识符）"
                              "使用有序编码。",
        "onehot_too_wide": "独热编码将生成 {n} 列（上限：{max}）。"
                           "类别最多的列：{cols}。\n\n"
                           "每个类别都会变成一列，因此姓名或标识符"
                           "等文本列无法使用独热编码。请选择"
                           "“自动”或“有序”，或从文件中删除这些列。",
    },
    "ja": {
        "encoding_auto_desc": "カテゴリ数が 10 以下の列はワンホット、"
                              "2 値の列とカテゴリの多い列（名前・識別子）"
                              "は順序エンコード。",
        "onehot_too_wide": "ワンホットエンコードでは {n} 列になります"
                           "（上限：{max}）。カテゴリの多い列：{cols}。\n\n"
                           "各カテゴリが 1 列になるため、名前や識別子の"
                           "ようなテキスト列はワンホットにできません。"
                           "「自動」または「順序」を選ぶか、"
                           "これらの列をファイルから削除してください。",
    },
    "ko": {
        "encoding_auto_desc": "카테고리가 10개 이하인 열은 원-핫, "
                              "이진 열과 카테고리가 많은 열(이름, 식별자)은 "
                              "순서 인코딩.",
        "onehot_too_wide": "원-핫 인코딩을 하면 {n}개의 열이 생깁니다 "
                           "(한도: {max}). 카테고리가 가장 많은 열: {cols}.\n\n"
                           "각 카테고리가 하나의 열이 되므로 이름이나 "
                           "식별자 같은 텍스트 열은 원-핫 인코딩할 수 "
                           "없습니다. \"자동\" 또는 \"순서\"를 선택하거나 "
                           "파일에서 이 열들을 제거하세요.",
    },
}
for _lang, _entries in _ENCODING_TRANSLATIONS.items():
    TRANSLATIONS[_lang].update(_entries)


TRUE_TOKENS = {"1", "true", "yes", "y", "oui", "o", "vrai", "s\u00ed", "si",
               "ja", "wahr", "\u662f", "\u306f\u3044", "\uc608"}

PDF_CID_FONTS = {"zh": "STSong-Light", "ja": "HeiseiMin-W3",
                 "ko": "HYSMyeongJo-Medium"}

MPL_CJK_FONTS = {
    "zh": ["Microsoft YaHei", "SimHei", "PingFang SC", "Noto Sans CJK SC"],
    "ja": ["Yu Gothic", "Meiryo", "Hiragino Sans", "Noto Sans CJK JP"],
    "ko": ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR"],
}
_MPL_DEFAULT_SANS = list(matplotlib.rcParams["font.sans-serif"])


def tr(key: str, **kwargs) -> str:
    table = TRANSLATIONS.get(CURRENT_LANG, TRANSLATIONS["en"])
    text = table.get(key) or TRANSLATIONS["en"].get(key, key)
    return text.format(**kwargs) if kwargs else text


def apply_plot_fonts() -> None:
    matplotlib.rcParams["axes.unicode_minus"] = False
    fams = MPL_CJK_FONTS.get(CURRENT_LANG)
    if fams:
        matplotlib.rcParams["font.sans-serif"] = fams + _MPL_DEFAULT_SANS
    else:
        matplotlib.rcParams["font.sans-serif"] = _MPL_DEFAULT_SANS


def pdf_fonts() -> tuple[str, str]:
    cid = PDF_CID_FONTS.get(CURRENT_LANG)
    if cid:
        try:
            pdfmetrics.registerFont(UnicodeCIDFont(cid))
            return cid, cid
        except Exception:
            pass
    return "Helvetica", "Helvetica-Bold"


def set_language(code: str) -> None:
    global CURRENT_LANG
    if code in LANGUAGES:
        CURRENT_LANG = code
        apply_plot_fonts()


def load_config() -> None:
    global ICON_STYLE
    try:
        with open(CONFIG_PATH, encoding="utf-8") as f:
            data = json.load(f)
        set_language(data.get("language", DEFAULT_LANG))
        style = str(data.get("icon_style", "auto"))
        ICON_STYLE = style if style in ("auto", "emoji", "symbols",
                                        "text") else "auto"
    except Exception:
        set_language(DEFAULT_LANG)
        ICON_STYLE = "auto"


def save_config() -> None:
    try:
        with open(CONFIG_PATH, "w", encoding="utf-8") as f:
            json.dump({"language": CURRENT_LANG,
                       "icon_style": ICON_STYLE}, f)
    except Exception:
        pass



class BaseProgress:
    def __init__(self, total: float = 1.0):
        self.total = max(float(total), 1.0)
        self.done = 0.0

    def _paint(self, fraction: float, message: str | None = None) -> None:
        raise NotImplementedError

    def _pump(self) -> None:
        pass

    def set(self, fraction: float, message: str | None = None) -> None:
        fraction = min(max(float(fraction), 0.0), 1.0)
        self.done = fraction * self.total
        self._paint(fraction, message)
        self._pump()

    def step(self, message: str | None = None, inc: float = 1.0) -> None:
        self.done = min(self.done + inc, self.total)
        self._paint(self.done / self.total, message)
        self._pump()

    def run(self, func, *args, **kwargs):
        box: dict[str, object] = {}

        def worker():
            try:
                box["value"] = func(*args, **kwargs)
            except BaseException as exc:
                box["error"] = exc

        thread = threading.Thread(target=worker, daemon=True)
        thread.start()
        start = self.done / self.total
        span = min(1.0 / self.total, max(1.0 - start, 0.0))
        t0 = time.monotonic()
        while thread.is_alive():
            elapsed = time.monotonic() - t0
            self._paint(start + span * (1.0 - 1.0 / (1.0 + elapsed / 3.0)))
            self._pump()
            time.sleep(0.05)
        thread.join()
        if "error" in box:
            raise box["error"]
        return box.get("value")

    def close(self) -> None:
        pass


class NullProgress(BaseProgress):
    def _paint(self, fraction, message=None):
        pass

    def run(self, func, *args, **kwargs):
        return func(*args, **kwargs)


class ProgressDialog(BaseProgress):
    def __init__(self, master, title: str, total: float = 1.0):
        super().__init__(total)
        self._closed = False
        self.win = ctk.CTkToplevel(master)
        self.win.title(f"{APP_NAME} \u2014 {title}")
        self.win.geometry("430x150")
        self.win.resizable(False, False)
        self.win.protocol("WM_DELETE_WINDOW", lambda: None)

        ctk.CTkLabel(self.win, text=title,
                     font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", padx=20, pady=(20, 2))
        self._msg = ctk.CTkLabel(self.win, text="", anchor="w",
                                 text_color="gray")
        self._msg.pack(fill="x", padx=20)
        self._bar = ctk.CTkProgressBar(self.win, height=14,
                                       progress_color=ACCENT)
        self._bar.pack(fill="x", padx=20, pady=(12, 4))
        self._bar.set(0)
        self._pct = ctk.CTkLabel(self.win, text="0 %", anchor="e",
                                 font=ctk.CTkFont(size=11))
        self._pct.pack(fill="x", padx=20)

        self.win.transient(master)
        self.win.update_idletasks()
        self._center_on(master)
        try:
            self.win.grab_set()
        except Exception:
            pass
        self.win.lift()
        self._pump()

    def _center_on(self, master):
        try:
            x = (master.winfo_rootx()
                 + (master.winfo_width() - self.win.winfo_width()) // 2)
            y = (master.winfo_rooty()
                 + (master.winfo_height() - self.win.winfo_height()) // 3)
            self.win.geometry(f"+{max(x, 0)}+{max(y, 0)}")
        except Exception:
            pass

    def _paint(self, fraction, message=None):
        if self._closed:
            return
        self._bar.set(fraction)
        self._pct.configure(text=f"{fraction * 100:.0f} %")
        if message is not None:
            self._msg.configure(text=message)

    def _pump(self):
        if self._closed:
            return
        try:
            self.win.update()
        except Exception:
            pass

    def close(self):
        if self._closed:
            return
        self._closed = True
        try:
            self.win.grab_release()
        except Exception:
            pass
        self.win.destroy()


class InlineProgress(BaseProgress):
    def __init__(self, bar, label=None, total: float = 1.0):
        super().__init__(total)
        self.bar, self.label = bar, label
        self._paint(0.0)

    def _paint(self, fraction, message=None):
        try:
            self.bar.set(fraction)
            if message is not None and self.label is not None:
                self.label.configure(text=message)
        except Exception:
            pass

    def _pump(self):
        try:
            self.bar.update()
        except Exception:
            pass


@contextmanager
def progress_dialog(master, title: str, total: float = 1.0):
    dlg = ProgressDialog(master, title, total)
    try:
        yield dlg
    finally:
        dlg.close()




@dataclass
class Param:
    key: str
    label_key: str
    ptype: type
    default: object
    minv: float | None = None
    maxv: float | None = None
    allow_none: bool = False

    @property
    def label(self) -> str:
        return tr(self.label_key)

    def parse(self, raw: str):
        raw = (raw or "").strip().replace(",", ".")
        if raw == "":
            return None if self.allow_none else self.default
        if self.ptype is bool:
            return raw.lower() in TRUE_TOKENS
        try:
            value = self.ptype(float(raw)) if self.ptype is int else self.ptype(raw)
        except ValueError:
            raise ValueError(tr("val_invalid", label=self.label, raw=raw))
        if self.minv is not None and value < self.minv:
            raise ValueError(tr("val_min", label=self.label, v=self.minv))
        if self.maxv is not None and value > self.maxv:
            raise ValueError(tr("val_max", label=self.label, v=self.maxv))
        return value


COMMON_PARAMS = [
    Param("test_size", "p_test_size", float, 0.2, 0.05, 0.95),
    Param("random_state", "p_random_state", int, 42, 0, 2**32 - 1),
]


MODEL_SPECS: dict[str, dict] = {
    "Linear Regression": {
        "native_multioutput": False,
        "params": [
            Param("fit_intercept", "p_fit_intercept", bool, True),
            Param("positive", "p_positive", bool, False),
        ] + COMMON_PARAMS,
        "builder": lambda p: LinearRegression(
            fit_intercept=p["fit_intercept"],
            positive=p["positive"],
        ),
    },
    "Decision Tree": {
        "params": [
            Param("max_depth", "p_max_depth", int, None, 1, allow_none=True),
            Param("min_samples_split", "p_min_split", int, 2, 2),
            Param("min_samples_leaf", "p_min_leaf", int, 1, 1),
        ] + COMMON_PARAMS,
        "builder": lambda p: DecisionTreeRegressor(
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            random_state=p["random_state"],
        ),
    },
    "Random Forest": {
        "params": [
            Param("n_estimators", "p_n_estimators", int, 200, 1),
            Param("max_depth", "p_max_depth", int, None, 1, allow_none=True),
            Param("min_samples_split", "p_min_split", int, 2, 2),
            Param("min_samples_leaf", "p_min_leaf", int, 1, 1),
            Param("max_features", "p_max_features", float, 1.0, 0.01, 1.0),
            Param("bootstrap", "p_bootstrap", bool, True),
        ] + COMMON_PARAMS,
        "builder": lambda p: RandomForestRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            bootstrap=p["bootstrap"],
            random_state=p["random_state"],
            n_jobs=-1,
        ),
    },
    "Gradient Boosting": {
        "native_multioutput": False,
        "params": [
            Param("n_estimators", "p_n_estimators", int, 200, 1),
            Param("learning_rate", "p_learning_rate", float, 0.1, 1e-4, 1.0),
            Param("max_depth", "p_max_depth", int, 3, 1),
            Param("min_samples_split", "p_min_split", int, 2, 2),
            Param("min_samples_leaf", "p_min_leaf", int, 1, 1),
            Param("subsample", "p_subsample", float, 1.0, 0.05, 1.0),
            Param("max_features", "p_max_features", float, 1.0, 0.01, 1.0),
        ] + COMMON_PARAMS,
        "builder": lambda p: GradientBoostingRegressor(
            n_estimators=p["n_estimators"],
            learning_rate=p["learning_rate"],
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            subsample=p["subsample"],
            max_features=p["max_features"],
            random_state=p["random_state"],
        ),
    },
}

if XGB_AVAILABLE:
    MODEL_SPECS["XGBoost"] = {
        "native_multioutput": False,
        "params": [
            Param("n_estimators", "p_n_estimators", int, 200, 1),
            Param("max_depth", "p_max_depth", int, 6, 1),
            Param("learning_rate", "p_learning_rate", float, 0.05, 1e-4, 1.0),
            Param("subsample", "p_subsample", float, 0.8, 0.05, 1.0),
            Param("colsample_bytree", "p_colsample", float, 0.8, 0.05, 1.0),
            Param("reg_alpha", "p_reg_alpha", float, 0.0, 0.0),
            Param("reg_lambda", "p_reg_lambda", float, 1.0, 0.0),
        ] + COMMON_PARAMS,
        "builder": lambda p: XGBRegressor(
            n_estimators=p["n_estimators"],
            max_depth=p["max_depth"],
            learning_rate=p["learning_rate"],
            subsample=p["subsample"],
            colsample_bytree=p["colsample_bytree"],
            reg_alpha=p["reg_alpha"],
            reg_lambda=p["reg_lambda"],
            random_state=p["random_state"],
            n_jobs=-1,
            enable_categorical=True,
        ),
    }


ENCODING_AUTO = "auto"
ENCODING_ORDINAL = "ordinal"
ENCODING_ONEHOT = "onehot"
ENCODING_NATIVE = "native"
ENCODING_CHOICES = (ENCODING_AUTO, ENCODING_ORDINAL,
                    ENCODING_ONEHOT, ENCODING_NATIVE)
ONEHOT_MAX_CATEGORIES = 10


@dataclass
class ColumnEncodingInfo:
    method: str
    categories: list
    new_cols: list[str]


class ColumnEncoders:


    def __init__(self, method: str = ENCODING_AUTO):
        if method not in ENCODING_CHOICES:
            method = ENCODING_AUTO
        self.method = method
        self.infos: dict[str, ColumnEncodingInfo] = {}

    def _choose(self, n_cats: int) -> str:
        if self.method != ENCODING_AUTO:
            return self.method
        # One-hot only where it stays compact. Binary columns need a single
        # 0/1 column (ordinal), and high-cardinality text columns (names,
        # identifiers, ticket numbers...) would otherwise explode into
        # hundreds of features, so they are encoded as ordinal as well.
        if 2 < n_cats <= ONEHOT_MAX_CATEGORIES:
            return ENCODING_ONEHOT
        return ENCODING_ORDINAL

    def _plan(self, df: pd.DataFrame) -> dict[str, object]:
        """Decide, column by column, how each one will be encoded.

        Returns {column: ("numeric", series) | (method, s_str, cats)}.
        Nothing is materialised yet, so the width of the encoded table can
        be checked before any one-hot column is built.
        """
        plan: dict[str, object] = {}
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                plan[col] = ("numeric", s)
                continue
            coerced = pd.to_numeric(s, errors="coerce")
            filled = s.notna()
            if (not filled.any()
                    or coerced[filled].notna().mean() >= NUMERIC_MIN_FRAC):
                plan[col] = ("numeric", coerced)
                continue
            s_str = s.astype(str).where(s.notna(), "__missing__")
            cats = sorted(s_str.unique().tolist())
            plan[col] = (self._choose(len(cats)), s_str, cats)
        return plan

    @staticmethod
    def _width(plan: dict[str, object]) -> int:
        return sum(len(entry[2]) if entry[0] == ENCODING_ONEHOT else 1
                   for entry in plan.values())

    def _check_width(self, plan: dict[str, object]) -> None:
        width = self._width(plan)
        if width <= MAX_COLUMNS:
            return
        onehot = sorted(((col, len(entry[2])) for col, entry in plan.items()
                         if entry[0] == ENCODING_ONEHOT),
                        key=lambda item: item[1], reverse=True)
        if self.method == ENCODING_AUTO:
            # Auto mode never fails because of its own choices: demote the
            # widest one-hot columns to ordinal until the table fits.
            for col, _ in onehot:
                _, s_str, cats = plan[col]
                plan[col] = (ENCODING_ORDINAL, s_str, cats)
                if self._width(plan) <= MAX_COLUMNS:
                    return
            return
        if onehot:
            wide = [(c, n) for c, n in onehot if n > ONEHOT_MAX_CATEGORIES]
            worst = ", ".join(f"{c} ({n})" for c, n in (wide or onehot)[:5])
            raise ValueError(tr("onehot_too_wide", n=width, max=MAX_COLUMNS,
                                cols=worst))

    def fit_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        self.infos.clear()
        plan = self._plan(df)
        self._check_width(plan)
        cols: dict[str, pd.Series] = {}
        for col, entry in plan.items():
            method = entry[0]
            if method == "numeric":
                cols[col] = entry[1]
                continue
            _, s_str, cats = entry

            if method == ENCODING_ORDINAL:
                mapping = {c: float(i) for i, c in enumerate(cats)}
                cols[col] = s_str.map(mapping)
                self.infos[col] = ColumnEncodingInfo(method, cats, [col])

            elif method == ENCODING_NATIVE:
                cols[col] = pd.Categorical(s_str, categories=cats)
                self.infos[col] = ColumnEncodingInfo(method, cats, [col])

            elif method == ENCODING_ONEHOT:
                new_cols = []
                for c in cats:
                    name = f"{col}_{c}"
                    base, k = name, 1
                    while name in cols or name in plan:
                        name = f"{base}_{k}"
                        k += 1
                    new_cols.append(name)
                    cols[name] = (s_str == c).astype(float)
                self.infos[col] = ColumnEncodingInfo(method, cats, new_cols)

        return pd.DataFrame(cols, index=df.index)


class FeaturePreprocessor(BaseEstimator, TransformerMixin):


    def __init__(self, use_native_cat: bool = False):
        self.use_native_cat = use_native_cat

    def fit(self, X, y=None):
        self.cat_cols_ = [c for c in X.columns
                          if X[c].dtype.name == "category"]
        self.num_cols_ = [c for c in X.columns if c not in self.cat_cols_]
        self.categories_ = {c: list(X[c].cat.categories)
                            for c in self.cat_cols_}
        self.num_scaler_ = (StandardScaler().fit(X[self.num_cols_])
                            if self.num_cols_ else None)
        return self

    def transform(self, X):
        X = X.copy()
        if self.num_scaler_ is not None:
            X[self.num_cols_] = self.num_scaler_.transform(X[self.num_cols_])
        if self.cat_cols_ and not self.use_native_cat:
            for c in self.cat_cols_:
                if X[c].dtype.name == "category":
                    X[c] = X[c].cat.codes.astype(float)
                else:
                    X[c] = pd.to_numeric(X[c], errors="coerce")
        return X

    def fit_transform(self, X, y=None, **kwargs):
        return self.fit(X, y).transform(X)


MAX_COLUMNS = 500


def _sniff_sep(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            sample = f.read(16384)
    except Exception:
        return ","
    lines = [ln for ln in sample.splitlines() if ln.strip()][:20]
    if not lines:
        return ","
    for sep in ("\t", ";", ",", "|"):
        counts = [ln.count(sep) for ln in lines]
        if counts[0] > 0 and len(set(counts)) == 1:
            return sep
    if all(len(ln.split()) > 1 for ln in lines):
        return r"\s+"
    return ","


def _looks_like_data_header(df: pd.DataFrame) -> bool:
    if df is None or df.shape[1] == 0:
        return False
    try:
        pd.to_numeric(pd.Series(list(df.columns)), errors="raise")
        return True
    except (ValueError, TypeError):
        pass
    if df.shape[1] == 1 and len(str(df.columns[0]).split()) > 1:
        return True
    return False



LEAK_R = 0.999
DECADES_WARN = 2.0
CV_FOLDS = 5
GROUP_GAP_FACTOR = 1.5
REPLICATE_MAX_UNIQUE_FRAC = 0.8
NUMERIC_MIN_FRAC = 0.95


def _pow10(z):

    return np.power(10.0, z)


def _alias_legacy_pickle_names() -> None:
    """Let .arborml files saved by the standalone script (python ArborML.py)
    be loaded by the installed package.

    Those files reference ``__main__.FeaturePreprocessor`` and
    ``__main__._pow10``; once ArborML runs from the ``arborml`` package these
    names live in ``arborml.app``, so they are exposed on ``__main__`` too.
    """
    main_mod = sys.modules.get("__main__")
    if main_mod is None:
        return
    for name, obj in (("FeaturePreprocessor", FeaturePreprocessor),
                      ("_pow10", _pow10)):
        if not hasattr(main_mod, name):
            setattr(main_mod, name, obj)


def _base_estimator(est):

    return est.regressor_ if isinstance(est, TransformedTargetRegressor) else est


def detect_leakage(df: pd.DataFrame, x_cols: list[str],
                   y_cols: list[str]) -> list[str]:
    lines = []

    def numeric(c):
        s = df[c]
        return (pd.api.types.is_numeric_dtype(s)
                and not pd.api.types.is_bool_dtype(s))


    num = [c for c in x_cols if numeric(c) and df[c].nunique() > 2]
    for t in y_cols:
        if not numeric(t):
            continue
        y = df[t].to_numpy(float)
        if np.std(y) == 0:
            continue
        y_pos = bool((y > 0).all())
        pos = [c for c in num if y_pos and (df[c] > 0).all()]
        for c in num:
            x = df[c].to_numpy(float)
            if np.std(x) == 0:
                continue
            r = abs(np.corrcoef(x, y)[0, 1])
            if c in pos:
                r = max(r, abs(np.corrcoef(np.log(x), np.log(y))[0, 1]))
            if r > LEAK_R:
                lines.append(tr("leak_single", x=c, y=t, r=r))
        ly = np.log(y) if y_pos else None
        for i, a in enumerate(pos):
            for b in pos[i + 1:]:
                la = np.log(df[a].to_numpy(float))
                lb = np.log(df[b].to_numpy(float))
                for expr, z in ((f"{a} / {b}", la - lb),
                                (f"{b} / {a}", lb - la),
                                (f"{a} \u00d7 {b}", la + lb)):
                    if np.std(z) > 0:
                        r = abs(np.corrcoef(z, ly)[0, 1])
                        if r > LEAK_R:
                            lines.append(tr("leak_pair", y=t, expr=expr, r=r))
                            break
    return lines


def target_decades(values) -> float | None:
    v = np.asarray(values, float)
    if len(v) == 0 or (v <= 0).any():
        return None
    return float(np.log10(v.max() / v.min()))


def replicate_summary(df: pd.DataFrame, x_cols: list[str]) -> tuple[int, int]:
    return len(df), int(len(df[x_cols].astype(str).drop_duplicates()))


def candidate_group_columns(df: pd.DataFrame, x_cols: list[str],
                            y_cols: list[str]) -> list[str]:
    key = df[x_cols].astype(str).agg("␟".join, axis=1)
    out = []
    for c in df.columns:
        if c in x_cols or c in y_cols:
            continue
        n_levels = df[c].nunique()
        if 2 <= n_levels < len(df) and key.groupby(df[c]).nunique().max() == 1:
            out.append(c)
    return out



class DataManager:
    def __init__(self):
        self.df: pd.DataFrame | None = None
        self.source_name: str = ""
        self.dropped_rows: int = 0
        self.dropped_cols: int = 0
        self.encoders: ColumnEncoders = ColumnEncoders(ENCODING_AUTO)

    @property
    def loaded(self) -> bool:
        return self.df is not None and not self.df.empty

    @property
    def has_dropped(self) -> bool:
        return bool(self.dropped_rows or self.dropped_cols)

    @property
    def cleaning_note(self) -> str:
        if not self.has_dropped:
            return ""
        return tr("data_cleaned", r=self.dropped_rows, c=self.dropped_cols)

    @staticmethod
    def needs_separator(path: str) -> bool:
        return os.path.splitext(path)[1].lower() in (".csv", ".dat", ".txt")

    def load(self, path: str, parent=None, sep: str | None = None,
             progress: BaseProgress | None = None,
             encoding: str = ENCODING_AUTO) -> None:
        prog = progress or NullProgress()
        ext = os.path.splitext(path)[1].lower()

        def read_frame() -> pd.DataFrame:
            if ext in (".xlsx", ".xls"):
                return pd.read_excel(path)
            if ext in (".txt", ".csv", ".dat"):
                if sep is not None and sep.strip() != "":
                    s = sep
                    s = "\t" if s.lower() in ("tab", "\\t") else s
                else:
                    s = _sniff_sep(path)
                engine = "python" if s == r"\s+" else "c"
                df = pd.read_csv(path, sep=s, engine=engine)
                if _looks_like_data_header(df):
                    df = pd.read_csv(path, sep=s, engine=engine,
                                     header=None)
                return df
            raise ValueError(tr("bad_format", ext=ext))

        prog.step(tr("prog_read"))
        df = prog.run(read_frame)
        prog.step(tr("prog_clean"))

        n_rows_in = len(df)
        df.columns = [str(c) for c in df.columns]

        # Checked on the raw file: a huge column count here means the
        # separator was not recognised. A table that only becomes too wide
        # after one-hot encoding gets its own message (onehot_too_wide).
        if df.shape[1] > MAX_COLUMNS:
            raise ValueError(tr("too_many_cols", n=df.shape[1]))

        encoders = ColumnEncoders(encoding)
        df = prog.run(encoders.fit_transform, df)

        cols_before = df.shape[1]
        df = df.dropna(axis=1, how="all")
        dropped_cols = cols_before - df.shape[1]

        df = df.dropna(axis=0, how="any")
        dropped_rows = n_rows_in - len(df)

        if df.empty:
            raise ValueError(tr("no_numeric"))

        self.df = df.reset_index(drop=True)
        self.source_name = os.path.basename(path)
        self.dropped_rows, self.dropped_cols = dropped_rows, dropped_cols
        self.encoders = encoders
        if self.has_dropped:
            logger.warning("%s : %s", self.source_name, self.cleaning_note)

    def rename(self, mapping: dict[str, str]) -> None:
        self.df = self.df.rename(columns=mapping)

    def to_json(self, path: str) -> None:
        payload = {
            "app": f"{APP_NAME} {APP_VERSION}",
            "source": self.source_name,
            "columns": list(self.df.columns),
            "values": self.df.astype(object).where(
                self.df.notna(), None).to_dict(orient="list"),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2, default=str)

    def from_json(self, path: str) -> None:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self.df = pd.DataFrame(payload["values"])[payload["columns"]]
        self.source_name = payload.get("source", os.path.basename(path))
        self.dropped_rows = self.dropped_cols = 0
        self.encoders = ColumnEncoders(ENCODING_AUTO)



METRIC_COLS = ["R\u00b2", "RMSE", "MSE", "MAE", "MAPE (%)", "R\u00b2 (log)"]
METRIC_FORMATS = {"R\u00b2": "{:.4f}", "RMSE": "{:.4g}",
                  "MSE": "{:.4g}", "MAE": "{:.4g}",
                  "MAPE (%)": "{:.2f}", "R\u00b2 (log)": "{:.4f}"}


def format_metric(name: str, value) -> str:
    return METRIC_FORMATS.get(name, "{:.4g}").format(float(value))


def metrics_caption(scores) -> str:
    return "\n".join(f"{name:<4} = {format_metric(name, scores[name])}"
                     for name in METRIC_COLS if name in scores)


def metrics_line(scores, sep: str = "   ") -> str:
    return sep.join(f"{name} = {format_metric(name, scores[name])}"
                    for name in METRIC_COLS if name in scores)


def ensure_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    m = metrics.copy()
    if "RMSE" not in m.columns and "MSE" in m.columns:
        m["RMSE"] = np.sqrt(m["MSE"].astype(float))
    ordered = [c for c in METRIC_COLS if c in m.columns]
    return m[ordered + [c for c in m.columns if c not in ordered]]



@dataclass
class TrainedModel:
    name: str
    estimator: object
    scaler: FeaturePreprocessor
    x_cols: list[str]
    y_cols: list[str]
    params: dict
    metrics: pd.DataFrame
    pred_figs: list[plt.Figure] = field(default_factory=list)
    importance: pd.Series | None = None
    cv_mean: float | None = None
    cv_std: float | None = None
    cv_rmse_mean: float | None = None
    cv_rmse_std: float | None = None
    shap_figs: list[tuple[str, plt.Figure]] = field(default_factory=list)
    log_target: bool = False
    group_col: str | None = None
    group_levels: int | None = None
    group_metrics: pd.DataFrame | None = None
    diagnostics: list[str] = field(default_factory=list)
    cv_scheme: str | None = None        # "random" ou "group"
    cv_folds: int | None = None
    random_cv_metrics: pd.DataFrame | None = None

    def cv_label(self) -> str:
        
        if self.cv_scheme == "group":
            return tr("cv_group", k=self.cv_folds or CV_FOLDS,
                      g=self.group_col or "")
        if self.cv_scheme == "random":
            return tr("cv_random", k=self.cv_folds or CV_FOLDS)
        return tr("cv_line")    

    def close_figures(self) -> None:
        
        close_figures(self.pred_figs)
        close_figures(fig for _, fig in self.shap_figs)
        self.pred_figs.clear()
        self.shap_figs.clear()

    def save(self, path: str) -> None:
        joblib.dump({
            "app": f"{APP_NAME} {APP_VERSION}",
            "name": self.name,
            "estimator": self.estimator,
            "scaler": self.scaler,
            "x_cols": self.x_cols,
            "y_cols": self.y_cols,
            "params": self.params,
            "metrics": self.metrics,
            "cv_mean": self.cv_mean,
            "cv_std": self.cv_std,
            "cv_rmse_mean": self.cv_rmse_mean,
            "cv_rmse_std": self.cv_rmse_std,
            "log_target": self.log_target,
            "group_col": self.group_col,
            "group_levels": self.group_levels,
            "group_metrics": self.group_metrics,
            "diagnostics": self.diagnostics,
            "cv_scheme": self.cv_scheme,
            "cv_folds": self.cv_folds,
            "random_cv_metrics": self.random_cv_metrics,
        }, path)

    @classmethod
    def load(cls, path: str) -> "TrainedModel":
        _alias_legacy_pickle_names()
        d = joblib.load(path)
        return cls(d["name"], d["estimator"], d["scaler"], d["x_cols"],
                   d["y_cols"], d["params"], ensure_metrics(d["metrics"]),
                   cv_mean=d.get("cv_mean"), cv_std=d.get("cv_std"),
                   cv_rmse_mean=d.get("cv_rmse_mean"),
                   cv_rmse_std=d.get("cv_rmse_std"),
                   log_target=d.get("log_target", False),
                   group_col=d.get("group_col"),
                   group_levels=d.get("group_levels"),
                   group_metrics=d.get("group_metrics"),
                   diagnostics=d.get("diagnostics", []),
                   cv_scheme=d.get("cv_scheme"),
                   cv_folds=d.get("cv_folds"),
                   random_cv_metrics=d.get("random_cv_metrics"))

    def predict(self, values) -> np.ndarray:
        if isinstance(values, dict):
            row = {c: values.get(c, "") for c in self.x_cols}
        else:
            row = {c: v for c, v in zip(self.x_cols, values)}
        df = pd.DataFrame([row])

        if hasattr(self.scaler, "cat_cols_"):
            for c in self.scaler.cat_cols_:
                if c in df.columns:
                    cats = self.scaler.categories_.get(c, [])
                    df[c] = pd.Categorical(df[c].astype(str),
                                           categories=cats)

        for c in df.columns:
            if df[c].dtype.name != "category":
                df[c] = pd.to_numeric(df[c], errors="coerce")

        X = self.scaler.transform(df[self.x_cols])
        return np.atleast_2d(self.estimator.predict(X))[0]




class MLEngine:
    @staticmethod
    def _build_estimator(model_name: str, params: dict, n_targets: int):
        est = MODEL_SPECS[model_name]["builder"](params)
        if n_targets > 1 and not MODEL_SPECS[model_name].get(
                "native_multioutput", True):
            est = MultiOutputRegressor(est)
        if params.get("log_target"):
            est = TransformedTargetRegressor(regressor=est, func=np.log10,
                                             inverse_func=_pow10,
                                             check_inverse=False)
        return est

    @staticmethod
    def score(true, pred) -> dict[str, float]:
        mse = float(mean_squared_error(true, pred))
        out = {"R\u00b2": float(r2_score(true, pred)),
               "RMSE": float(np.sqrt(mse)),
               "MSE": mse,
               "MAE": float(mean_absolute_error(true, pred))}
        true_a, pred_a = np.asarray(true, float), np.asarray(pred, float)
        if len(true_a) > 1 and (true_a > 0).all():
            out["MAPE (%)"] = float(100 * np.mean(np.abs(pred_a - true_a) / true_a))
            clipped = np.clip(pred_a, true_a.min() * 1e-3, None)
            out["R\u00b2 (log)"] = float(r2_score(np.log10(true_a),
                                                  np.log10(clipped)))
        return out

    @staticmethod
    def n_steps(y_cols: list[str], do_cv: bool = False,
                do_shap: bool = False, n_group_levels: int = 0) -> int:
        n = len(y_cols)
        
        return (3 + n + (1 if do_cv else 0)
                + (n if do_shap and SHAP_AVAILABLE else 0) + n_group_levels
                + (CV_FOLDS if n_group_levels else 0))

    @staticmethod
    def train(df: pd.DataFrame, x_cols: list[str], y_cols: list[str],
              model_name: str, params: dict, do_cv: bool = False,
              do_shap: bool = False, group_col: str | None = None,
              progress: BaseProgress | None = None) -> TrainedModel:
        prog = progress or NullProgress()
        pending_figs: list[plt.Figure] = []
        model: TrainedModel | None = None
        try:
            prog.step(tr("prog_prepare"))
            X, y = df[x_cols], df[y_cols]

            groups = df[group_col].values if group_col else None
            if groups is not None:
                splitter = GroupShuffleSplit(
                    n_splits=1, test_size=params["test_size"],
                    random_state=params["random_state"])
                train_idx, test_idx = next(splitter.split(X, y, groups))
                X_tr, X_te = X.iloc[train_idx], X.iloc[test_idx]
                y_tr, y_te = y.iloc[train_idx], y.iloc[test_idx]
            else:
                X_tr, X_te, y_tr, y_te = train_test_split(
                    X, y, test_size=params["test_size"],
                    random_state=params["random_state"])

            use_native = (model_name == "XGBoost")
            scaler = FeaturePreprocessor(use_native_cat=use_native)
            X_tr_s = scaler.fit_transform(X_tr)
            X_te_s = scaler.transform(X_te)

            est = MLEngine._build_estimator(model_name, params, len(y_cols))
            prog.step(tr("prog_fit"))
            prog.run(est.fit,
                     X_tr_s, y_tr.values if len(y_cols) > 1
                     else y_tr.values.ravel())

            y_pred = np.atleast_2d(est.predict(X_te_s))
            if y_pred.shape[0] == len(y_cols) and y_pred.shape[0] != len(y_te):
                y_pred = y_pred.T
            y_pred = y_pred.reshape(len(y_te), len(y_cols))

            rows, figs = [], []
            for j, target in enumerate(y_cols):
                prog.step(tr("prog_figure", t=target))
                true_j, pred_j = y_te.iloc[:, j].to_numpy(), y_pred[:, j]
                scores = MLEngine.score(true_j, pred_j)
                rows.append(scores)
                fig = MLEngine._pred_figure(true_j, pred_j, target,
                                            model_name, scores)
                figs.append(fig)
                pending_figs.append(fig)

            metrics = pd.DataFrame(rows, index=y_cols)
            metrics = metrics[[c for c in METRIC_COLS if c in metrics.columns]]
            prog.step(tr("prog_importance"))
            importance = MLEngine._importance(est, list(X_tr_s.columns))
            model = TrainedModel(model_name, est, scaler,
                                 list(X_tr_s.columns), y_cols,
                                 params, metrics, figs, importance,
                                 log_target=bool(params.get("log_target")))
            pending_figs.clear()  

            if do_cv:
                prog.step(tr("prog_cv"))
                (model.cv_mean, model.cv_std,
                 model.cv_rmse_mean, model.cv_rmse_std,
                 model.cv_folds) = prog.run(
                    MLEngine._cross_validate, X, y, y_cols, model_name,
                    params, groups)
                model.cv_scheme = "group" if groups is not None else "random"

            if do_shap and SHAP_AVAILABLE:
                model.shap_figs = MLEngine._shap_figures(
                    est, scaler, X_tr, list(X_tr_s.columns), y_cols, prog,
                    log_target=model.log_target)

            MLEngine._diagnose(model, df, group_col, prog)
            return model
        except BaseException:
            close_figures(pending_figs)
            if model is not None:
                model.close_figures()
            raise

    @staticmethod
    def _diagnose(model: TrainedModel, df: pd.DataFrame,
                  group_col: str | None, prog: BaseProgress) -> None:
        diag = model.diagnostics
        if model.log_target:
            diag.append(tr("log_used"))
        if any((target_decades(df[t]) or 0) >= DECADES_WARN
               for t in model.y_cols) and "MAPE (%)" in model.metrics.columns:
            diag.append(tr("rel_note"))
        if group_col:
            model.group_col = group_col
            model.group_levels = int(df[group_col].nunique())
            model.group_metrics = MLEngine._group_validate(
                df, model.x_cols, model.y_cols, model.name, model.params,
                group_col, prog)
            model.random_cv_metrics = MLEngine._random_cv_validate(
                df, model.x_cols, model.y_cols, model.name, model.params,
                prog)
            for t in model.y_cols:
                rg = float(model.group_metrics.loc[t, "RMSE"])
                rr = float(model.random_cv_metrics.loc[t, "RMSE"])
                f = rg / rr if rr > 0 else float("inf")
                key = "group_warn" if f >= GROUP_GAP_FACTOR else "group_ok"
                diag.append(tr(key, f=f, rg=rg, rr=rr, t=t, g=group_col,
                                k=CV_FOLDS))
        else:
            n_rows, n_unique = replicate_summary(df, model.x_cols)
            if n_unique <= REPLICATE_MAX_UNIQUE_FRAC * n_rows:
                cands = candidate_group_columns(df, model.x_cols, model.y_cols)
                cand = (tr("group_hint_cand",
                           cols=", ".join(f"“{c}”" for c in cands[:3]))
                        if cands else "")
                diag.append(tr("group_hint", n=n_rows, u=n_unique, cand=cand))

    @staticmethod
    def _group_validate(df, x_cols, y_cols, model_name, params, group_col,
                        progress: BaseProgress | None = None) -> pd.DataFrame:
        prog = progress or NullProgress()
        X, y = df[x_cols], df[y_cols]
        pred = np.full((len(df), len(y_cols)), np.nan)
        for level in sorted(df[group_col].unique()):
            prog.step(tr("prog_group", g=group_col, v=f"{level}"))
            test = (df[group_col] == level).to_numpy()
            est = MLEngine._build_estimator(model_name, params, len(y_cols))
            use_native = (model_name == "XGBoost")
            pipe = Pipeline([
                ("scaler", FeaturePreprocessor(use_native_cat=use_native)),
                ("model", est)])
            y_tr = y[~test].values if len(y_cols) > 1 else y[~test].values.ravel()
            prog.run(pipe.fit, X[~test], y_tr)
            pred[test] = np.asarray(pipe.predict(X[test])).reshape(
                test.sum(), len(y_cols))
        rows = [MLEngine.score(y.iloc[:, j].to_numpy(), pred[:, j])
                for j in range(len(y_cols))]
        gm = pd.DataFrame(rows, index=y_cols)
        return gm[[c for c in METRIC_COLS if c in gm.columns]]

    @staticmethod
    def _cv_splits(n_rows: int, groups, random_state: int,
                   n_splits: int = CV_FOLDS) -> list:

        if groups is None:
            cv = KFold(n_splits=min(n_splits, n_rows), shuffle=True,
                       random_state=random_state)
            return list(cv.split(np.zeros(n_rows)))
        groups = np.asarray(groups)
        levels = np.unique(groups)
        k = min(n_splits, len(levels))
        order = np.random.RandomState(random_state).permutation(len(levels))
        splits = []
        for test_levels in np.array_split(levels[order], k):
            test = np.isin(groups, test_levels)
            splits.append((np.where(~test)[0], np.where(test)[0]))
        return splits

    @staticmethod
    def _cross_validate(X, y, y_cols, model_name, params, groups=None,
                        n_splits: int = CV_FOLDS
                        ) -> tuple[float, float, float, float, int]:
        est = MLEngine._build_estimator(model_name, params, len(y_cols))
        use_native = (model_name == "XGBoost")
        pipe = Pipeline([
            ("scaler", FeaturePreprocessor(use_native_cat=use_native)),
            ("model", est)])
        y_arr = y.values if len(y_cols) > 1 else y.values.ravel()
        splits = MLEngine._cv_splits(len(X), groups, params["random_state"],
                                     n_splits)
        res = cross_validate(pipe, X, y_arr, cv=splits,
                             scoring=("r2", "neg_root_mean_squared_error"))
        r2 = res["test_r2"]
        rmse = -res["test_neg_root_mean_squared_error"]
        return (float(r2.mean()), float(r2.std()),
                float(rmse.mean()), float(rmse.std()), len(splits))

    @staticmethod
    def _random_cv_validate(df, x_cols, y_cols, model_name, params,
                            progress: BaseProgress | None = None
                            ) -> pd.DataFrame:

        prog = progress or NullProgress()
        X, y = df[x_cols], df[y_cols]
        pred = np.full((len(df), len(y_cols)), np.nan)
        splits = MLEngine._cv_splits(len(df), None, params["random_state"])
        for i, (tr_idx, te_idx) in enumerate(splits, start=1):
            prog.step(tr("prog_rcv", i=i, k=len(splits)))
            est = MLEngine._build_estimator(model_name, params, len(y_cols))
            pipe = Pipeline([
                ("scaler", FeaturePreprocessor(
                    use_native_cat=(model_name == "XGBoost"))),
                ("model", est)])
            y_tr = (y.iloc[tr_idx].values if len(y_cols) > 1
                    else y.iloc[tr_idx].values.ravel())
            prog.run(pipe.fit, X.iloc[tr_idx], y_tr)
            pred[te_idx] = np.asarray(pipe.predict(X.iloc[te_idx])).reshape(
                len(te_idx), len(y_cols))
        rows = [MLEngine.score(y.iloc[:, j].to_numpy(), pred[:, j])
                for j in range(len(y_cols))]
        rm = pd.DataFrame(rows, index=y_cols)
        return rm[[c for c in METRIC_COLS if c in rm.columns]]

    @staticmethod
    def _shap_figures(est, scaler, X, x_cols, y_cols,
                      progress: BaseProgress | None = None,
                      log_target: bool = False
                      ) -> list[tuple[str, plt.Figure]]:
        prog = progress or NullProgress()
        figs: list[tuple[str, plt.Figure]] = []
        est = _base_estimator(est)
        sample = X.sample(min(len(X), 300), random_state=0)
        if hasattr(scaler, "transform"):
            X_s = pd.DataFrame(scaler.transform(sample), columns=x_cols)
        else:
            X_s = sample.copy()
        for c in X_s.columns:
            if X_s[c].dtype.name == "category":
                X_s[c] = X_s[c].cat.codes
        estimators = (est.estimators_
                      if isinstance(est, MultiOutputRegressor) else [est])
        for j, target in enumerate(y_cols):
            fig = None
            prog.step(tr("prog_shap", t=target))
            try:
                sub = estimators[j] if len(estimators) > 1 else estimators[0]

                def shap_values(sub=sub):
                    explainer = (shap.TreeExplainer(sub)
                                 if hasattr(sub, "feature_importances_")
                                 else shap.LinearExplainer(sub, X_s))
                    return explainer.shap_values(X_s)
                sv = prog.run(shap_values)
                if isinstance(sv, list):
                    sv = sv[j]
                elif getattr(sv, "ndim", 2) == 3:
                    sv = sv[:, :, j]
                fig = plt.figure(figsize=(7.5, 0.45 * len(x_cols) + 2.2),
                                 dpi=110)
                shap.summary_plot(sv, X_s, show=False, plot_size=None)
                title = tr("shap_title", t=target)
                if log_target:
                    title += " \u2014 log10"
                fig.suptitle(title, fontsize=13, fontweight="bold")
                fig.tight_layout()
                figs.append((f"SHAP : {target}", fig))
            except Exception:
                logger.warning("Analyse SHAP impossible pour la cible %r ; "
                               "les autres sorties sont conservées.",
                               target, exc_info=True)
                if fig is not None:
                    close_figure(fig)
                continue
        return figs

    @staticmethod
    def _pred_figure(true, pred, target, model_name, scores) -> plt.Figure:
        fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=110)
        try:
            lo, hi = min(true.min(), pred.min()), max(true.max(), pred.max())
            pad = 0.03 * (hi - lo or 1)
            ax.scatter(true, pred, s=38, c="#1b1b1b", marker="s", alpha=0.85)
            ax.plot([lo, hi], [lo, hi], c="#C0392B", lw=1.8,
                    label=tr("ideal_line"))
            ax.set_xlim(lo - pad, hi + pad)
            ax.set_ylim(lo - pad, hi + pad)
            ax.set_xlabel(f"{target} {tr('real')}", fontsize=12,
                          fontweight="bold")
            ax.set_ylabel(f"{target} {tr('predicted')}", fontsize=12,
                          fontweight="bold")

            r2_key = "R\u00b2"
            r2_str = format_metric(r2_key, scores[r2_key])
            ax.set_title(f"{model_name} \u2014 R\u00b2 = {r2_str}", fontsize=13)

            ax.text(0.97, 0.03, metrics_caption(scores),
                    transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=10, family="monospace",
                    bbox=dict(boxstyle="round,pad=0.45", facecolor="white",
                              edgecolor="#9E9E9E", alpha=0.88))
            ax.legend(frameon=False, loc="upper left")
            ax.grid(alpha=0.25)
            fig.tight_layout()
            return fig
        except BaseException:
            close_figure(fig)
            raise

    @staticmethod
    def _coef_importance(est, x_cols) -> np.ndarray | None:
        coef = getattr(est, "coef_", None)
        if coef is None:
            return None
        coef = np.abs(np.atleast_2d(coef).astype(float))
        sums = coef.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return (coef / sums).mean(axis=0)

    @staticmethod
    def _importance(est, x_cols) -> pd.Series | None:
        est = _base_estimator(est)
        subs = (est.estimators_
                if isinstance(est, MultiOutputRegressor) else [est])
        arrays = []
        for s in subs:
            if hasattr(s, "feature_importances_"):
                arrays.append(np.asarray(s.feature_importances_, dtype=float))
            else:
                arr = MLEngine._coef_importance(s, x_cols)
                if arr is None:
                    return None
                arrays.append(arr)
        try:
            return pd.Series(np.mean(arrays, axis=0),
                             index=x_cols).sort_values(ascending=False)
        except Exception:
            return None



@dataclass
class Simulation:
    model_name: str
    x_cols: list[str]
    y_cols: list[str]
    x: list
    y: list[float]
    time: datetime = field(default_factory=datetime.now)

    def matches(self, model: TrainedModel | None) -> bool:
        return (model is not None
                and self.x_cols == list(model.x_cols)
                and self.y_cols == list(model.y_cols))



def close_figure(fig: plt.Figure | None) -> None:

    if fig is None:
        return
    try:
        plt.close(fig)
    except Exception:
        logger.debug("Fermeture de figure impossible", exc_info=True)


def close_figures(figs) -> None:
    for fig in list(figs):
        close_figure(fig)



def fig_to_buffer(fig: plt.Figure, dpi=200) -> BytesIO:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf


HIST_COLOR = "#5F6B73"


def histograms_figure(df, ncols=2):
    cols = [c for c in df.columns
            if pd.api.types.is_numeric_dtype(df[c])
            or df[c].dtype.name == "category"
            or pd.api.types.is_bool_dtype(df[c])]
    nrows = math.ceil(len(cols) / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.9 * nrows),
                             layout="constrained")
    try:
        fig.get_layout_engine().set(h_pad=0.10, w_pad=0.06,
                                    hspace=0.14, wspace=0.08)

        axes = np.atleast_1d(axes).ravel()
        # One neutral colour for every panel: the variables are already
        # separated by facet, so colour would encode nothing.
        color = HIST_COLOR

        for ax, col in zip(axes, cols):
            s = df[col]
            if s.dtype.name == "category" or pd.api.types.is_bool_dtype(s):
                counts = s.astype(str).value_counts().sort_index()
                ax.bar(range(len(counts)), counts.values,
                       color=color, edgecolor="none")
                ax.set_xticks(range(len(counts)))
                ax.set_xticklabels([str(x) for x in counts.index],
                                   rotation=45, ha="right", fontsize=7)
            else:
                ax.hist(s.dropna(), bins=20, color=color, edgecolor="none")
            ax.set_xlabel(col, fontsize=9, labelpad=3)
            ax.set_ylabel(tr("count"), fontsize=9)
            ax.tick_params(labelsize=8)
            ax.grid(axis="both", alpha=0.25, linewidth=0.6)

        for ax in axes[len(cols):]:
            ax.set_visible(False)

        return fig
    except BaseException:
        close_figure(fig)
        raise


def heatmap_figure(df: pd.DataFrame) -> plt.Figure:
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] < 2:
        numeric = df.copy()
        for c in numeric.columns:
            if numeric[c].dtype.name == "category":
                numeric[c] = numeric[c].cat.codes
        numeric = numeric.select_dtypes(include=[np.number])
    corr = numeric.corr(method="pearson").round(2)
    n = len(corr)

    fig, ax = plt.subplots(figsize=(1.05 * n + 3.0, 0.95 * n + 2.2),
                           dpi=110, layout="constrained")
    try:
        sns.heatmap(corr, cmap="YlGnBu", vmin=-1, vmax=1, center=0,
                    annot=True, fmt=".2f", linewidths=0.5,
                    annot_kws={"size": 9}, square=True,
                    cbar_kws={"shrink": 0.85}, ax=ax)

        ax.set_title(tr("corr_title"), fontsize=13, pad=12)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right",
                 rotation_mode="anchor", fontweight="bold", fontsize=9)
        plt.setp(ax.get_yticklabels(), rotation=0, fontweight="bold",
                 fontsize=9)
        return fig
    except BaseException:
        close_figure(fig)
        raise


def importance_figure(imp: pd.Series) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(imp) + 2), dpi=110)
    try:
        bars = ax.barh(imp.index[::-1], imp.values[::-1],
                       color=sns.color_palette("crest", len(imp)),
                       edgecolor="black", linewidth=0.8)
        for bar in bars:
            ax.text(bar.get_width() + 0.01,
                    bar.get_y() + bar.get_height() / 2,
                    f"{bar.get_width() * 100:.1f} %", va="center",
                    fontsize=10)
        ax.set_xlabel(tr("imp_axis"), fontweight="bold")
        ax.set_title(tr("imp_title"), fontsize=13, fontweight="bold")
        ax.set_xlim(0, imp.max() * 1.18)
        ax.grid(axis="x", alpha=0.25)
        fig.tight_layout()
        return fig
    except BaseException:
        close_figure(fig)
        raise


class ReportBuilder:
    SIM_ROWS_PER_PAGE = 24
    SIM_COLS_PER_TABLE = 8
    SIM_HEAD_MAX_CHARS = 14

    def __init__(self, dm: DataManager, model: TrainedModel | None,
                 simulations: list[Simulation] | None = None):
        self.dm, self.model = dm, model
        self.simulations = list(simulations or [])
        self.font, self.font_bold = pdf_fonts()

    def _table_style(self, font_size: int = 9) -> TableStyle:
        return TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(ACCENT)),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
            ("FONTNAME", (0, 0), (-1, 0), self.font_bold),
            ("FONTNAME", (0, 1), (-1, -1), self.font),
            ("FONTSIZE", (0, 0), (-1, -1), font_size),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 8),
            ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F4F1EA")),
            ("GRID", (0, 0), (-1, -1), 0.6, colors.black),
        ])

    def _header(self, c, title):
        w, h = letter
        c.setFillColor(colors.HexColor(ACCENT))
        c.rect(0, h - 0.55 * inch, w, 0.55 * inch, fill=1, stroke=0)
        c.setFillColor(colors.white)
        c.setFont(self.font_bold, 14)
        c.drawString(0.7 * inch, h - 0.38 * inch, title)
        c.setFont(self.font, 8)
        c.drawRightString(w - 0.5 * inch, h - 0.38 * inch,
                          f"{APP_NAME} {APP_VERSION} \u2014 "
                          f"{datetime.now():%d/%m/%Y %H:%M}")
        c.setFillColor(colors.black)
        return h - 0.9 * inch

    def _table(self, c, data, col_widths, y, font_size: int = 9):
        t = Table(data, colWidths=col_widths)
        t.setStyle(self._table_style(font_size))
        _, th = t.wrap(letter[0], letter[1])
        t.drawOn(c, 0.7 * inch, y - th)
        return y - th - 0.3 * inch

    def _image_page(self, c, fig, title, close_after: bool = False):

        try:
            y = self._header(c, title)
            buf = fig_to_buffer(fig)
            try:
                img = ImageReader(buf)
                iw, ih = img.getSize()
                w, h = letter
                max_w, max_h = w - 1.4 * inch, y - 0.6 * inch
                scale = min(max_w / iw, max_h / ih)
                c.drawImage(img, (w - iw * scale) / 2, y - ih * scale,
                            width=iw * scale, height=ih * scale)
                c.showPage()
            finally:
                buf.close()
        finally:
            if close_after:
                close_figure(fig)

    @property
    def _sims(self) -> list[Simulation]:
        return [s for s in self.simulations if s.matches(self.model)]

    def _sim_layout(self) -> tuple[list[str], list[list[str]]]:
        m = self.model
        heads = list(m.x_cols) + [f"{t} {tr('predicted')}" for t in m.y_cols]
        heads = [h if len(h) <= self.SIM_HEAD_MAX_CHARS
                 else h[:self.SIM_HEAD_MAX_CHARS - 1] + "\u2026"
                 for h in heads]
        rows = []
        for s in self._sims:
            vals = []
            for v in list(s.x):
                try:
                    vals.append(f"{float(v):.6g}")
                except (TypeError, ValueError):
                    vals.append(str(v))
            for v in list(s.y):
                vals.append(f"{v:.6g}")
            rows.append(vals)
        return heads, rows

    def _sim_page_count(self) -> int:
        sims = self._sims
        if not sims:
            return 0
        n_cols = len(self.model.x_cols) + len(self.model.y_cols)
        n_tables = -(-n_cols // self.SIM_COLS_PER_TABLE)
        n_blocks = -(-len(sims) // self.SIM_ROWS_PER_PAGE)
        return n_tables * n_blocks

    def _simulation_pages(self, c, prog):
        sims = self._sims
        if not sims:
            return
        heads, rows = self._sim_layout()
        times = [f"{s.time:%H:%M:%S}" for s in sims]
        step = self.SIM_COLS_PER_TABLE
        for k in range(0, len(heads), step):
            sub = heads[k:k + step]
            for r0 in range(0, len(rows), self.SIM_ROWS_PER_PAGE):
                prog.step(tr("prog_pdf_sim"))
                y = self._header(c, tr("pdf_sims"))
                c.setFont(self.font, 10)
                c.drawString(0.7 * inch, y,
                             tr("pdf_model", name=self.model.name))
                data = [[tr("pdf_sim_n"), tr("pdf_sim_time")] + sub]
                for i in range(r0, min(r0 + self.SIM_ROWS_PER_PAGE,
                                       len(rows))):
                    data.append([str(i + 1), times[i]]
                                + rows[i][k:k + step])
                fixed = 0.45 * inch + 0.75 * inch
                w = (letter[0] - 1.4 * inch - fixed) / max(len(sub), 1)
                self._table(c, data,
                            [0.45 * inch, 0.75 * inch] + [w] * len(sub),
                            y - 24, font_size=7)
                c.showPage()

    def _metrics_block(self, c, title: str, metrics: pd.DataFrame, y):
        c.setFont(self.font_bold, 10)
        c.drawString(0.7 * inch, y, title)
        cols = [k for k in METRIC_COLS if k in metrics.columns]
        data = [[tr("pdf_target")] + cols] + [
            [t] + [format_metric(k, r[k]) for k in cols]
            for t, r in metrics.iterrows()]
        col_w = min(1.2 * inch, (letter[0] - 1.4 * inch - 1.7 * inch)
                    / max(len(cols), 1))
        return self._table(c, data, [1.7 * inch] + [col_w] * len(cols),
                           y - 10, font_size=8 if len(cols) > 4 else 9)

    def _diagnostics_page(self, c, m: TrainedModel) -> None:
        y = self._header(c, tr("pdf_diag"))
        if m.group_metrics is not None:
            y = self._metrics_block(
                c, tr("group_line", g=m.group_col, n=m.group_levels),
                m.group_metrics, y)
        if getattr(m, "random_cv_metrics", None) is not None:
            y = self._metrics_block(c, tr("rcv_line", k=CV_FOLDS),
                                    m.random_cv_metrics, y)
        c.setFont(self.font, 9)
        cjk = CURRENT_LANG in ("zh", "ja", "ko")
        width = 55 if cjk else 105
        for d in m.diagnostics:
            for line in textwrap.wrap(d.replace("\u26a0", "(!)"), width) or [""]:
                if y < 0.8 * inch:
                    c.showPage()
                    y = self._header(c, tr("pdf_diag"))
                    c.setFont(self.font, 9)
                c.drawString(0.7 * inch, y, line)
                y -= 13
            y -= 6
        c.showPage()

    def n_steps(self) -> int:
        n = 4
        if self.model:
            n += 1 if (self.model.diagnostics
                       or self.model.group_metrics is not None) else 0
            n += 1 + len(self.model.pred_figs) + len(self.model.shap_figs)
            n += 1 if self.model.importance is not None else 0
            n += self._sim_page_count()
        return n

    def build(self, path: str,
              progress: BaseProgress | None = None) -> None:
        prog = progress or NullProgress()
        c = pdfcanvas.Canvas(path, pagesize=letter)
        df = self.dm.df

        prog.step(tr("prog_pdf_data"))
        y = self._header(c, tr("pdf_summary"))
        c.setFont(self.font, 10)
        c.drawString(0.7 * inch, y,
                     tr("pdf_source", file=self.dm.source_name))
        c.drawString(0.7 * inch, y - 16,
                     tr("pdf_dims", r=df.shape[0], c=df.shape[1]))
        y_stats = y - 40
        if self.dm.has_dropped:
            c.drawString(0.7 * inch, y - 32, self.dm.cleaning_note)
            y_stats = y - 56
        stats = [[tr("pdf_variable"), tr("pdf_min"), tr("pdf_max"),
                  tr("pdf_mean"), tr("pdf_std")]]
        for col in df.columns:
            s = df[col]
            if pd.api.types.is_numeric_dtype(s):
                stats.append([col, f"{s.min():.3g}", f"{s.max():.3g}",
                              f"{s.mean():.3g}", f"{s.std():.3g}"])
            else:
                stats.append([col, "\u2014", "\u2014", "\u2014", "\u2014"])
        self._table(c, stats, [1.9 * inch] + [1.15 * inch] * 4, y_stats)
        c.showPage()

        prog.step(tr("tab_dist"))
        self._image_page(c, histograms_figure(df), tr("tab_dist"),
                         close_after=True)
        prog.step(tr("pdf_corr"))
        self._image_page(c, heatmap_figure(df), tr("pdf_corr"),
                         close_after=True)

        if self.model:
            m = self.model
            prog.step(tr("prog_pdf_model"))
            y = self._header(c, tr("pdf_model", name=m.name))
            pdata = [[tr("pdf_hparam"), tr("pdf_value")]] + \
                    [[k, tr("pdf_none") if v is None else str(v)]
                     for k, v in m.params.items()]
            y = self._table(c, pdata, [2.4 * inch, 2.0 * inch], y)
            io_rows = max(len(m.x_cols), len(m.y_cols))
            iodata = [[tr("pdf_inputs"), tr("pdf_outputs")]] + [
                [m.x_cols[i] if i < len(m.x_cols) else "",
                 m.y_cols[i] if i < len(m.y_cols) else ""]
                for i in range(io_rows)]
            y = self._table(c, iodata, [2.4 * inch, 2.4 * inch], y)
            cols = [k for k in METRIC_COLS if k in m.metrics.columns]
            mdata = [[tr("pdf_target")] + cols] + [
                [t] + [format_metric(k, r[k]) for k in cols]
                for t, r in m.metrics.iterrows()]
            col_w = min(1.2 * inch, (letter[0] - 1.4 * inch - 1.7 * inch)
                        / max(len(cols), 1))
            y = self._table(c, mdata, [1.7 * inch] + [col_w] * len(cols), y,
                            font_size=8 if len(cols) > 4 else 9)
            if m.cv_mean is not None:
                c.setFont(self.font_bold, 10)
                line = (f"{m.cv_label()} : "
                        f"R\u00b2 = {m.cv_mean:.4f} \u00b1 {m.cv_std:.4f}")
                if m.cv_rmse_mean is not None:
                    line += (f"    RMSE = {m.cv_rmse_mean:.4g} "
                             f"\u00b1 {m.cv_rmse_std:.4g}")
                c.drawString(0.7 * inch, y, line)
            c.showPage()

            if m.diagnostics or m.group_metrics is not None:
                prog.step(tr("pdf_diag"))
                self._diagnostics_page(c, m)


            for fig in m.pred_figs:
                prog.step(tr("pdf_pred_page"))
                self._image_page(c, fig, tr("pdf_pred_page"))
            if m.importance is not None:
                prog.step(tr("imp_title"))
                self._image_page(c, importance_figure(m.importance),
                                 tr("imp_title"), close_after=True)
            for label, fig in m.shap_figs:
                prog.step(label)
                self._image_page(c, fig, label)
            self._simulation_pages(c, prog)
        prog.step(tr("prog_pdf_save"))
        prog.run(c.save)


class PlotWindow(ctk.CTkToplevel):
    def __init__(self, master, title: str, figs: list[plt.Figure],
                 labels: list[str] | None = None):
        super().__init__(master)
        self.title(f"{APP_NAME} \u2014 {title}")
        self.geometry("880x720")
        self._figs = list(figs)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        tabs = ctk.CTkTabview(self)
        tabs.pack(fill="both", expand=True, padx=8, pady=8)
        labels = labels or [tr("tab_chart", i=i + 1)
                            for i in range(len(figs))]
        for fig, label in zip(figs, labels):
            tab = tabs.add(label)
            canvas = FigureCanvasTkAgg(fig, master=tab)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True)
        self.after(80, self.lift)

    def _on_close(self):
        # Détache les figures de pyplot : la mémoire du backend
        # interactif est libérée et l'accumulation dans Gcf évitée.
        # Les objets `Figure` restent valides pour `savefig`.
        close_figures(self._figs)
        self._figs.clear()
        self.destroy()

    def destroy(self):
        if getattr(self, "_figs", None):
            close_figures(self._figs)
            self._figs.clear()
        super().destroy()


class AskStringDialog(ctk.CTkToplevel):
    """Text-input dialog drawn with customtkinter.

    Replaces tkinter.simpledialog.askstring, which calls the macOS-only Tk
    command ``::tk::unsupported::MacWindowStyle``. Some Tk builds (e.g.
    Homebrew Python 3.15) no longer provide it, so askstring raised
    TclError: invalid command name and no file could be loaded.
    """

    def __init__(self, master, title: str, prompt: str):
        super().__init__(master)
        self.result: str | None = None
        self.title(f"{APP_NAME} \u2014 {title}")
        self.resizable(False, False)
        self.protocol("WM_DELETE_WINDOW", self._cancel)

        ctk.CTkLabel(self, text=prompt, justify="left", anchor="w",
                     wraplength=400).pack(fill="x", padx=20, pady=(18, 8))
        self.entry = ctk.CTkEntry(self, width=400)
        self.entry.pack(padx=20)

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=20, pady=16)
        ctk.CTkButton(btns, text=tr("close"), fg_color="gray40",
                      command=self._cancel).pack(side="right", padx=4)
        ctk.CTkButton(btns, text=tr("ok"), fg_color=ACCENT,
                      hover_color=ACCENT_HOVER,
                      command=self._ok).pack(side="right", padx=4)

        self.bind("<Return>", lambda _ev: self._ok())
        self.bind("<KP_Enter>", lambda _ev: self._ok())
        self.bind("<Escape>", lambda _ev: self._cancel())
        self.transient(master)
        self.after(80, self._activate)

    def _activate(self):
        try:
            self.lift()
            self.entry.focus_set()
            self.grab_set()
        except Exception:
            pass

    def _ok(self):
        self.result = self.entry.get()
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


def ask_string(master, title: str, prompt: str) -> str | None:
    """Same contract as simpledialog.askstring: text, or None if cancelled."""
    dlg = AskStringDialog(master, title, prompt)
    master.wait_window(dlg)
    return dlg.result


class EncodingDialog(ctk.CTkToplevel):
    OPTIONS = [
        (ENCODING_AUTO,    "encoding_auto",    "encoding_auto_desc"),
        (ENCODING_ORDINAL, "encoding_ordinal", "encoding_ordinal_desc"),
        (ENCODING_ONEHOT,  "encoding_onehot",  "encoding_onehot_desc"),
        (ENCODING_NATIVE,  "encoding_native",  "encoding_native_desc"),
    ]

    def __init__(self, app, current: str = ENCODING_AUTO):
        super().__init__(app)
        self.result: str | None = None
        self.title(f"{APP_NAME} \u2014 {tr('encoding_title')}")
        self.geometry("580x480")
        self.resizable(False, False)

        ctk.CTkLabel(self, text=tr("encoding_title"),
                     font=ctk.CTkFont(size=16, weight="bold")
                     ).pack(anchor="w", padx=22, pady=(18, 4))
        ctk.CTkLabel(self, text=tr("encoding_intro"), text_color="gray",
                     justify="left", wraplength=520
                     ).pack(anchor="w", padx=22, pady=(0, 12))

        self.var = ctk.StringVar(value=current)
        for key, label_key, desc_key in self.OPTIONS:
            frame = ctk.CTkFrame(self, fg_color="transparent")
            frame.pack(fill="x", padx=22, pady=3)
            ctk.CTkRadioButton(frame, text=tr(label_key),
                               variable=self.var, value=key,
                               font=ctk.CTkFont(size=13, weight="bold")
                               ).pack(anchor="w")
            ctk.CTkLabel(frame, text=tr(desc_key), text_color="gray",
                         justify="left", wraplength=500,
                         font=ctk.CTkFont(size=11)
                         ).pack(anchor="w", padx=26)

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=22, pady=16, side="bottom")
        ctk.CTkButton(btns, text=tr("close"), fg_color="gray40",
                      command=self._cancel).pack(side="right", padx=4)
        ctk.CTkButton(btns, text=tr("ok"), fg_color=ACCENT,
                      hover_color=ACCENT_HOVER,
                      command=self._ok).pack(side="right", padx=4)

        self.transient(app)
        self.grab_set()
        self.after(80, self.lift)

    def _ok(self):
        self.result = self.var.get()
        self.destroy()

    def _cancel(self):
        self.result = None
        self.destroy()


class ModelDialog(ctk.CTkToplevel):

    def __init__(self, app: "ArborMLApp", model_name: str):
        super().__init__(app)
        self.app, self.model_name = app, model_name
        self.title(f"{APP_NAME} \u2014 {model_name}")
        self.geometry("480x720")
        self.entries: dict[str, ctk.CTkEntry] = {}
        self.x_vars: dict[str, ctk.BooleanVar] = {}
        self.y_vars: dict[str, ctk.BooleanVar] = {}

        scroll = ctk.CTkScrollableFrame(self)
        scroll.pack(fill="both", expand=True, padx=10, pady=(10, 0))

        ctk.CTkLabel(scroll, text=tr("hyperparams"),
                     font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", pady=(4, 6))
        for p in MODEL_SPECS[model_name]["params"]:
            row = ctk.CTkFrame(scroll, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=p.label, width=170, anchor="w"
                         ).pack(side="left")
            default_txt = tr("auto") if p.default is None else str(p.default)
            e = ctk.CTkEntry(row, placeholder_text=default_txt, width=120)
            e.pack(side="left", padx=6)
            self.entries[p.key] = e

        ctk.CTkLabel(scroll, text=tr("options"),
                     font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", pady=(14, 4))
        self.cv_var = ctk.BooleanVar(value=True)
        ctk.CTkCheckBox(scroll, text=tr("cv_check"),
                        variable=self.cv_var).pack(anchor="w", padx=12, pady=1)
        self.shap_var = ctk.BooleanVar(value=SHAP_AVAILABLE)
        cb_shap = ctk.CTkCheckBox(scroll, text=tr("shap_check"),
                                  variable=self.shap_var)
        cb_shap.pack(anchor="w", padx=12, pady=1)
        if not SHAP_AVAILABLE:
            self.shap_var.set(False)
            cb_shap.configure(state="disabled", text=tr("shap_missing"))
        self.log_var = ctk.BooleanVar(value=False)
        ctk.CTkCheckBox(scroll, text=tr("log_check"),
                        variable=self.log_var).pack(anchor="w", padx=12, pady=1)

        cols = list(app.dm.df.columns)
        ctk.CTkLabel(scroll, text=tr("p_group_col"), anchor="w"
                     ).pack(anchor="w", padx=12, pady=(8, 1))
        self.group_menu = ctk.CTkOptionMenu(
            scroll, values=[tr("group_none")] + cols)
        self.group_menu.set(tr("group_none"))
        self.group_menu.pack(anchor="w", padx=12, pady=(0, 4))

        for title, store in ((tr("x_vars"), self.x_vars),
                             (tr("y_vars"), self.y_vars)):
            ctk.CTkLabel(scroll, text=title,
                         font=ctk.CTkFont(size=15, weight="bold")
                         ).pack(anchor="w", pady=(14, 4))
            for col in cols:
                var = ctk.BooleanVar(value=False)
                ctk.CTkCheckBox(scroll, text=col, variable=var
                                ).pack(anchor="w", padx=12, pady=1)
                store[col] = var

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.pack(fill="x", padx=10, pady=10)
        ctk.CTkButton(btns, text=tr("train"),
                      fg_color=ACCENT, hover_color=ACCENT_HOVER,
                      command=self.train).pack(side="left", expand=True,
                                               fill="x", padx=(0, 5))
        ctk.CTkButton(btns, text=tr("close"), fg_color="gray40",
                      command=self.destroy).pack(side="left", expand=True,
                                                 fill="x", padx=(5, 0))
        self.after(80, self.lift)

    def train(self):
        figs: list[plt.Figure] = []
        try:
            x_cols = [c for c, v in self.x_vars.items() if v.get()]
            y_cols = [c for c, v in self.y_vars.items() if v.get()]
            if not x_cols or not y_cols:
                raise ValueError(tr("need_xy"))
            if set(x_cols) & set(y_cols):
                raise ValueError(tr("xy_overlap"))

            group_sel = self.group_menu.get()
            group_col = None if group_sel == tr("group_none") else group_sel
            if group_col is not None and group_col in set(x_cols) | set(y_cols):
                raise ValueError(tr("group_overlap"))

            params = {p.key: p.parse(self.entries[p.key].get())
                      for p in MODEL_SPECS[self.model_name]["params"]}
            df = self.app.dm.df
            do_cv, do_shap = self.cv_var.get(), self.shap_var.get()

            leak = detect_leakage(df, x_cols, y_cols)
            if leak and not messagebox.askyesno(
                    tr("leak_title"),
                    "\n".join(leak) + "\n\n" + tr("leak_ask"),
                    icon="warning", parent=self):
                return


            if self.log_var.get():
                for t in y_cols:
                    if (df[t] <= 0).any():
                        raise ValueError(tr("log_nonpositive", t=t))
            else:
                spans = [(target_decades(df[t]), t) for t in y_cols]
                spans = [(d, t) for d, t in spans
                         if d is not None and d >= DECADES_WARN]
                if spans:
                    d, t = max(spans)
                    answer = messagebox.askyesnocancel(
                        tr("decades_title"),
                        tr("decades_ask", t=t, d=d,
                           lo=df[t].min(), hi=df[t].max()),
                        parent=self)
                    if answer is None:
                        return
                    if answer:
                        if any((df[c] <= 0).any() for c in y_cols):
                            bad = next(c for c in y_cols
                                       if (df[c] <= 0).any())
                            raise ValueError(tr("log_nonpositive", t=bad))
                        self.log_var.set(True)
            params["log_target"] = bool(self.log_var.get())

            n_levels = df[group_col].nunique() if group_col else 0
            steps = MLEngine.n_steps(y_cols, do_cv, do_shap, n_levels) + 1

            with progress_dialog(self, tr("train"), steps) as prog:
                model = MLEngine.train(df, x_cols, y_cols,
                                       self.model_name, params,
                                       do_cv=do_cv, do_shap=do_shap,
                                       group_col=group_col,
                                       progress=prog)
                if leak:
                    model.diagnostics[:0] = [tr("pdf_leak_ignored")] + leak
                prog.step(tr("prog_figures"))

                figs = list(model.pred_figs)
                labels = [tr("tab_y", t=t) for t in model.y_cols]
                if model.importance is not None:
                    imp_fig = importance_figure(model.importance)
                    figs.append(imp_fig)
                    labels.append(tr("tab_imp"))
                for label, fig in model.shap_figs:
                    figs.append(fig)
                    labels.append(label)
                prog.set(1.0, tr("prog_done"))
        except ValueError as exc:
            close_figures(figs)
            messagebox.showerror(tr("bad_params"), str(exc), parent=self)
            return
        except Exception as exc:
            close_figures(figs)
            messagebox.showerror(tr("train_err"), str(exc), parent=self)
            return

        self.app.set_model(model)

        PlotWindow(self.app, tr("results", name=self.model_name),
                   figs, labels)

        resume = "\n".join(f"{t} :  {metrics_line(r)}"
                           for t, r in model.metrics.iterrows())
        if model.cv_mean is not None:
            resume += (f"\n\n{model.cv_label()} : "
                       f"R\u00b2 = {model.cv_mean:.4f} \u00b1 {model.cv_std:.4f}")
            if model.cv_rmse_mean is not None:
                resume += (f"\nRMSE = {model.cv_rmse_mean:.4g} "
                           f"\u00b1 {model.cv_rmse_std:.4g}")
        if model.group_metrics is not None:
            resume += (f"\n\n{tr('group_line', g=model.group_col, n=model.group_levels)} :\n"
                       + "\n".join(f"{t} :  {metrics_line(r)}"
                                    for t, r in model.group_metrics.iterrows()))
        if model.random_cv_metrics is not None:
            resume += (f"\n\n{tr('rcv_line', k=CV_FOLDS)} :\n"
                       + "\n".join(f"{t} :  {metrics_line(r)}"
                                    for t, r in model.random_cv_metrics.iterrows()))
        if model.diagnostics:
            resume += "\n\n" + "\n".join(model.diagnostics)
        warn = any(d.startswith("\u26a0") for d in model.diagnostics)
        (messagebox.showwarning if warn else messagebox.showinfo)(
            tr("train_done"), resume, parent=self)


class PredictDialog(ctk.CTkToplevel):

    def __init__(self, app: "ArborMLApp"):
        super().__init__(app)
        self.app, m = app, app.model
        self.title(f"{APP_NAME} \u2014 {tr('sim_title', name=m.name)}")
        self.geometry("560x620")
        frame = ctk.CTkScrollableFrame(self)
        frame.pack(fill="both", expand=True, padx=10, pady=10)

        ctk.CTkLabel(frame, text=tr("in_values"),
                     font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", pady=(2, 6))

        cat_cols = (list(m.scaler.cat_cols_)
                    if hasattr(m.scaler, "cat_cols_") else [])
        self._cat_cols = set(cat_cols)
        self.inputs: dict[str, object] = {}
        for col in m.x_cols:
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=col, width=220, anchor="w").pack(side="left")
            if col in self._cat_cols:
                cats = m.scaler.categories_.get(col, [])
                w = ctk.CTkOptionMenu(row, values=[str(c) for c in cats],
                                      width=150)
                if cats:
                    w.set(str(cats[0]))
            else:
                w = ctk.CTkEntry(row, width=150)
            w.pack(side="left", padx=6)
            self.inputs[col] = w

        ctk.CTkButton(frame, text=tr("predict"), fg_color=ACCENT,
                      hover_color=ACCENT_HOVER, command=self.run
                      ).pack(pady=(12, 6))
        self.bar = ctk.CTkProgressBar(frame, height=10,
                                      progress_color=ACCENT)
        self.bar.pack(fill="x", padx=4, pady=(0, 8))
        self.bar.set(0)

        ctk.CTkLabel(frame, text=tr("out_values"),
                     font=ctk.CTkFont(size=15, weight="bold")
                     ).pack(anchor="w", pady=(8, 6))
        self.outputs: dict[str, ctk.CTkEntry] = {}
        for col in m.y_cols:
            row = ctk.CTkFrame(frame, fg_color="transparent")
            row.pack(fill="x", pady=2)
            ctk.CTkLabel(row, text=col, width=220, anchor="w").pack(side="left")
            e = ctk.CTkEntry(row, width=150, state="disabled")
            e.pack(side="left", padx=6)
            self.outputs[col] = e
        self.count_label = ctk.CTkLabel(frame, text="", anchor="w",
                                        text_color="gray",
                                        font=ctk.CTkFont(size=11))
        self.count_label.pack(fill="x", pady=(10, 2))
        self.btn_clear = ctk.CTkButton(frame, text=tr("sim_clear"),
                                       fg_color="gray40",
                                       command=self.clear_history)
        self.btn_clear.pack(fill="x", pady=(0, 4))
        self._refresh_count()
        self.after(80, self.lift)

    def _refresh_count(self):
        n = len(self.app.simulations)
        self.count_label.configure(text=tr("sim_count", n=n))
        self.btn_clear.configure(state="normal" if n else "disabled")

    def clear_history(self):
        self.app.clear_simulations()
        self._refresh_count()

    def run(self):
        inputs: dict[str, str] = {}
        try:
            for col, w in self.inputs.items():
                if col in self._cat_cols:
                    inputs[col] = w.get()
                else:
                    raw = w.get().strip().replace(",", ".")
                    float(raw)
                    inputs[col] = raw
        except ValueError:
            self.bar.set(0)
            messagebox.showerror(tr("error"), tr("all_numeric"), parent=self)
            return

        prog = InlineProgress(self.bar, total=2)
        prog.step(tr("prog_compute"))
        try:
            preds = prog.run(self.app.model.predict, inputs)
        except Exception as exc:
            prog.set(0)
            messagebox.showerror(tr("error"), str(exc), parent=self)
            return

        for col, val in zip(self.app.model.y_cols, np.atleast_1d(preds)):
            e = self.outputs[col]
            e.configure(state="normal")
            e.delete(0, "end")
            e.insert(0, f"{val:.6g}")
            e.configure(state="disabled")

        ordered_values = [inputs[c] for c in self.app.model.x_cols]
        self.app.record_simulation(ordered_values, preds)
        self._refresh_count()
        prog.set(1.0)


class ArborMLApp(ctk.CTk):
    SIM_HISTORY_MAX = 2000

    def __init__(self):
        super().__init__()
        load_config()
        ctk.set_appearance_mode("System")
        ctk.set_default_color_theme("green")
        self.title(f"{APP_NAME} {APP_VERSION}")
        self.geometry("1120x680")
        self.minsize(940, 560)

        windows_taskbar_identity()
        ICONS.configure(self, ICON_STYLE)
        set_window_icon(self)

        self.dm = DataManager()
        self.model: TrainedModel | None = None
        self.simulations: list[Simulation] = []
        self._logo_images: list[ctk.CTkImage] = []
        self._rename_entries: dict[str, ctk.CTkEntry] = {}
        self._last_encoding: str = ENCODING_AUTO

        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self._build_ui()

    def _discard_model(self) -> None:
        if self.model is not None:
            self.model.close_figures()
            self.model = None

    def destroy(self):

        self._discard_model()
        try:
            plt.close("all")
        except Exception:
            pass
        super().destroy()


    def _build_ui(self):
        for w in self.winfo_children():
            w.destroy()
        self._logo_images.clear()
        apply_ui_font(self)
        self._build_sidebar()
        self._build_main()
        self._refresh_preview()
        self._refresh_state()

    def _build_sidebar(self):
        sb = ctk.CTkFrame(self, width=210, corner_radius=0)
        sb.grid(row=0, column=0, sticky="nsw")
        sb.grid_propagate(False)
        ctk.CTkButton(sb, text=f"{ICONS('sun')} / {ICONS('moon')}  "
                               f"{tr('theme')}",
                      fg_color="gray40",
                      command=self.toggle_theme).pack(side="bottom",
                                                      fill="x", padx=12,
                                                      pady=(4, 14))
        self.lang_menu = ctk.CTkOptionMenu(
            sb, values=list(LANGUAGES.values()),
            fg_color="gray40", button_color="gray30",
            command=self.change_language)
        self.lang_menu.set(LANGUAGES[CURRENT_LANG])
        self.lang_menu.pack(side="bottom", fill="x", padx=12, pady=(0, 4))
        ctk.CTkLabel(sb, text=ICONS.label('lang', tr('language')),
                     text_color="gray",
                     font=ctk.CTkFont(size=11)).pack(side="bottom",
                                                     anchor="w", padx=16)

        nav = ctk.CTkScrollableFrame(sb, fg_color="transparent",
                                     corner_radius=0)
        nav.pack(side="top", fill="both", expand=True)

        logo = app_logo_ctk((30, 30))
        if logo is not None:
            self._logo_images.append(logo)
        ctk.CTkLabel(nav, text="  ArborML", image=logo, compound="left",
                     font=ctk.CTkFont(size=22, weight="bold")
                     ).pack(pady=(14, 2))
        ctk.CTkLabel(nav, text=f"v{APP_VERSION}", text_color="gray"
                     ).pack(pady=(0, 10))

        def btn(text, cmd, **kw):
            b = ctk.CTkButton(nav, text=text, command=cmd, anchor="w",
                              fg_color="transparent",
                              text_color=("gray10", "gray90"),
                              hover_color=("gray80", "gray25"), **kw)
            b.pack(fill="x", padx=6, pady=3)
            return b

        ctk.CTkLabel(nav, text=tr("sec_data"), text_color="gray",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10)
        btn(ICONS.label('load', tr('load_file')), self.load_file)
        btn(ICONS.label('save', tr('export_json')), self.save_json)
        btn(ICONS.label('import', tr('import_json')), self.load_json)

        ctk.CTkLabel(nav, text=tr("sec_explore"), text_color="gray",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10,
                                                     pady=(12, 0))
        self.btn_hist = btn(ICONS.label('hist', tr('histograms')),
                            self.show_hist)
        self.btn_heat = btn(ICONS.label('heat', tr('heatmap')),
                            self.show_heatmap)

        ctk.CTkLabel(nav, text=tr("sec_model"), text_color="gray",
                     font=ctk.CTkFont(size=11)).pack(anchor="w", padx=10,
                                                     pady=(12, 0))
        self.btn_models = [
            btn(ICONS.label('linear' if name == 'Linear Regression'
                            else 'tree', name),
                lambda n=name: ModelDialog(self, n))
            for name in MODEL_SPECS]
        self.btn_pred = btn(ICONS.label('predict', tr('simulate')),
                            lambda: PredictDialog(self))
        self.btn_export = btn(ICONS.label('export', tr('export_model')),
                              self.export_model)
        btn(ICONS.label('import', tr('import_model')), self.import_model)
        self.btn_report = btn(ICONS.label('report', tr('pdf_report')),
                              self.save_report)

    def _build_main(self):
        main = ctk.CTkFrame(self, corner_radius=0, fg_color="transparent")
        main.grid(row=0, column=1, sticky="nsew", padx=14, pady=14)
        main.grid_rowconfigure(1, weight=3)
        main.grid_rowconfigure(3, weight=2)
        main.grid_columnconfigure(0, weight=1)

        self.status = ctk.CTkLabel(main, text="", anchor="w", justify="left",
                                   font=ctk.CTkFont(size=13, weight="bold"))
        self.status.grid(row=0, column=0, sticky="ew", pady=(0, 6))

        self.preview = ctk.CTkTextbox(main, font=mono_font(self, 12))
        self.preview.grid(row=1, column=0, sticky="nsew")
        self.preview.configure(state="disabled")

        ctk.CTkLabel(main, text=tr("rename_cols"), anchor="w"
                     ).grid(row=2, column=0, sticky="ew", pady=(10, 2))
        self.rename_frame = ctk.CTkScrollableFrame(main)
        self.rename_frame.grid(row=3, column=0, sticky="nsew")

    def change_language(self, display_name: str):
        code = next((c for c, n in LANGUAGES.items() if n == display_name),
                    DEFAULT_LANG)
        if code == CURRENT_LANG:
            return
        set_language(code)
        save_config()
        self._build_ui()

    def _refresh_state(self):
        data_ok = self.dm.loaded
        for b in [self.btn_hist, self.btn_heat, self.btn_report,
                  *self.btn_models]:
            b.configure(state="normal" if data_ok else "disabled")
        model_ok = self.model is not None
        self.btn_pred.configure(state="normal" if model_ok else "disabled")
        self.btn_export.configure(state="normal" if model_ok else "disabled")
        if data_ok:
            df = self.dm.df
            text = ICONS.label("ok", tr("status_loaded",
                                        file=self.dm.source_name,
                                        rows=df.shape[0],
                                        cols=df.shape[1]))
            if self.model:
                text += "   |   " + tr("last_model", name=self.model.name)
            if self.simulations:
                text += "   |   " + tr("sim_count", n=len(self.simulations))
            if self.dm.has_dropped:
                text += "\n" + ICONS.label("warn", self.dm.cleaning_note)
            self.status.configure(text=tk_safe(text))
        else:
            self.status.configure(text=tr("status_none"))

    def _refresh_preview(self):
        self.preview.configure(state="normal")
        self.preview.delete("1.0", "end")
        if self.dm.loaded:
            df = self.dm.df
            shown = pd.concat([df.head(6), df.tail(6)]) if len(df) > 12 else df
            self.preview.insert("1.0", tk_safe(shown.to_string()))
            if len(df) > 12:
                self.preview.insert(
                    "end", "\n\n" + tr("rows_hidden", n=len(df) - 12))
        self.preview.configure(state="disabled")

        for w in self.rename_frame.winfo_children():
            w.destroy()
        self._rename_entries.clear()
        if self.dm.loaded:
            for col in self.dm.df.columns:
                row = ctk.CTkFrame(self.rename_frame, fg_color="transparent")
                row.pack(fill="x", pady=2)
                ctk.CTkLabel(row, text=col, width=200, anchor="w"
                             ).pack(side="left")
                e = ctk.CTkEntry(row, placeholder_text=tr("new_name"),
                                 width=200)
                e.pack(side="left", padx=6)
                e.bind("<Return>", lambda _ev: self.apply_rename())
                self._rename_entries[col] = e
            ctk.CTkButton(self.rename_frame, text=tr("apply_names"),
                          fg_color=ACCENT, hover_color=ACCENT_HOVER,
                          command=self.apply_rename).pack(pady=8)

    def record_simulation(self, values, preds) -> None:
        if self.model is None:
            return
        self.simulations.append(Simulation(
            model_name=self.model.name,
            x_cols=list(self.model.x_cols),
            y_cols=list(self.model.y_cols),
            x=list(values),
            y=[float(v) for v in np.atleast_1d(preds)],
        ))
        del self.simulations[:-self.SIM_HISTORY_MAX]
        self._refresh_state()

    def clear_simulations(self) -> None:
        self.simulations.clear()
        self._refresh_state()

    def toggle_theme(self):
        mode = ctk.get_appearance_mode()
        ctk.set_appearance_mode("Dark" if mode == "Light" else "Light")

    def load_file(self):
        path = filedialog.askopenfilename(filetypes=[
            (tr("ft_all"), "*.xlsx *.xls *.csv *.txt *.dat"),
            ("Excel", "*.xlsx *.xls"), ("CSV / DAT", "*.csv *.dat"),
            (tr("ft_text"), "*.txt")])
        if not path:
            return
        sep = None
        if DataManager.needs_separator(path):
            sep = ask_string(self, tr("sep_title"), tr("sep_msg"))

        dlg = EncodingDialog(self, current=self._last_encoding)
        self.wait_window(dlg)
        if dlg.result is None:
            return
        self._last_encoding = dlg.result

        try:
            with progress_dialog(self, tr("load_file"), 3) as prog:
                self.dm.load(path, sep=sep, progress=prog,
                             encoding=dlg.result)
                self._discard_model()
                self.simulations.clear()
                prog.step(tr("prog_display"))
                self._refresh_preview()
                self._refresh_state()
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("load_err"), str(exc))

    def apply_rename(self):
        mapping = {old: e.get().strip()
                   for old, e in self._rename_entries.items()
                   if e.get().strip()}
        if not mapping:
            return
        new_names = [mapping.get(c, c) for c in self.dm.df.columns]
        if len(set(new_names)) != len(new_names):
            messagebox.showerror(tr("error"), tr("dup_names"))
            return
        self.dm.rename(mapping)
        self._discard_model()
        self.simulations.clear()
        self._refresh_preview()
        self._refresh_state()

    def save_json(self):
        path = filedialog.asksaveasfilename(defaultextension=".json",
                                            filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with progress_dialog(self, tr("export_json"), 2) as prog:
                prog.step(tr("prog_write"))
                prog.run(self.dm.to_json, path)
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("error"), str(exc))
            return
        messagebox.showinfo(tr("success"), tr("data_saved", path=path))

    def load_json(self):
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            with progress_dialog(self, tr("import_json"), 3) as prog:
                prog.step(tr("prog_read"))
                prog.run(self.dm.from_json, path)
                self._discard_model()
                self.simulations.clear()
                prog.step(tr("prog_display"))
                self._refresh_preview()
                self._refresh_state()
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("error"), str(exc))

    def show_hist(self):
        with progress_dialog(self, tr("histograms"), 2) as prog:
            prog.step(tr("prog_figures"))
            fig = histograms_figure(self.dm.df)
            prog.set(1.0, tr("prog_done"))
        PlotWindow(self, tr("histograms"), [fig], [tr("tab_dist")])

    def show_heatmap(self):
        with progress_dialog(self, tr("heatmap"), 2) as prog:
            prog.step(tr("prog_figures"))
            fig = heatmap_figure(self.dm.df)
            prog.set(1.0, tr("prog_done"))
        PlotWindow(self, tr("pdf_corr"), [fig], [tr("tab_heat")])

    def set_model(self, model: TrainedModel):
        if self.model is not None and self.model is not model:
            self.model.close_figures()
        self.model = model
        self.simulations.clear()
        self._refresh_state()

    def export_model(self):
        path = filedialog.asksaveasfilename(
            defaultextension=".arborml",
            filetypes=[(tr("ft_model"), "*.arborml")])
        if not path:
            return
        try:
            with progress_dialog(self, tr("export_model"), 2) as prog:
                prog.step(tr("prog_save_model"))
                prog.run(self.model.save, path)
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("error"), str(exc))
            return
        messagebox.showinfo(tr("success"), tr("model_saved", path=path))

    def import_model(self):
        path = filedialog.askopenfilename(
            filetypes=[(tr("ft_model"), "*.arborml"),
                       (tr("ft_allfiles"), "*.*")])
        if not path:
            return
        try:
            with progress_dialog(self, tr("import_model"), 2) as prog:
                prog.step(tr("prog_load_model"))
                new_model = prog.run(TrainedModel.load, path)
                if self.model is not None:
                    self.model.close_figures()
                self.model = new_model
                self.simulations.clear()
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("error"), tr("bad_model", err=exc))
            return
        self._refresh_state()
        messagebox.showinfo(
            tr("model_loaded_title"),
            f"{self.model.name}\n"
            + tr("model_loaded_msg",
                 x=", ".join(self.model.x_cols),
                 y=", ".join(self.model.y_cols)))

    def save_report(self):
        path = filedialog.asksaveasfilename(defaultextension=".pdf",
                                            filetypes=[("PDF", "*.pdf")])
        if not path:
            return
        sims = self.simulations if self.model else []
        if sims and not messagebox.askyesno(
                tr("pdf_sims"), tr("pdf_sim_ask", n=len(sims)), parent=self):
            sims = []
        try:
            builder = ReportBuilder(self.dm, self.model, sims)
            with progress_dialog(self, tr("pdf_report"),
                                 builder.n_steps()) as prog:
                builder.build(path, progress=prog)
                prog.set(1.0, tr("prog_done"))
        except Exception as exc:
            messagebox.showerror(tr("error"), tr("report_err", err=exc))
            return
        messagebox.showinfo(tr("success"), tr("report_saved", path=path))


def main(argv: list[str] | None = None) -> None:
    """Entry point of the ``arborml`` command."""
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in ("--version", "-V"):
        print(f"{APP_NAME} {APP_VERSION}")
        return
    if args and args[0] in ("--help", "-h"):
        print(f"{APP_NAME} {APP_VERSION}\n\n"
              "Usage: arborml            launch the graphical interface\n"
              "       arborml --version  print the version")
        return
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%H:%M:%S")
    if XGB_IMPORT_ERROR:
        hint = (" On macOS, install the OpenMP runtime with "
                "'brew install libomp' and restart ArborML." if IS_MACOS
                else "")
        logger.warning("XGBoost is installed but could not be loaded (%s); "
                       "the XGBoost model is disabled.%s",
                       XGB_IMPORT_ERROR, hint)
    try:
        ArborMLApp().mainloop()
    finally:
        try:
            plt.close("all")
        except Exception:
            pass


if __name__ == "__main__":
    main()
