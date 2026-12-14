# Changelog

## 2.0.2 — 2026-12-14

### Fixed
- **macOS start-up crash without OpenMP**: when `libomp` is missing, importing
  XGBoost raises `XGBoostError` (not `ImportError`), which crashed ArborML at
  launch. The application now starts with the XGBoost model disabled and logs
  a hint (`brew install libomp`).
- **Separator dialog on recent Tk builds**: `tkinter.simpledialog.askstring`
  relies on a macOS-only Tk command missing from some builds (e.g. Homebrew
  Python 3.15), so no CSV/TXT/DAT file could be loaded. It is replaced by a
  customtkinter dialog (`AskStringDialog`).
- **One-hot explosion on text columns**: names or identifiers no longer turn
  into hundreds of columns.
- `app.py` can again be run as a standalone script outside the package
  (version read from the installed metadata, then from the file header).

### Changed
- **"Auto" encoding**: one-hot for columns with 3 to 10 categories; ordinal
  for binary columns and for high-cardinality columns. If the encoded table
  would still exceed 500 columns, the widest one-hot columns are demoted to
  ordinal.
- **Explicit "One-hot" encoding**: refused with a clear, translated message
  (7 languages) when it would exceed 500 columns, naming the culprit columns.
- The "too many columns" check (unrecognised separator) is now done on the
  raw file, before encoding.
- Histograms: one neutral colour for every panel; the y-axis label is
  translated.

### Documentation
- README: validation safeguards (target leakage, log10 suggestion,
  replicates, group column, leave-one-group-out), example datasets
  with their references, repository structure.
- New `datasets/README.md` describing the four example datasets.