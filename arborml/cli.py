"""Command-line entry point of ArborML.

Kept separate from ``arborml.app`` so that ``arborml --version`` answers
instantly and a missing Tk gives a clear message instead of a traceback.
"""
from __future__ import annotations

import sys

from arborml import __version__

TK_HELP = {
    "linux": "sudo apt install python3-tk      (Debian / Ubuntu)\n"
             "  sudo dnf install python3-tkinter  (Fedora)",
    "darwin": "brew install python-tk   (Homebrew Python)\n"
              "  or use the installer from https://www.python.org, "
              "which includes Tk",
    "win32": "re-run the python.org installer, choose 'Modify' and tick "
             "'tcl/tk and IDLE'",
}

USAGE = (f"ArborML {__version__}\n\n"
         "Usage: arborml            launch the graphical interface\n"
         "       arborml --version  print the version")


def main(argv: list[str] | None = None) -> None:
    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] in ("--version", "-V"):
        print(f"ArborML {__version__}")
        return
    if args and args[0] in ("--help", "-h"):
        print(USAGE)
        return

    try:
        import tkinter  # noqa: F401
    except ImportError:
        platform = "linux" if sys.platform.startswith("linux") else sys.platform
        hint = TK_HELP.get(platform, "install the Tk bindings for your Python")
        sys.exit("ArborML needs Tkinter, which is not available in this "
                 "Python installation and cannot be installed with pip.\n"
                 f"Fix:\n  {hint}\n"
                 "Then recreate your virtual environment and run "
                 "'pip install arborml' again.")

    from arborml.app import main as run_app
    run_app([])
