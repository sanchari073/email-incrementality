"""Plotting helpers.

Every chart in this project follows one rule: the title states the finding,
axes carry units, and the figure is saved to charts/ at dpi=150. I route all
saves through save_chart so that rule can't drift between stages.
"""

from pathlib import Path

import matplotlib.pyplot as plt

CHARTS_DIR = Path(__file__).resolve().parents[1] / "charts"
DPI = 150


def save_chart(fig: plt.Figure, name: str) -> Path:
    """Save a figure as charts/<name>.png at the project-wide DPI and return the path."""
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    path = CHARTS_DIR / f"{name}.png"
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    return path
