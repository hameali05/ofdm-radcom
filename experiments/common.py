"""Shared scenario, paths and plotting helpers for the experiments."""
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
RESULTS = os.path.join(ROOT, "results")
os.makedirs(RESULTS, exist_ok=True)

from radcom.config import DEFAULT  # noqa: E402

CFG = DEFAULT

# Reference scenario: one target in the beam, jammers in a sidelobe or in the main lobe.
TARGET_RANGE = 220.0      # m
TARGET_VEL = 12.0         # m/s
TARGET_ANGLE = 20.0       # deg
TARGET_SNR = -30.0        # dB per resource element and antenna (before processing gain)
SIDELOBE_JAM = -30.0      # deg
MAINLOBE_JAM = 26.0       # deg (6 deg from the target)

plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3,
                     "font.size": 10, "savefig.bbox": "tight"})


def save_fig(fig, name):
    path = os.path.join(RESULTS, name)
    fig.savefig(path)
    plt.close(fig)
    return path


def save_json(obj, name):
    with open(os.path.join(RESULTS, name), "w") as f:
        json.dump(obj, f, indent=2)


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)
