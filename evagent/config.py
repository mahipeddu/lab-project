"""Paths, constants and domain thresholds shared by the whole package.

Every threshold used by the validation layer is defined here so that the
protocol is reproducible and easy to report in a paper. The values were
calibrated on the untouched Colorado wells (see README, "Calibration").
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("EVAGENT_DATA", REPO_ROOT / "colorado_subset_100mb"))
RESULTS_DIR = Path(os.environ.get("EVAGENT_RESULTS", REPO_ROOT / "results"))

RANDOM_SEED = 42
FT_PER_M = 3.28084

# --- dataset -----------------------------------------------------------------
MIN_PICKS_PER_WELL = 3           # a well enters the pool if it has >= 3 marker picks
DATA_STEP_FT = 0.5               # every file in the subset is resampled at 0.5 ft

# --- planted faults ------------------------------------------------------------
FAULT_DEPTH_OFFSET_FT = 3000.0   # same fault as scenarios C/D of the first notebook
SENTINEL = -999.25               # LAS null code written into the data
SENTINEL_BLOCK_SHARE = 0.03      # dropout block (filled with the sentinel): 3 % of the logged samples
BAD_ZONE_FT = 150.0              # flat-lined gamma-ray interval around one marker pick

# --- output families the agent must deliver -------------------------------------
# hard = physically possible values, typical = plausible median of a whole well.
FAMILIES = {
    "GR":   {"desc": "gamma ray",          "unit": "API",   "hard": (-20.0, 1500.0), "typical": (15.0, 300.0), "tol": 5.0},
    "RHOB": {"desc": "bulk density",       "unit": "g/cm3", "hard": (0.8, 3.5),      "typical": (1.8, 2.95),   "tol": 0.05},
    "NPHI": {"desc": "neutron porosity",   "unit": "v/v",   "hard": (-0.2, 1.0),     "typical": (-0.05, 0.7),  "tol": 0.03},
}

# --- validation layer thresholds -----------------------------------------------
DEPTH_TOL_FT = 25.0              # tolerance when comparing picks with the log interval
MAX_PICKS_BELOW_FRAC = 0.20      # pilot rule: > 20 % of picks deeper than the log bottom blocks the run
MD_RATIO_RANGE = (0.45, 1.25)    # harmonised bottom / MAX_MD (well database, ft); clean wells: 0.53-1.02
ALLOWED_STEPS_FT = (0.05, 0.1, 0.125, 0.25, 0.5, 1.0)
STEP_REL_TOL = 0.02
MAX_FLAT_RUN_FT = 50.0           # clean wells: longest identical-value run is 21 ft
SENTINEL_LIMIT = -900.0          # any value at or below this is a null code, never a measurement
MIN_GR_COVERAGE = 0.5            # share of the harmonised interval with a valid GR sample
MIN_INTERVAL_SHARE = 0.5         # harmonised interval must keep >= 50 % of the depth index
REGIONAL_DEV_FT = 2500.0         # advisory: median distance of picks to the regional median depth

# --- ground truth (comparison with the oracle harmonisation) ---------------------
PICK_TOL_FT = 10.0               # GeoTS uses "within 10 ft" as a correct pick
INTERVAL_MIN_OVERLAP = 0.90
MISMATCH_ABS = 20                # a curve is wrong if more than max(20 samples, 0.5 %) disagree
MISMATCH_REL = 0.005
COVERAGE_LOSS = 0.10

# --- agent ---------------------------------------------------------------------------
PROMPT_VERSION = "worker-v1"
MAX_AGENT_TURNS = 14
MAX_NEW_TOKENS = 700


def model_tag(name: str) -> str:
    """File-system-safe model name: 'gpt-oss:20b' -> 'gpt-oss_20b' (used for every results file and folder)."""
    return re.sub(r"[^A-Za-z0-9.-]+", "_", str(name))
