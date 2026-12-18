"""Preprocessing for automated stellar classification (SDSS).

Only spectral information is used: the five photometric magnitudes
(u, g, r, i, z), redshift, and the four adjacent-band colours
(u-g, g-r, r-i, i-z). Object IDs, sky position and survey bookkeeping
columns are dropped so the model learns physics, not survey layout.
"""

import pandas as pd

DROP_COLS = [
    "obj_ID",
    "alpha",
    "delta",
    "run_ID",
    "rerun_ID",
    "cam_col",
    "field_ID",
    "spec_obj_ID",
    "plate",
    "MJD",
    "fiber_ID",
]

BANDS = ["u", "g", "r", "i", "z"]

FEATURES = BANDS + ["redshift", "u_g", "g_r", "r_i", "i_z"]

TARGET = "class"


def clean(df):
    """Return a copy with colour features added and ID columns dropped."""
    df = df.copy()
    df["u_g"] = df["u"] - df["g"]
    df["g_r"] = df["g"] - df["r"]
    df["r_i"] = df["r"] - df["i"]
    df["i_z"] = df["i"] - df["z"]
    keep = [c for c in FEATURES + [TARGET] if c in df.columns]
    return df[keep].reset_index(drop=True)
