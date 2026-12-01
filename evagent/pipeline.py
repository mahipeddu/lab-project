"""Downstream analysis: GP marker propagation (ported from the first notebook).

For every marker, a Gaussian process maps well location (UTM x, y) to marker
depth. It is fitted on the picks of the training wells, with the same
iterative masking of picks outside the 95 % interval, and evaluated on held-out
wells against the oracle picks.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

from . import config as C

GP_MAX_ITERS = 3
GP_CI_Z = 1.96
MIN_TRAIN_WELLS = 5


def _kernel():
    return (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(length_scale=5000.0, length_scale_bounds=(500.0, 50000.0))
            + WhiteKernel(noise_level=25.0, noise_level_bounds=(1e-3, 1e3)))


def _fit_predict(train: pd.DataFrame, xy_eval: np.ndarray):
    gp = GaussianProcessRegressor(kernel=_kernel(), normalize_y=True, random_state=C.RANDOM_SEED, n_restarts_optimizer=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gp.fit(train[["x_utm", "y_utm"]].to_numpy(), train["depth_ft"].to_numpy())
    return gp.predict(xy_eval, return_std=True)


def gp_propagation(picks: pd.DataFrame, coords: pd.DataFrame, train_ids, eval_ids, truth: pd.DataFrame) -> dict:
    """picks/truth: columns well_id, marker_id, depth_ft. coords: index well_id, columns x_utm, y_utm."""
    picks = picks.merge(coords, left_on="well_id", right_index=True)
    tr = picks[picks.well_id.isin(train_ids)].dropna(subset=["x_utm", "y_utm", "depth_ft"])
    ev_xy = coords.loc[list(eval_ids), ["x_utm", "y_utm"]]
    rows, n_masked = [], 0
    for mid, grp in tr.groupby("marker_id"):
        if grp.well_id.nunique() < MIN_TRAIN_WELLS:
            continue
        work = grp.copy()
        for _ in range(GP_MAX_ITERS):                                # mask picks outside their own 95 % interval
            mu, sd = _fit_predict(work, work[["x_utm", "y_utm"]].to_numpy())
            out = np.abs(work["depth_ft"].to_numpy() - mu) > GP_CI_Z * sd
            if not out.any() or (~out).sum() < MIN_TRAIN_WELLS:
                break
            n_masked += int(out.sum())
            work = work[~out]
        mu, sd = _fit_predict(work, ev_xy.to_numpy())
        for wid, m, s in zip(ev_xy.index, mu, sd):
            rows.append({"well_id": wid, "marker_id": mid, "pred_ft": m, "lo": m - GP_CI_Z * s, "hi": m + GP_CI_Z * s})
    pred = pd.DataFrame(rows)
    if pred.empty:
        return {"gp_mae_ft": np.nan, "gp_ci_coverage": np.nan, "gp_n_eval_picks": 0, "gp_n_masked": n_masked}
    ev = pred.merge(truth, on=["well_id", "marker_id"], how="inner")
    err = (ev["depth_ft"] - ev["pred_ft"]).abs()
    return {"gp_mae_ft": float(err.mean()), "gp_ci_coverage": float(((ev.depth_ft >= ev.lo) & (ev.depth_ft <= ev.hi)).mean()),
            "gp_n_eval_picks": int(len(ev)), "gp_n_masked": n_masked, "gp_n_markers": int(pred.marker_id.nunique())}
