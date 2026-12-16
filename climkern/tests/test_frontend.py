import warnings

import pytest
import xarray as xr

from climkern.frontend import (
    calc_alb_feedback,
    calc_cloud_LW,
    calc_cloud_LW_res,
    calc_q_feedbacks,
    calc_T_feedbacks,
    spat_avg,
)


def test_calc_T_feedbacks(
    ctrl: xr.Dataset, pert: xr.Dataset, dTS_glob_avg: xr.DataArray
) -> None:
    LR, Planck = calc_T_feedbacks(
        ctrl.T, ctrl.TS, ctrl.PS, pert.T, pert.TS, pert.PS, pert.TROP_P, kern="GFDL"
    )
    LR_val = (spat_avg(LR) / dTS_glob_avg).mean()
    Planck_val = (spat_avg(Planck) / dTS_glob_avg).mean()
    xr.testing.assert_allclose(LR_val, xr.DataArray(-0.41), atol=0.01)
    xr.testing.assert_allclose(Planck_val, xr.DataArray(-3.12), atol=0.01)


def test_albedo_feedbacks(
    ctrl: xr.Dataset, pert: xr.Dataset, dTS_glob_avg: xr.DataArray
) -> None:
    alb = calc_alb_feedback(ctrl.FSUS, ctrl.FSDS, pert.FSUS, pert.FSDS, kern="GFDL")
    val_to_test = (spat_avg(alb) / dTS_glob_avg).mean()
    xr.testing.assert_allclose(val_to_test, xr.DataArray(0.38), atol=0.01)


def test_calc_q_feedbacks(
    ctrl: xr.Dataset, pert: xr.Dataset, dTS_glob_avg: xr.DataArray
) -> None:
    lw, sw = calc_q_feedbacks(
        ctrl.Q, ctrl.T, ctrl.PS, pert.Q, pert.PS, pert.TROP_P, kern="GFDL", method=1
    )
    q_val = (spat_avg(lw + sw) / dTS_glob_avg).mean()
    xr.testing.assert_allclose(q_val, xr.DataArray(1.44), atol=0.01)


def test_calc_cloud_LW_negative_rf_not_flipped() -> None:
    # a negative LW forcing (e.g. an anomaly) should be used as given
    zero = xr.DataArray([0.0, 0.0, 0.0], dims="time")
    rf_lwcs = xr.DataArray([-1.0, -1.0, -1.0], dims="time")
    rf_lwas = rf_lwcs / 1.16
    cld = calc_cloud_LW(zero, zero, zero, zero, zero, rf_lwas, rf_lwcs)
    xr.testing.assert_allclose(cld, rf_lwcs - rf_lwas)


def test_calc_cloud_LW_res_negative_rf_not_flipped() -> None:
    # a negative LW forcing (e.g. an anomaly) should be used as given, and
    # positive-downward fluxes should not trigger the sign-mismatch warning
    zero = xr.DataArray([0.0, 0.0, 0.0], dims="time")
    flnt = xr.DataArray([-240.0, -240.0, -240.0], dims="time")
    rf_lw = xr.DataArray([-1.0, -1.0, -1.0], dims="time")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cld = calc_cloud_LW_res(flnt, flnt, zero, zero, rf_lw)
    xr.testing.assert_allclose(cld, -rf_lw)


def test_calc_cloud_LW_res_warns_when_fluxes_flipped() -> None:
    # positive-upward fluxes get flipped, but rf_lw does not, so warn
    zero = xr.DataArray([0.0, 0.0, 0.0], dims="time")
    flnt = xr.DataArray([240.0, 240.0, 240.0], dims="time")
    rf_lw = xr.DataArray([-3.7, -3.7, -3.7], dims="time")
    with pytest.warns(UserWarning, match="rf_lw"):
        calc_cloud_LW_res(flnt, flnt, zero, zero, rf_lw)
