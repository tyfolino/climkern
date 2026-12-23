# import required packages
from __future__ import annotations

import warnings

import numpy as np
import xarray as xr
import xesmf as xe
from xarray import DataArray

from .util import (
    _open_dataset,
    calc_q_norm,
    check_coords,
    check_coverage,
    check_plev,
    check_plev_units,
    check_pres_units,
    check_sky,
    check_var_units,
    custom_formatwarning,
    get_albedo,
    get_dp,
    get_kern,
    make_clim,
    make_tropo,
    tile_data,
)

# change warning format
warnings.formatwarning = custom_formatwarning  # type: ignore[assignment]

# Apply warning filter to prevent xarray renaming warming
# Ideally, this will be removed in the future
warnings.filterwarnings("ignore", ".*does not create an index anymore.*")


# def calc_alb_feedback(ctrl_rsus,ctrl_rsds,pert_rsus,pert_rsds,kern='GFDL',
#                       sky="all-sky"):
def calc_alb_feedback(
    ctrl_rsus: DataArray,
    ctrl_rsds: DataArray,
    pert_rsus: DataArray,
    pert_rsds: DataArray,
    kern: str = "GFDL",
    sky: str = "all-sky",
    loc: str = "TOA",
) -> DataArray:
    """
    Calculate the radiative perturbation (W/m^2) at the TOA or the surface
    from changes in surface albedo using user-specified radiative kernel.
    Horizontal resolution is kept at input data's resolution.

    Parameters
    ----------
    ctrl_rsus : xarray DataArray
        DataArray containing the upwelling SW radiation at the surface in the
        control simulation. Must be 3D with coordinates of time, latitude, and
        longitude with units of W/m^2.

    ctrl_rsds : xarray DataArray
        DataArray containing the downwelling SW radiation at the surface in
        the control simulation. Must be 3D with coordinates of time, latitude,
        and longitude with units of W/m^2.

    pert_rsus : xarray DataArray
        DataArray containing the upwelling SW radiation at the surface in the
        perturbed simulation. Must be 3D with coordinates of time, latitude,
        and longitude with units of W/m^2.

    pert_rsds : xarray DataArray
        DataArray containing the downwelling SW radiation at the surface in
        the perturbed simulation. Must be 3D with coordinates of time,
        latitude, and longitude with units of W/m^2.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    loc : string, optional
        String, either "TOA" or "SFC", specifying whether to calculate the feedbacks
        for the TOA or Surface

    Returns
    -------
    alb_feedback : xarray DataArray
        3D DataArray containing radiative perturbations at TOA or the surface caused by
        changes in surface albedo with coordinates of time, latitude, and
        longitude.
    """
    # get correct key for all-sky or clear-sky
    alb_key = "sw_a" if check_sky(sky) == "all-sky" else "swclr_a"

    # check input coordinates
    ctrl_rsus, ctrl_rsds, pert_rsus, pert_rsds = (
        check_coords(d) for d in [ctrl_rsus, ctrl_rsds, pert_rsus, pert_rsds]
    )

    # calculate albedo and create control climatology
    ctrl_alb_clim = make_clim(get_albedo(ctrl_rsus, ctrl_rsds))
    pert_alb = get_albedo(pert_rsus, pert_rsds)

    # tile climatology and take difference
    ctrl_alb_clim_tiled = tile_data(ctrl_alb_clim, pert_alb)
    diff_alb = pert_alb - ctrl_alb_clim_tiled

    # read in and regrid surface albedo kernel
    kernel = get_kern(kern, loc)
    check_coverage(kernel, diff_alb, kern)
    regridder = xe.Regridder(
        kernel[alb_key],
        diff_alb,
        method="bilinear",
        reuse_weights=False,
        periodic=True,
        extrap_method="nearest_s2d",
    )
    kernel = tile_data(regridder(kernel[alb_key]), diff_alb)

    # calculate feedbacks
    # the 100 is to convert albedo to percent
    alb_feedback = diff_alb * kernel * 100
    return alb_feedback


def calc_T_feedbacks(
    ctrl_ta: DataArray,
    ctrl_ts: DataArray,
    ctrl_ps: DataArray,
    pert_ta: DataArray,
    pert_ts: DataArray,
    pert_ps: DataArray,
    pert_trop: DataArray | None = None,
    kern: str = "GFDL",
    sky: str = "all-sky",
    fixRH: bool = False,
) -> tuple[DataArray, DataArray]:
    """
    Calculate the raditive pertubations (W/m^2) at the TOA from changes in
    surface skin and air temperature using user-specified kernel. Horizontal
    resolution is kept at input data's resolution.

    Parameters
    ----------
    ctrl_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of K.

    ctrl_ts : xarray DataArray
        DataArray containing surface skin temperature in the control
        simulation. 3D with coordinates of time, latitude, and longitude
        and units of K.

    ctrl_ps : xarray DataArray
        DataArray containing surface pressure in the control simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        perturbed simulation. 4D with coordinates of time, latitude,
        longitude, and pressure level and units of K.

    pert_ts : xarray DataArray
        DataArray containing surface skin temperature in the perturbed
        simulation. 3D with coordinates of time, latitude, and longitude
        and units of K.

    pert_ps : xarray DataArray
        DataArray containing surface pressure in the perturbed simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_trop : xarray DataArray, optional
        DataArray containing tropopause pressure in the perturbed simulation.
        3D with coordinates of time, latitude, and longitude and units of Pa
        or hPa. If not provided, ClimKern will assume a tropopause height of
        100 hPa at the equator, linearly descending with the cosine of
        latitude to 300 hPa at the poles.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    fixRH : boolean, optional
        Specifies whether to calculate alternative Planck and lapse rate
        feedbacks using relative humidity as a state variable, as outlined
        in Held & Shell (2012).

    Returns
    -------
    lr_feedback : xarray DataArray
        3D DataArray containing radiative perturbations at TOA caused by
        changes in tropospheric lapse rate with coordinates of time, latitude,
        and longitude.

    planck_feedback : xarray DataArray
        3D DataArray containing radiative perturbations at TOA caused by
        vertically-uniform temperature change with coordinates of time,
        latitude, and longitude.
    """
    # get correct keys for all-sky or clear-sky
    t_key = "lw_t" if check_sky(sky) == "all-sky" else "lwclr_t"
    ts_key = "lw_ts" if sky == "all-sky" else "lwclr_ts"

    # if using RH as a state variable, read in water vapor kernels too
    if fixRH is True:
        qlw_key = "lw_q" if sky == "all-sky" else "lwclr_q"
        qsw_key = "sw_q" if sky == "all-sky" else "swclr_q"

    # check input coordinates
    ctrl_ta, pert_ta = (check_coords(d, ndim=4) for d in (ctrl_ta, pert_ta))
    ctrl_ts, ctrl_ps, pert_ts, pert_ps = (
        check_coords(d) for d in (ctrl_ts, ctrl_ps, pert_ts, pert_ps)
    )

    # check input units
    ctrl_ta = check_var_units(check_plev_units(ctrl_ta), "T")
    pert_ta = check_var_units(check_plev_units(pert_ta), "T")
    ctrl_ts = check_var_units(ctrl_ts, "T")
    pert_ts = check_var_units(pert_ts, "T")
    ctrl_ps = check_pres_units(ctrl_ps, "ctrl PS")
    pert_ps = check_pres_units(pert_ps, "pert PS")

    # check tropopause units if provided by user, else create dummy tropopause
    if pert_trop is None:
        pert_trop = make_tropo(pert_ps)
    else:
        pert_trop = check_coords(pert_trop)
        pert_trop = check_pres_units(pert_trop, "pert tropopause")

    # mask values below the surface & make climatology
    ctrl_ps_clim = make_clim(ctrl_ps)
    ctrl_ta_clim = make_clim(ctrl_ta)
    ctrl_ta_clim = ctrl_ta_clim.where(ctrl_ta_clim.plev < ctrl_ps_clim)
    ctrl_ts_clim = make_clim(ctrl_ts)

    # calculate change in air and surface skin temperature
    diff_ta = pert_ta - tile_data(ctrl_ta_clim, pert_ta)
    diff_ts = pert_ts - tile_data(ctrl_ts_clim, pert_ts)

    # read in and regrid temperature kernel
    kernel = check_plev(get_kern(kern))
    check_coverage(kernel, diff_ts, kern)
    regridder = xe.Regridder(
        kernel[t_key],
        diff_ts,
        method="bilinear",
        reuse_weights=False,
        periodic=True,
        extrap_method="nearest_s2d",
    )
    ta_kernel = tile_data(regridder(kernel[t_key]), diff_ta)
    ts_kernel = tile_data(regridder(kernel[ts_key], skipna=True), diff_ta)

    # repeat process for water vapor kernels if using RH
    if fixRH is True:
        qlw_kernel = tile_data(regridder(kernel[qlw_key]), diff_ta)
        qsw_kernel = tile_data(regridder(kernel[qsw_key]), diff_ta)
        # overwrite ta_kernel to include q kernel
        ta_kernel = ta_kernel + qlw_kernel + qsw_kernel

    # regrid temperature differences to kernel pressure levels
    # we have to extrapolate in case the lowest model plev is above the
    # kernel's.

    diff_ta = diff_ta.interp_like(ta_kernel, kwargs={"fill_value": "extrapolate"})

    # use get_dp in climkern.util to calculate layer thickness
    dp = get_dp(diff_ta, pert_ps, pert_trop, layer="troposphere")

    # calculate feedbacks
    # for lapse rate, use the deviation of the air temperature response
    # from vertically uniform warming
    lr_feedback = ((ta_kernel * (diff_ta - diff_ts).fillna(0)) * dp / 10000).sum(
        dim="plev", min_count=1
    )

    # for planck, assume vertically uniform warming and
    # account for surface temperature change
    planck_feedback = (ts_kernel * diff_ts) + (
        ta_kernel * xr.broadcast(diff_ts, diff_ta)[0].fillna(0) * dp / 10000
    ).sum(dim="plev", min_count=1)

    return (lr_feedback, planck_feedback)


def calc_q_feedbacks(
    ctrl_q: DataArray,
    ctrl_ta: DataArray,
    ctrl_ps: DataArray,
    pert_q: DataArray,
    pert_ps: DataArray,
    pert_trop: DataArray | None = None,
    kern: str = "GFDL",
    sky: str = "all-sky",
    loc: str = "TOA",
    method: int | str = 1,
) -> tuple[DataArray, DataArray]:
    """
    Calculate the raditive pertubations (W/m^2), LW & SW, at the TOA or surface from
    changes in specific humidity using user-specified kernel. Horizontal
    resolution is kept at input data's resolution.

    Parameters
    ----------
    ctrl_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of "1", "kg/kg", or "g/kg".

    ctrl_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of K.

    ctrl_ps : xarray DataArray
        DataArray containing surface pressure in the control simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        perturbed simulation. 4D with coordinates of time, latitude,
        longitude, and pressure level and units of "1", "kg/kg", or "g/kg".

    pert_ps : xarray DataArray
        DataArray containing surface pressure in the perturbed simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_trop : xarray DataArray, optional
        DataArray containing tropopause pressure in the perturbed simulation.
        3D with coordinates of time, latitude, and longitude and units of Pa
        or hPa. If not provided, ClimKern will assume a tropopause height of
        100 hPa at the equator, linearly descending with the cosine of
        latitude to 300 hPa at the poles.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    loc : string, optional
        String, either "TOA" or "SFC", specifying whether to calculate the feedbacks
        for the TOA or Surface

    method : int, optional
        Specifies the method to use to calculate the specific humidity
        feedback. Options 1, 2, and 3 use the change in the natural logarithm of
        specific humidity, while 4 uses the linear change. The options are:
        1 -- Uses the actual logarithm for both the specific humidity response
        and the normalization factor.
        2 -- Uses the fractional change approximation of logarithms only in the
        normalization factor, with the actual logarithm used in the specific humidity
        response.
        3 -- Uses the fractional change approximation of logarithms in the specific
        humidity response & normalization factor.
        4 -- Uses the linear change in specific humidity for both.

    Returns
    -------
    lw_q_feedback : xarray DataArray
        3D DataArray containing LW radiative perturbations at TOA or surface caused by
        changes in specific humidity with coordinates of time, latitude,
        and longitude.

    sw_q_feedback : xarray DataArray
        3D DataArray containing SW radiative perturbations at TOA or surface caused by
        changes in specific humidity with coordinates of time, latitude,
        and longitude.
    """
    # Issue warning if user provides old keywords for the method argument
    if method in ["pendergrass", "kramer", "zelinka", "linear"]:
        warnings.warn(
            "Name keywords are deprecated and will be removed"
            + ' from future versions of ClimKern. Please use "1", '
            + '"2", "3", or "4" instead.',
            FutureWarning,
            stacklevel=2,
        )
        mapping = {"pendergrass": 3, "kramer": 2, "zelinka": 1, "linear": 4}
        method = mapping[method]
    # get correct keys for all-sky or clear-sky
    qlw_key = "lw_q" if check_sky(sky) == "all-sky" else "lwclr_q"
    qsw_key = "sw_q" if sky == "all-sky" else "swclr_q"

    # check input coordinates
    ctrl_q, ctrl_ta, pert_q = (
        check_coords(d, ndim=4) for d in (ctrl_q, ctrl_ta, pert_q)
    )
    ctrl_ps, pert_ps = (check_coords(d) for d in (ctrl_ps, pert_ps))

    # check input units
    ctrl_ta = check_var_units(check_plev_units(ctrl_ta), "T")
    ctrl_q = check_var_units(check_plev_units(ctrl_q), "q")
    pert_q = check_var_units(check_plev_units(pert_q), "q")
    ctrl_ps = check_pres_units(ctrl_ps, "ctrl PS")
    pert_ps = check_pres_units(pert_ps, "pert PS")

    # check tropopause units if provided by user, else create dummy tropopause
    if pert_trop is None:
        pert_trop = make_tropo(pert_ps)
    else:
        pert_trop = check_coords(pert_trop)
        pert_trop = check_pres_units(pert_trop, "pert tropopause")

    # mask values below the surface & make climatology
    ctrl_ps_clim = make_clim(ctrl_ps)
    ctrl_q_clim = make_clim(ctrl_q)
    ctrl_q_clim = ctrl_q_clim.where(ctrl_q_clim.plev < ctrl_ps_clim)
    ctrl_ta_clim = make_clim(ctrl_ta)
    ctrl_ta_clim = ctrl_ta_clim.where(ctrl_ta_clim.plev < ctrl_ps_clim)

    # if q has units of unity or kg/kg, we will have to
    # multiply by 1000 later on to make it g/kg
    if ctrl_q.units in ["1", "kg/kg"]:
        conv_factor = 1000
    elif ctrl_q.units in ["g/kg"]:
        conv_factor = 1
    else:
        warnings.warn("Cannot determine units of q. Assuming kg/kg.", stacklevel=2)
        conv_factor = 1000

    # tile control climatology to match length of pert simulation time dim
    ctrl_q_clim_tiled = tile_data(ctrl_q_clim, pert_q)

    # calculate specific humidity response using user-specified method
    if method == 3:
        diff_q = (pert_q - ctrl_q_clim_tiled) / ctrl_q_clim_tiled
    elif method == 4:
        diff_q = pert_q - ctrl_q_clim_tiled
    elif method in [2, 1]:
        diff_q = np.log(pert_q.where(pert_q > 0)) - np.log(
            ctrl_q_clim_tiled.where(ctrl_q_clim_tiled > 0)
        )
    else:
        raise ValueError("Please select a valid choice for the method argument.")

    # read in and regrid water vapor kernel
    kernel = check_plev(get_kern(kern, loc))
    check_coverage(kernel, diff_q, kern)
    regridder = xe.Regridder(
        kernel[qlw_key],
        diff_q,
        method="bilinear",
        extrap_method="nearest_s2d",
        reuse_weights=False,
        periodic=True,
    )

    qlw_kernel = tile_data(regridder(kernel[qlw_key], skipna=True), diff_q)
    qsw_kernel = tile_data(regridder(kernel[qsw_key], skipna=True), diff_q)

    # regrid T/q to kernel pressure levels
    # we have to extrapolate in case the lowest model plev is above the
    # kernel's.
    kwargs = {"fill_value": "extrapolate"}
    diff_q = diff_q.interp_like(qlw_kernel, kwargs=kwargs)
    ctrl_q_clim = ctrl_q_clim.interp(plev=qlw_kernel.plev, kwargs=kwargs)
    ctrl_q_clim.plev.attrs["units"] = ctrl_q.plev.units
    ctrl_ta_clim = ctrl_ta_clim.interp(plev=qlw_kernel.plev, kwargs=kwargs)
    ctrl_ta_clim.plev.attrs["units"] = ctrl_ta.plev.units

    # create the normalization factor, which corresponds to the increase
    # in specific humidity for a 1K increate in temperature
    norm = tile_data(calc_q_norm(ctrl_ta_clim, ctrl_q_clim, method=method), diff_q)

    # use get_dp in climkern.util to calculate layer thickness
    dp = get_dp(diff_q, pert_ps, pert_trop, layer="troposphere")

    # calculate feedbacks
    qlw_feedback = (
        (qlw_kernel / norm * diff_q * conv_factor * dp / 10000)
        .sum(dim="plev", min_count=1)
        .drop_vars("units")
    )
    qsw_feedback = (
        (qsw_kernel / norm * diff_q * conv_factor * dp / 10000)
        .sum(dim="plev", min_count=1)
        .fillna(0)
    ).drop_vars("units")

    # one complication: CloudSat needs to be masked so we don't fill the NaNs
    # with zeros
    if kern == "CloudSat":
        qsw_feedback = qsw_feedback.where(
            qsw_kernel.sum(dim="plev", min_count=1).notnull()
        )

    return (qlw_feedback, qsw_feedback)


def calc_dCRE_SW(
    ctrl_FSNT: DataArray,
    pert_FSNT: DataArray,
    ctrl_FSNTC: DataArray,
    pert_FSNTC: DataArray,
) -> DataArray:
    """
    Calculate the change in the SW cloud radiative effect at the TOA.

    Parameters
    ----------
    ctrl_FSNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net shortwave flux
        at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.

    pert_FSNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net shortwave flux
        at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.

    ctrl_FSNTC : xarray DataArray
        Three-dimensional DataArray containing the clear-sky net shortwave
        flux at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.

    pert_FSNTC : xarray DataArray
        Three-dimensional DataArray containing the clear-sky net shortwave
        flux at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.


    Returns
    -------
    dCRE_SW : xarray DataArray
        Three-dimensional DataArray containing the change in shortwave cloud
        radiative effect at the top-of-atmosphere with coords of time, lat,
        and lon and units of Wm^-2. positive = downwards.
    """
    # double check the signs of SW fluxes
    sw_coeff = -1 if ctrl_FSNT.mean() < 0 else 1

    ctrl_CRE_SW = sw_coeff * (ctrl_FSNT - ctrl_FSNTC)
    ctrl_CRE_SW_clim = make_clim(ctrl_CRE_SW)
    pert_CRE_SW = sw_coeff * (pert_FSNT - pert_FSNTC)

    ctrl_CRE_SW_tiled = tile_data(ctrl_CRE_SW_clim, pert_CRE_SW)

    return pert_CRE_SW - ctrl_CRE_SW_tiled


def calc_dCRE_LW(
    ctrl_FLNT: DataArray,
    pert_FLNT: DataArray,
    ctrl_FLNTC: DataArray,
    pert_FLNTC: DataArray,
) -> DataArray:
    """
    Calculate the change in the LW cloud radiative effect at the TOA.

    Parameters
    ----------
    ctrl_FLNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net longwave flux
        at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.

    pert_FLNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net longwave flux
        at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.

    ctrl_FLNTC : xarray DataArray
        Three-dimensional DataArray containing the clear-sky net longwave flux
        at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.

    pert_FLNTC : xarray DataArray
        Three-dimensional DataArray containing the clear-sky net longwave flux
        at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.


    Returns
    -------
    dCRE_LW : xarray DataArray
        Three-dimensional DataArray containing the change in longwave cloud
        radiative effect at the top-of-atmosphere with coords of time, lat,
        and lon and units of Wm^-2. positive = downwards.
    """
    # double check the signs of LW/SW fluxes
    lw_coeff = -1 if ctrl_FLNT.mean() > 0 else 1

    ctrl_CRE_LW = lw_coeff * (ctrl_FLNT - ctrl_FLNTC)
    ctrl_CRE_LW_clim = make_clim(ctrl_CRE_LW)
    pert_CRE_LW = lw_coeff * (pert_FLNT - pert_FLNTC)

    ctrl_CRE_LW_tiled = tile_data(ctrl_CRE_LW_clim, pert_CRE_LW)

    return pert_CRE_LW - ctrl_CRE_LW_tiled


def calc_cloud_LW(
    t_as: DataArray,
    t_cs: DataArray,
    q_lwas: DataArray,
    q_lwcs: DataArray,
    dCRE_lw: DataArray,
    rf_lwas: DataArray | None = None,
    rf_lwcs: DataArray | None = None,
) -> DataArray:
    """
    Calculate the radiative perturbation from the longwave cloud feedback
    using the adjustment method outlined in Soden et al. (2008).

    Parameters
    ----------
    t_as : xarray DataArray
        DataArray containing the vertically integrated all-sky radiative
        perturbation at the TOA from the total temperature feedback. The
        total temperature feedback is the sum of the Planck and lapse rate
        feedbacks. Should have dims of lat, lon, and time.

    t_cs : xarray DataArray
        DataArray containing the vertically integrated clear-sky radiative
        perturbation at the TOA from the total temperature feedback. The
        total temperature feedback is the sum of the Planck and lapse rate
        feedbacks. Should have dims of lat, lon, and time.

    q_lwas : xarray DataArray
        DataArray containing the vertically integrated LW all-sky radiative
        perturbation at the TOA from the water vapor feedback. Should have
        coords of lat, lon, and time.

    q_lwcs : xarray DataArray
        DataArray containing the vertically integrated LW clear-sky radiative
        perturbation at the TOA from the water vapor feedback. Should have
        coords of lat, lon, and time.

    dCRE_lw : xarray DataArray
        DataArray containing the change in LW cloud radiative effect at the
        TOA with coords of time, lat, and lon and units of Wm^-2. positive
        = downwards.

    rf_lwas : xarray DataArray
        DataArray containing the LW all-sky radiative forcing
        in units of Wm^-2 with coords of lat, lon, and time. Defaults to DataArray of
        0 if not provided by user. positive = downwards. Its sign is not
        checked, so a forcing oriented positive = upwards must be made negative
        before it is passed in.

    rf_lwcs : xarray DataArray
        DataArray containing the LW clear-sky radiative forcing
        in units of Wm^-2 with coords of lat, lon, and time. Defaults to DataArray of
        0 if not provided by user. positive = downwards. Its sign is not
        checked, so a forcing oriented positive = upwards must be made negative
        before it is passed in.

    Returns
    -------
    lw_cld_feedback : xarray DataArray
        Three-dimensional DataArray containing the TOA radiative perturbation
        from the longwave cloud feedback.
    """
    # Assume all are on the same horizontal grid.
    # water vapor cloud masking term
    dq_lw = q_lwcs - q_lwas

    # Check to make sure that either both or neither of rfs were provided
    if (rf_lwas is None) != (rf_lwcs is None):
        raise ValueError("Either both or neither of rf_lw terms must be specified.")
    # The check above rules out exactly-one-None, so if either is None both are.
    if rf_lwas is None or rf_lwcs is None:
        rf_lwas = xr.zeros_like(dq_lw)
        rf_lwcs = xr.zeros_like(dq_lw)

    # temperature cloud masking term
    dt = t_cs - t_as

    # RF cloud masking term
    dRF_lw = rf_lwcs - rf_lwas

    # calculate longwave cloud feedback
    lw_cld_feedback = dCRE_lw + dt + dq_lw + dRF_lw

    return lw_cld_feedback


def calc_cloud_SW(
    alb_as: DataArray,
    alb_cs: DataArray,
    q_swas: DataArray,
    q_swcs: DataArray,
    dCRE_sw: DataArray,
    rf_swas: DataArray | None = None,
    rf_swcs: DataArray | None = None,
) -> DataArray:
    """
    Calculate the radiative perturbation from the shortwave cloud feedback
    using the adjustment method outlined in Soden et al. (2008).

    Parameters
    ----------
    alb_as : xarray DataArray
        DataArray containing the all-sky radiative perturbation at the TOA
        from the surface albedo feedback. Should have coords of lat, lon, and
        time.

    alb_cs : xarray DataArray
        DataArray containing the clear-sky radiative perturbation at the TOA
        from the surface albedo feedback. Should have coords of lat, lon, and
        time.

    q_swas : xarray DataArray
        DataArray containing the vertically integrated all-sky LW radiative
        perturbation at the TOA from the shortwave water vapor feedback.
        Should have coords of lat, lon, and time.

    q_swcs : xarray DataArray
        DataArray containing the vertically integrated clear-sky LW radiative
        perturbation at the TOA from the shortwave water vapor feedback.
        Should have coords of lat, lon, and time.

    dCRE_sw : xarray DataArray
        Three-dimensional DataArray containing the change in shortwave cloud
        radiative effect at the top-of-atmosphere with coords of time, lat,
        and lon and units of Wm^-2. positive = downwards.

    rf_swas : xarray DataArray
        The shortwave all-sky radiative forcing in units of
        Wm^-2 with coords of lat, lon, and time. Defaults to DataArray of 0
        if not provided by the user.

    rf_swcs : xarray DataArray
        The shortwave clear-sky radiative forcing in units of
        Wm^-2 with coords of lat, lon, and time. Defaults to DataArray of 0
        if not provided by the user.

    Returns
    -------
    sw_cld_feedback : xarray DataArray
        Three-dimensional DataArray containing the TOA radiative perturbation
        from the shortwave cloud feedback.
    """
    # For now, we will assume all are on the same grid.
    # water vapor cloud masking term
    dq_sw = q_swcs - q_swas

    # Check to make sure that either both or neither of rfs were provided
    if (rf_swas is None) != (rf_swcs is None):
        raise ValueError("Either both or neither of rf_sw terms must be specified.")
    # The check above rules out exactly-one-None, so if either is None both are.
    if rf_swas is None or rf_swcs is None:
        rf_swas = xr.zeros_like(dq_sw)
        rf_swcs = xr.zeros_like(dq_sw)

    # surface albedo cloud masking term
    dalb = alb_cs - alb_as

    # RF cloud masking term
    dRF_sw = rf_swcs - rf_swas

    # calculate longwave cloud feedback
    sw_cld_feedback = dCRE_sw + dalb + dq_sw + dRF_sw

    return sw_cld_feedback


def calc_cloud_LW_res(
    ctrl_FLNT: DataArray,
    pert_FLNT: DataArray,
    t_lw: DataArray,
    q_lw: DataArray,
    rf_lw: DataArray | None = None,
) -> DataArray:
    """
    Calculate the radiative perturbation from the longwave cloud feedback
    using the residual method outlined in Soden & Held (2006).

    Parameters
    ----------
    ctrl_FLNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net longwave flux
        at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.

    pert_FLNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net longwave flux
        at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards.

    t_lw : xarray DataArray
        DataArray containing the vertically integrated all-sky radiative
        perturbation at the TOA from the total temperature feedback. The
        total temperature feedback is the sum of the Planck and lapse rate
        feedbacks. Should have dims of lat, lon, and time.

    q_lw : xarray DataArray
        DataArray containing the vertically integrated LW all-sky radiative
        perturbation at the TOA from the water vapor feedback. Should have
        coords of lat, lon, and time.

    rf_lw : xarray DataArray
        The longwave all-sky radiative forcing in units of Wm^-2
        with coords of lat, lon, and time. Defaults to DataArray of 0
        if not provided by the user. positive = downwards. Unlike the
        fluxes, its sign is not checked, so a forcing oriented
        positive = upwards must be made negative before it is passed in.

    Returns
    -------
    lw_cld_feedback : xarray DataArray
        Three-dimensional DataArray containing the TOA radiative perturbation
        from the longwave cloud feedback.
    """
    # Calculate ΔR as the difference in net longwave flux
    # double check that sign is correct first, though
    lw_coeff = 1 if ctrl_FLNT.mean() < 0 else -1
    dR_lw = lw_coeff * (pert_FLNT - ctrl_FLNT)

    # Set rf to 0 if not provided
    if rf_lw is None:
        rf_lw = xr.zeros_like(dR_lw)
    elif lw_coeff == -1:
        # the mean TOA is negative; user is probably using positive = up
        # rf_lw is used as given, so flag a possible sign mismatch
        warnings.warn(
            "ctrl_FLNT appears to be oriented positive = upwards, so the LW "
            "fluxes were flipped to positive = downwards. rf_lw is used as given "
            "and must be oriented positive = downwards; make it negative if it is "
            "positive = upwards.",
            UserWarning,
            stacklevel=2,
        )

    lw_cld_feedback = dR_lw - rf_lw - t_lw - q_lw
    return lw_cld_feedback


def calc_cloud_SW_res(
    ctrl_FSNT: DataArray,
    pert_FSNT: DataArray,
    q_sw: DataArray,
    alb_sw: DataArray,
    rf_sw: DataArray | None = None,
) -> DataArray:
    """
    Calculate the radiative perturbation from the shortwave cloud feedback
    using the residual method outlined in Soden & Held (2006).

    Parameters
    ----------
    ctrl_FSNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net shortwave flux
        at the top-of-atmosphere in the control simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.

    pert_FSNT : xarray DataArray
        Three-dimensional DataArray containing the all-sky net shortwave flux
        at the top-of-atmosphere in the perturbed simulation
        with coords of time, lat, and lon and units of Wm^-2. It should be
        oriented such that positive = downwards/incoming.

    q_sw : xarray DataArray
        DataArray containing the vertically integrated all-sky LW radiative
        perturbation at the TOA from the shortwave water vapor feedback.
        Should have coords of lat, lon, and time.

    alb_sw : xarray DataArray
        DataArray containing the all-sky radiative perturbation at the TOA
        from the surface albedo feedback. Should have coords of lat, lon, and
        time.

    rf_sw : xarray DataArray
        The shortwave all-sky radiative forcing in units of Wm^-2
        with coords of lat, lon, and time. This is usually the stratosphere-
        adjusted RF. Defaults to DataArray of 0 if not provided by the user.

    Returns
    -------
    sw_cld_feedback : xarray DataArray
        Three-dimensional DataArray containing the TOA radiative perturbation
        from the shortwave cloud feedback.
    """
    # Calculate ΔR as the difference in net shortwave flux
    dR_sw = pert_FSNT - ctrl_FSNT

    # Set rf to 0 if not provided
    if rf_sw is None:
        rf_sw = xr.zeros_like(dR_sw)

    sw_cld_feedback = dR_sw - rf_sw - q_sw - alb_sw
    return sw_cld_feedback


def calc_strato_T(
    ctrl_ta: DataArray,
    pert_ta: DataArray,
    pert_ps: DataArray,
    pert_trop: DataArray | None = None,
    kern: str = "GFDL",
    sky: str = "all-sky",
) -> DataArray:
    """
    Calculate the raditive pertubations (W/m^2) at the TOA from changes in
    statosphere air temperature using user-specified kernel. Horizontal
    resolution is kept at input data's resolution.

    Parameters
    ----------
    ctrl_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of K.

    pert_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        perturbed simulation. 4D with coordinates of time, latitude,
        longitude, and pressure level and units of K.

    pert_ps : xarray DataArray
        DataArray containing surface pressure in the perturbed simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_trop : xarray DataArray, optional
        DataArray containing tropopause pressure in the perturbed simulation.
        3D with coordinates of time, latitude, and longitude and units of Pa
        or hPa. If not provided, ClimKern will assume a tropopause height of
        100 hPa at the equator, linearly descending with the cosine of
        latitude to 300 hPa at the poles.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    Returns
    -------
    T_feedback : xarray DataArray
        3D DataArray containing the vertically integrated radiative
        perturbations caused by changes in stratospheric temperature.
        Has coordinates of time, lat, and lon.
    """
    # get correct keys for all-sky or clear-sky
    t_key = "lw_t" if check_sky(sky) == "all-sky" else "lwclr_t"

    # check input coordinates
    ctrl_ta, pert_ta = (check_coords(d, ndim=4) for d in (ctrl_ta, pert_ta))
    pert_ps = check_coords(pert_ps)

    # check input units
    ctrl_ta = check_var_units(check_plev_units(ctrl_ta), "T")
    pert_ta = check_var_units(check_plev_units(pert_ta), "T")
    pert_ps = check_pres_units(pert_ps, "pert PS")

    # check tropopause units if provided by user, else create dummy tropopause
    if pert_trop is None:
        pert_trop = make_tropo(pert_ps)
    else:
        pert_trop = check_coords(pert_trop)
        pert_trop = check_pres_units(pert_trop, "pert tropopause")

    # make climatology
    ctrl_ta_clim = make_clim(ctrl_ta)

    # calculate change in air temperature
    diff_ta = pert_ta - tile_data(ctrl_ta_clim, pert_ta)

    # read in and regrid temperature kernel
    kernel = check_plev(get_kern(kern))
    check_coverage(kernel, diff_ta, kern)
    regridder = xe.Regridder(
        kernel[t_key],
        diff_ta,
        method="bilinear",
        reuse_weights=False,
        periodic=True,
        extrap_method="nearest_s2d",
    )
    ta_kernel = tile_data(regridder(kernel[t_key]), diff_ta)

    # regrid diff_ta to kernel pressure levels
    diff_ta = diff_ta.interp_like(ta_kernel, kwargs={"fill_value": "extrapolate"})

    # use get_function in climkern.util to calculate layer thickness
    dp = get_dp(diff_ta, pert_ps, pert_trop, layer="stratosphere")

    # calculate total temperature feedback
    T_feedback = ((ta_kernel * diff_ta.fillna(0)) * dp / 10000).sum(
        dim="plev", min_count=1
    )

    return T_feedback


def calc_strato_q(
    ctrl_q: DataArray,
    ctrl_ta: DataArray,
    pert_q: DataArray,
    pert_ps: DataArray,
    pert_trop: DataArray | None = None,
    kern: str = "GFDL",
    sky: str = "all-sky",
    method: int | str = 1,
) -> tuple[DataArray, DataArray]:
    """
    Calculate the raditive pertubations (W/m^2), LW & SW, at the TOA from
    changes in stratospheric specific humidity using user-specified kernel.
    Horizontal resolution is kept at input data's resolution.

    Parameters
    ----------
    ctrl_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of "1", "kg/kg", or "g/kg".

    ctrl_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the
        control simulation. 4D with coordinates of time, latitude, longitude,
        and pressure level and units of K.

    pert_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        perturbed simulation. 4D with coordinates of time, latitude,
        longitude, and pressure level and units of "1", "kg/kg", or "g/kg".

    pert_ps : xarray DataArray
        DataArray containing surface pressure in the perturbed simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_trop : xarray DataArray, optional
        DataArray containing tropopause pressure in the perturbed simulation.
        3D with coordinates of time, latitude, and longitude and units of Pa
        or hPa. If not provided, ClimKern will assume a tropopause height of
        100 hPa at the equator, linearly descending with the cosine of
        latitude to 300 hPa at the poles.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    method : int, optional
        Specifies the method to use to calculate the specific humidity
        feedback. Options 1, 2, and 3 use the change in the natural logarithm of
        specific humidity, while 4 uses the linear change. The options are:
        1 -- Uses the actual logarithm for both the specific humidity response
        and the normalization factor.
        2 -- Uses the fractional change approximation of logarithms only in the
        normalization factor, with the actual logarithm used in the specific humidity
        response.
        3 -- Uses the fractional change approximation of logarithms in the specific
        humidity response & normalization factor.
        4 -- Uses the linear change in specific humidity for both.

    Returns
    -------
    lw_q_feedback : xarray DataArray
        3D DataArray containing the vertically integrated radiative
        perturbations from changes in specific humidity in the stratosphere
        (longwave). Has coordinates of time, lat, and lon.

    sw_q_feedback : xarray DataArray
        3D DataArray containing the vertically integrated radiative
        perturbations from changes in specific humidity in the stratosphere
        (shortwave). Has coordinates of time, lat, and lon.
    """
    # Issue warning if user provides old keywords for the method argument
    if method in ["pendergrass", "kramer", "zelinka", "linear"]:
        warnings.warn(
            "Name keywords are deprecated and will be removed"
            + ' from future versions of ClimKern. Please use "1", '
            + '"2", "3", or "4" instead.',
            FutureWarning,
            stacklevel=2,
        )
        mapping = {"pendergrass": 3, "kramer": 2, "zelinka": 1, "linear": 4}
        method = mapping[method]

    # get correct keys for all-sky or clear-sky
    qlw_key = "lw_q" if check_sky(sky) == "all-sky" else "lwclr_q"
    qsw_key = "sw_q" if sky == "all-sky" else "swclr_q"

    # check input coordinates
    ctrl_q, ctrl_ta, pert_q = (
        check_coords(d, ndim=4) for d in (ctrl_q, ctrl_ta, pert_q)
    )
    pert_ps = check_coords(pert_ps)

    # check input units
    ctrl_ta = check_var_units(check_plev_units(ctrl_ta), "T")
    ctrl_q = check_var_units(check_plev_units(ctrl_q), "q")
    pert_q = check_var_units(check_plev_units(pert_q), "q")
    pert_ps = check_pres_units(pert_ps, "pert PS")

    # check tropopause units if provided by user, else create dummy tropopause
    if pert_trop is None:
        pert_trop = make_tropo(pert_ps)
    else:
        pert_trop = check_coords(pert_trop)
        pert_trop = check_pres_units(pert_trop, "pert tropopause")

    # make climatology
    ctrl_q_clim = make_clim(ctrl_q)
    ctrl_ta_clim = make_clim(ctrl_ta)

    # if q has units of unity or kg/kg, we will have to
    # multiply by 1000 later on to make it g/kg
    if ctrl_q.units in ["1", "kg/kg"]:
        conv_factor = 1000
    elif ctrl_q.units in ["g/kg"]:
        conv_factor = 1
    else:
        warnings.warn("Cannot determine units of q. Assuming kg/kg.", stacklevel=2)
        conv_factor = 1000

    # tile control climatology to match length of pert simulation time dim
    ctrl_q_clim_tiled = tile_data(ctrl_q_clim, pert_q)

    if method == 3:
        diff_q = (pert_q - ctrl_q_clim_tiled) / ctrl_q_clim_tiled
    elif method == 4:
        diff_q = pert_q - ctrl_q_clim_tiled
    elif method in [2, 1]:
        diff_q = np.log(pert_q) - np.log(ctrl_q_clim_tiled)
    else:
        raise ValueError("Please select a valid choice for the method argument.")

    # read in and regrid water vapor kernel
    kernel = check_plev(get_kern(kern))
    check_coverage(kernel, diff_q, kern)
    regridder = xe.Regridder(
        kernel[qlw_key],
        diff_q,
        method="bilinear",
        extrap_method="nearest_s2d",
        reuse_weights=False,
        periodic=True,
    )

    qlw_kernel = tile_data(regridder(kernel[qlw_key], skipna=True), diff_q)
    qsw_kernel = tile_data(regridder(kernel[qsw_key], skipna=True), diff_q)

    # regrid diff_q, ctrl_q_clim, and ctrl_ta_clim to kernel pressure levels
    kwargs = {"fill_value": "extrapolate"}
    diff_q = diff_q.interp_like(qlw_kernel, kwargs=kwargs)
    ctrl_q_clim = ctrl_q_clim.interp(plev=qlw_kernel.plev, kwargs=kwargs)
    ctrl_q_clim.plev.attrs["units"] = ctrl_q.plev.units
    ctrl_ta_clim = ctrl_ta_clim.interp(plev=qlw_kernel.plev, kwargs=kwargs)
    ctrl_ta_clim.plev.attrs["units"] = ctrl_ta.plev.units

    # create the normalization factor, which corresponds to the increase
    # in specific humidity for a 1K increate in temperature
    norm = tile_data(calc_q_norm(ctrl_ta_clim, ctrl_q_clim, method=method), diff_q)

    # use get_function in climkern.util to calculate layer thickness
    dp = get_dp(diff_q, pert_ps, pert_trop, layer="stratosphere")

    # calculate feedbacks
    qlw_feedback = (qlw_kernel / norm * diff_q * conv_factor * dp / 10000).sum(
        dim="plev", min_count=1
    )
    qsw_feedback = (
        (qsw_kernel / norm * diff_q * conv_factor * dp / 10000)
        .sum(dim="plev", min_count=1)
        .fillna(0)
    )

    # one complication: CloudSat needs to be masked so we don't fill the NaNs
    # with zeros
    if kern == "CloudSat":
        qsw_feedback = qsw_feedback.where(
            qsw_kernel.sum(dim="plev", min_count=1).notnull()
        )

    return (qlw_feedback, qsw_feedback)


def calc_RH_feedback(
    ctrl_q: DataArray,
    ctrl_ta: DataArray,
    ctrl_ps: DataArray,
    pert_q: DataArray,
    pert_ta: DataArray,
    pert_ps: DataArray,
    pert_trop: DataArray | None = None,
    kern: str = "GFDL",
    sky: str = "all-sky",
    method: int | str = 1,
) -> DataArray:
    """
    Calculate the TOA radiative perturbations from changes in relative
    humidity following Held & Shell (2012). Horizontal resolution is
    kept at input data's resolution.

    Parameters
    ----------
    ctrl_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        control simulation. Must be 4D with coords of time, lat, lon, and plev
        with units of either "1", "kg/kg", or "g/kg".

    ctrl_ta : xarray DataArray
        DataArray containing air temperature on pressure levels in the control
        simulation. Must be 4D with coords of time, lat, lon, and plev with
        units "K".

    ctrl_ps : xarray DataArray
        DataArray containing surface pressure in the control simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_q : xarray DataArray
        DataArray containing specific humidity on pressure levels in the
        perturbed simulation. 4D with coordinates of time, latitude,
        longitude, and pressure level and units of "1", "kg/kg", or "g/kg".

    pert_ps : xarray DataArray
        DataArray containing surface pressure in the perturbed simulation. 3D
        with coordinates of time, latitude, and longitude and units of Pa or
        hPa.

    pert_trop : xarray DataArray, optional
        DataArray containing tropopause pressure in the perturbed simulation.
        3D with coordinates of time, latitude, and longitude and units of Pa
        or hPa. If not provided, ClimKern will assume a tropopause height of
        100 hPa at the equator, linearly descending with the cosine of
        latitude to 300 hPa at the poles.

    kern : string, optional
        String specifying the name of the desired kernel. Defaults to "GFDL".

    sky : string, optional
        String, either "all-sky" or "clear-sky", specifying whether to
        calculate the all-sky or clear-sky feedbacks. Defaults to "all-sky".

    method : int, optional
        Specifies the method to use to calculate the specific humidity
        feedback. Options 1, 2, and 3 use the change in the natural logarithm of
        specific humidity, while 4 uses the linear change. The options are:
        1 -- Uses the actual logarithm for both the specific humidity response
        and the normalization factor.
        2 -- Uses the fractional change approximation of logarithms only in the
        normalization factor, with the actual logarithm used in the specific humidity
        response.
        3 -- Uses the fractional change approximation of logarithms in the specific
        humidity response & normalization factor.
        4 -- Uses the linear change in specific humidity for both.

    Returns
    -------
    RH_feedback : xarray DataArray
        3D DataArray containing the vertically integrated radiative
        perturbations from changes in relative humidity (LW+SW).
        Has coordinates of time, lat, and lon.
    """
    # Issue warning if user provides old keywords for the method argument
    if method in ["pendergrass", "kramer", "zelinka", "linear"]:
        warnings.warn(
            "Name keywords are deprecated and will be removed"
            + ' from future versions of ClimKern. Please use "1", '
            + '"2", "3", or "4" instead.',
            FutureWarning,
            stacklevel=2,
        )
        mapping = {"pendergrass": 3, "kramer": 2, "zelinka": 1, "linear": 4}
        method = mapping[method]

    # get correct keys for all-sky or clear-sky
    qlw_key = "lw_q" if check_sky(sky) == "all-sky" else "lwclr_q"
    qsw_key = "sw_q" if sky == "all-sky" else "swclr_q"

    # check input coordinates
    ctrl_q, ctrl_ta, pert_q, pert_ta = (
        check_coords(d, ndim=4) for d in (ctrl_q, ctrl_ta, pert_q, pert_ta)
    )
    ctrl_ps, pert_ps = (check_coords(d) for d in (ctrl_ps, pert_ps))

    # check input units
    ctrl_ta = check_var_units(check_plev_units(ctrl_ta), "T")
    pert_ta = check_var_units(check_plev_units(pert_ta), "T")
    ctrl_q = check_var_units(check_plev_units(ctrl_q), "q")
    pert_q = check_var_units(check_plev_units(pert_q), "q")
    ctrl_ps = check_pres_units(ctrl_ps, "ctrl PS")
    pert_ps = check_pres_units(pert_ps, "pert PS")

    # check tropopause units if provided by user, else create dummy tropopause
    if pert_trop is None:
        pert_trop = make_tropo(pert_ps)
    else:
        pert_trop = check_coords(pert_trop)
        pert_trop = check_pres_units(pert_trop, "pert tropopause")

    # make climatology
    ctrl_ps_clim = make_clim(ctrl_ps)
    ctrl_q_clim = make_clim(ctrl_q)
    ctrl_q_clim = ctrl_q_clim.where(ctrl_q_clim.plev < ctrl_ps_clim)
    ctrl_ta_clim = make_clim(ctrl_ta)
    ctrl_ta_clim = ctrl_ta_clim.where(ctrl_ta_clim.plev < ctrl_ps_clim)

    # if q has units of unity or kg/kg, we will have to
    # multiply by 1000 later on to make it g/kg
    if ctrl_q.units in ["1", "kg/kg"]:
        conv_factor = 1000
    elif ctrl_q.units in ["g/kg"]:
        conv_factor = 1
    else:
        warnings.warn("Cannot determine units of q. Assuming kg/kg.", stacklevel=2)
        conv_factor = 1000

    # tile control climatology to match length of pert simulation time dim
    ctrl_q_clim_tiled = tile_data(ctrl_q_clim, pert_q)

    if method == 3:
        diff_q = (pert_q - ctrl_q_clim_tiled) / ctrl_q_clim_tiled
    elif method == 4:
        diff_q = pert_q - ctrl_q_clim_tiled
    elif method in [2, 1]:
        diff_q = np.log(pert_q) - np.log(ctrl_q_clim_tiled)
    else:
        raise ValueError("Please select a valid choice for the method argument.")

    # for the RH feedback, we also need the T response
    diff_ta = pert_ta - tile_data(ctrl_ta_clim, pert_ta)

    # read in and regrid water vapor kernel
    kernel = check_plev(get_kern(kern))
    check_coverage(kernel, diff_q, kern)
    regridder = xe.Regridder(
        kernel[qlw_key],
        diff_q,
        method="bilinear",
        extrap_method="nearest_s2d",
        reuse_weights=False,
        periodic=True,
    )
    q_kernel = kernel[qlw_key] + kernel[qsw_key]
    q_kernel = tile_data(regridder(q_kernel, skipna=True), diff_q)

    # regrid diff_q, ctrl_q_clim, and ctrl_ta_clim to kernel pressure levels
    kwargs = {"fill_value": "extrapolate"}
    diff_q = diff_q.interp_like(q_kernel, kwargs=kwargs)
    diff_ta = diff_ta.interp_like(q_kernel, kwargs=kwargs)
    ctrl_q_clim = ctrl_q_clim.interp(plev=q_kernel.plev, kwargs=kwargs)
    ctrl_q_clim.plev.attrs["units"] = ctrl_q.plev.units
    ctrl_ta_clim = ctrl_ta_clim.interp(plev=q_kernel.plev, kwargs=kwargs)
    ctrl_ta_clim.plev.attrs["units"] = ctrl_ta.plev.units

    # create the normalization factor, which corresponds to the increase
    # in specific humidity for a 1K increate in temperature
    norm = tile_data(calc_q_norm(ctrl_ta_clim, ctrl_q_clim, method=method), diff_q)

    # use get_dp in climkern.util to calculate layer thickness
    dp = get_dp(diff_q, pert_ps, pert_trop, layer="troposphere")

    # calculate RH_feedback
    RH_feedback = (
        (
            (q_kernel / norm * diff_q * conv_factor * dp / 10000)
            - (q_kernel * diff_ta * dp / 10000)
        )
        .sum(dim="plev", min_count=1)
        .fillna(0)
    )

    # one complication: CloudSat needs to be masked so we don't fill the NaNs
    # with zeros
    if kern == "CloudSat":
        RH_feedback = RH_feedback.where(q_kernel.sum(dim="plev", min_count=1).notnull())

    return RH_feedback


def tutorial_data(label: str) -> xr.Dataset:
    """
    Retrieve tutorial data which should be located in the package's
    "data" folder.

    Parameters
    ----------
    label : string
        Specifies which data to access. Choices are "ctrl", "pert", "IRF", "adjRF",
        or "ERF" for the 1xCO2, 2xCO2, instantaneous radiative forcing,
        stratosphere-adjusted radiative forcing, and effective radiative forcing,
        respectively.

    Returns
    -------
    data : xarray Dataset
        Requested tutorial dataset.
    """
    if label not in ["ctrl", "pert", "IRF", "adjRF", "ERF"]:
        raise ValueError("Invalid data name. See docstring for options.")
    return _open_dataset(f"tutorial_data/{label}.nc")


def spat_avg(
    data: DataArray, lat_bound_s: float = -90, lat_bound_n: float = 90
) -> DataArray:
    """
    Compute the spatial average while weighting for cos(latitude), optionally
    specifying latitudinal boundaries.

    Parameters
    ----------
    data : Xarray DataArray
        3D input data over which to compute the spatial average.

    lat_bound_s : float, optional
        Latitude of the southern boundary of the area over which to average.
        Defaults to -90 to compute a global average.

    lat_bound_n : float, optional
        Latitude of the northern boundary of the area over which to average.
        Defaults to 90 to compute a global average.

    Returns
    -------
    avg : Xarray DataArray
        New spatially averaged DataArray with latitude and longitude
        coordinates now removed.
    """
    # check coords, constrain area of interest, and take zonal mean
    data = check_coords(data).sel(lat=slice(lat_bound_s, lat_bound_n)).mean(dim="lon")
    # compute weights
    weights = np.cos(np.deg2rad(data.lat)) / np.cos(np.deg2rad(data.lat)).sum()

    # compute average
    avg = (data * weights).sum(dim="lat")

    # return avg
    return avg
