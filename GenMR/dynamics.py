
# Copyright (C) 2025-2026 Mignan Risk Analytics GmbH
#
# GenMR_SCOR is free software: you can redistribute it and/or modify it
# under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# GenMR_SCOR is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with GenMR_SCOR. If not, see <http://www.gnu.org/licenses/>.


"""
GenMR Dynamics Modelling
========================

This module provides functions to quantify peril interactions and temporal dependencies - IN CONSTRUCTION.

:Author: Arnaud Mignan, Mignan Risk Analytics GmbH
:Version: 1.2.3
:Date: 2026-12-30
:License: AGPL-3
"""

import numpy as np
import pandas as pd
import copy

from tqdm import tqdm, trange

from scipy.spatial.distance import cdist
from scipy.special import ndtri
from skimage import measure

from GenMR import environment as GenMR_env
from GenMR import perils as GenMR_perils
from GenMR import utils as GenMR_utils



def get_consecutive_days(mask):
    '''
    Split a boolean daily mask into runs of consecutive True days.

    Parameters
    ----------
    mask : ndarray of bool, shape (Ndays,)
        Daily condition (e.g., T >= T_th, ascent day).

    Returns
    -------
    list_True : list of ndarray
        Zero-based day indices of each run.
    '''
    ind_True = np.where(mask)[0]
    list_True = np.split(ind_True, np.where(np.diff(ind_True) > 1)[0] + 1) if len(ind_True) else []
    return list_True


#####################
## EMERGENT PERILS ##
#####################

## TEMPERATURE TIME SERIES ##
def sample_DT_adv_daily(par_HW, rng, Ndays = 365):
    '''
    Sample daily advective temperature anomalies with persistent regime blocks.

    Each block has a geometrically distributed duration (mean given by
    ``block_days``) and a single anomaly sampled from the 3-Gaussian
    advective model.

    Parameters
    ----------
    par_HW : dict
        Heatwave parameters. Must contain:
        - ``lat_deg`` : float
            Latitude (degrees), used by the advective model.
        - ``block_days`` : float
            Mean regime persistence (days).
    rng : numpy.random.Generator
        Random number generator.
    Ndays : int, optional
        Number of days to simulate (default: 365).

    Returns
    -------
    DT_adv : ndarray, shape (Ndays,)
        Daily advective temperature anomalies (°C).
    '''
    nblk = int(3 * Ndays / par_HW['block_days'])   #  safety buffer to ensure full-year coverage
    Dt_anom = rng.geometric(1. / par_HW['block_days'], size = nblk)
    Dt_anom = Dt_anom[:np.searchsorted(np.cumsum(Dt_anom), Ndays) + 1]
    val = GenMR_perils.HazardFootprintGenerator.sample_T_advectivemodel(np.zeros(len(Dt_anom)), par_HW['lat_deg'], rng)

    DT_adv = np.repeat(val, Dt_anom)[:Ndays]
    return DT_adv

def gen_T_daily(T0, par_HW, rng):
    '''
    Generate daily temperatures for one year at the reference location.

    Daily temperature is composed of a seasonal reference temperature,
    a yearly temperature shift, persistent advective regime anomalies,
    and daily AR(1) temperature fluctuations.

    Parameters
    ----------
    T0 : ndarray, shape (Ndays,)
        Seasonal reference temperature (°C).
    par_HW : dict
        Heatwave model parameters. Must contain:
        - ``sigmaT_yearly`` : float
            Standard deviation of the yearly temperature shift (°C).
        - ``AR1`` : sequence of float
            AR(1) parameters: [correlation phi, innovation standard deviation (°C)].
        - ``lat_deg`` : float
            Latitude (degrees), used by the advective model.
        - ``block_days`` : float
            Mean persistence of the advective regime (days).
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    T : ndarray, shape (Ndays,)
        Daily temperatures (°C).
    DT_adv : ndarray, shape (Ndays,)
        Daily advective temperature anomalies (°C), which drive the rain regime.
    '''
    Ndays = len(T0)
    DT_yr = rng.normal(0, par_HW['sigmaT_yearly'])
    DT_adv = sample_DT_adv_daily(par_HW, rng, Ndays = Ndays)
    DT_day = GenMR_utils.sample_x_AR1process(0., Ndays, par_HW['AR1'][0], par_HW['AR1'][1], rng)
    return T0 + DT_yr + DT_adv + DT_day, DT_adv


## PRECIPITATION TIME SERIES ##
def get_p_asc_seasonal(p_asc, A_season, T0):
    '''
    Seasonal probability of an ascent day (storm-track cycle, max. at the coldest day of T0).

    Parameters
    ----------
    p_asc : float
        Mean fraction of ascent days.
    A_season : float
        Seasonal amplitude (0 = constant; > 0 = more ascent days in winter).
    T0 : ndarray, shape (Ndays,)
        Seasonal reference temperature (°C).

    Returns
    -------
    p : ndarray, shape (Ndays,)
        Daily ascent probability, clipped to [0, .95].
    '''
    Ndays = len(T0)
    doy = np.arange(Ndays)
    p = p_asc * (1 + A_season * np.cos(2 * np.pi * (doy - np.argmin(T0)) / Ndays))
    if p.min() < 0. or p.max() > 1.:
        raise ValueError(f'p_asc x (1 +/- A_season) = [{p.min():.2f}, {p.max():.2f}] must be within [0, 1]')
    return p

def gen_P_daily(T, DT_adv, T0, par_P, Ti, Pi, rng):
    '''
    Generate daily precipitation for one year (at the reference location) from ascent velocity w, 
    coupled to the T anomaly.

    A latent Gaussian variable Z mixes the standardised advective anomaly (seasonal
    coefficient b: > 0 in winter, < 0 in summer) with AR(1) noise. Ascent days are
    those where Z exceeds the quantile set by the seasonal p_asc; w ~ gamma on ascent days.

    Parameters
    ----------
    T : ndarray, shape (Ndays,)
        Daily temperature (°C).
    DT_adv : ndarray, shape (Ndays,)
        Daily advective temperature anomaly (°C).
    T0 : ndarray, shape (Ndays,)
        Seasonal reference temperature (°C).
    par_P : dict
        Keys: p_asc, A_season, b0, AR1, k_w, w_mean, sd_DTadv.
    Ti : ndarray
        Temperature lookup table of ``R1`` (°C).
    Pi : ndarray
        Rain per unit ascent velocity (mm/day per m/s).
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    rain : ndarray, shape (Ndays,)
        Daily rain (mm/day).
    asc : ndarray of bool, shape (Ndays,)
        Ascent-day flag.
    '''
    Ndays = len(T)
    doy = np.arange(Ndays)
    b = par_P['b0'] * np.cos(2 * np.pi * (doy - np.argmin(T0)) / Ndays)  # peaks at +b0 on coldest day of T0
    x = DT_adv / par_P['sd_DTadv']

    eta = GenMR_utils.sample_x_AR1process(0., Ndays, par_P['AR1'][0], par_P['AR1'][1], rng)
    Z = b * x + np.sqrt(1 - b**2) * eta                                  # latent variable

    asc = Z > ndtri(1 - get_p_asc_seasonal(par_P['p_asc'], par_P['A_season'], T0))
    w = np.zeros(Ndays)
    w[asc] = rng.gamma(par_P['k_w'], par_P['w_mean'] / par_P['k_w'], size = asc.sum())
    rain = w * np.interp(T, Ti, Pi)
    return rain, asc


## SOIL WATER TIME SERIES ##
def gen_hw_root_daily(T, asc, P, par_soil, par_Dr):
    '''
    Generate daily root-zone soil water for one year (at the reference location).

    Monthly Thornthwaite PET is computed from the monthly mean of the simulated T, reduced on
    ascent (cloudy) days, and spread evenly over the days of each month. The soil water balance
    then follows from rain and PET (GenMR_perils.update_soil_moisture).

    Parameters
    ----------
    T : ndarray, shape (Ndays,)
        Daily temperature (°C).
    asc : ndarray of bool, shape (Ndays,)
        Ascent (cloudy) day flag.
    P : ndarray, shape (Ndays,)
        Daily precipitation (mm/day).
    par_soil : dict
        Soil layer parameters (soilLayer.par). Keys used:
        - ``hw_awc_m`` : plant-available water capacity of the root zone (m), the maximum soil water.
        - ``hw0_root_m`` : initial root-zone soil water at the start of the year (m).
    par_Dr : dict
        Drought parameters (src.par['Dr']). Key used:
        - ``lat_deg`` : latitude (degrees), used for PET.

    Returns
    -------
    hw : ndarray, shape (Ndays,)
        Daily root-zone soil water (mm).
    '''
    days_per_month = np.array(GenMR_utils.days_per_mon, dtype = float)
    month_ind_perDay = np.repeat(np.arange(12), GenMR_utils.days_per_mon)
    T_mo = np.bincount(month_ind_perDay, weights = T) / days_per_month
    PET_clear = GenMR_perils.calc_PET(T_mo, par_Dr['lat_deg'], cloudy = False)
    PET_cloud = GenMR_perils.calc_PET(T_mo, par_Dr['lat_deg'], cloudy = True)
    PET = np.where(asc, PET_cloud[month_ind_perDay], PET_clear[month_ind_perDay])/ days_per_month[month_ind_perDay]
    hw = GenMR_perils.update_soil_moisture(P, PET, par_soil['hw0_root_m'] * 1e3, par_soil['hw_awc_m'] * 1e3)
    return hw


## EVENT EXTRACTION FROM TIME SERIES ##
def extract_HW(T, T_th, Si):
    '''
    Heatwaves: runs of T >= T_th lasting at least Si[0] days.

    Parameters
    ----------
    T_d : ndarray, shape (Ndays,)
        Daily temperature (°C).
    T_th : float
        Temperature threshold (°C).
    Si : ndarray
        Size classes (days); the first is the minimum declared duration.

    Returns
    -------
    ev : list of tuple
        (t, S_raw) with S_raw = duration (days).
    '''
    ti, du = GenMR_perils.HazardFootprintGenerator.get_HW_atloc(T, T_th, int(Si[0]))
    return [(t0 + 1, d) for (t0, t1), d in zip(ti, du)]

def extract_RS(P, Dt, Si):
    '''
    Rainstorms: maximum cumulative precipitation over Dt consecutive days.

    Windows whose Dt-day total reaches Si[0] are grouped into clusters (overlapping windows of
    the same storm); each cluster gives one event, defined by its most intense window.

    Parameters
    ----------
    P : ndarray, shape (Ndays,)
        Daily precipitation (mm/day).
    Dt : int
        Window length (days).
    Si : ndarray
        Size classes (mm over Dt days); the first is the minimum declared cumulative rain.

    Returns
    -------
    ev : list of tuple
        (t, S_raw) with t = first day of the window, S_raw = cumulative
        precipitation over the window (mm over Dt days).
    '''
    S_win = np.convolve(P, np.ones(Dt), mode = 'valid')          # S_win[i]: rain over days i to i + Dt - 1
    ev = []
    for run in get_consecutive_days(S_win >= Si[0]):
        i = run[np.argmax(S_win[run])]
        ev.append((i + 1, S_win[i]))
    return ev

def extract_Dr(hw, hw_th, Si):
    '''
    Droughts: soil water below ``hw_th``, declared once the duration reaches Si[0] days.

    Parameters
    ----------
    hw : ndarray, shape (Ndays,)
        Daily soil water (mm).
    hw_th : float
        Drought threshold (mm).
    Si : ndarray
        Size classes (days); the first is the minimum declared duration.

    Returns
    -------
    ev : list of tuple
        (t, S_raw) with S_raw = duration (days).
    '''
    ti, du = GenMR_perils.get_Dr(hw, hw_th)
    return [(t0 + 1, d) for (t0, t1), d in zip(ti, du) if d >= Si[0]]

def extract_PI(T, dT_crop, Si, Dt = 30):
    '''
    Pest infestation: the worst Dt-day window of the year, if its crop loss reaches Si[0].

    Parameters
    ----------
    T : ndarray, shape (Ndays,)
        Daily reference temperature at sea level (°C).
    dT_crop : ndarray
        Temperature offsets of the crop cells vs. sea level (°C).
    Si : ndarray
        Size classes (% crop loss); the first is the minimum declared loss.
    Dt : int
        Exposure duration (days).

    Returns
    -------
    ev : list of tuple
        Empty, or [(t, S_raw)] with t = first day of the window, S_raw = mean crop loss (%).
    '''
#    T_mean = np.convolve(T, np.ones(Dt) / Dt, mode = 'valid')    # all possible 30-day T windows in a year
#    haz, _ = GenMR_perils.HazardFootprintGenerator.calc_PI_I(T_mean[:, None] + dT_crop, 'Shi', Dt)  # T+dT gives crop T list per t window
#    loss = 100 * haz.mean(axis = 1)                              # mean over crop cells, per window
#    i = np.argmax(loss)                                          # 30-day window with the highest average crop loss
#    return [(i + 1, loss[i])] if loss[i] >= Si[0] else []
    T_mean = np.convolve(T, np.ones(Dt) / Dt, mode = 'valid')
    i = np.argmax(T_mean)          # hottest window = worst, valid below the pest's optimum (~33 °C) - otherwise see more complex commented version
    haz, _ = GenMR_perils.HazardFootprintGenerator.calc_PI_I(T_mean[i] + dT_crop, 'Shi', Dt)
    loss = 100 * haz.mean()        # mean over crop cells
    return [(i + 1, loss)] if loss >= Si[0] else []


## SPATIAL COMPONENT ##
def _get_dT_levels(dT_z, Nlev = 500):
    '''
    Bin the static temperature offset into levels.

    The heatwave footprint and the WF ignition rate depend on the position only through
    the offset dT_z, so they can be computed per level instead of per cell.

    Parameters
    ----------
    dT_z : ndarray
        Static temperature offset vs sea level (°C) on the full-resolution grid, shape (nx, ny).
    Nlev : int, optional
        Number of offset levels. Default is 500.

    Returns
    -------
    lev : ndarray of int
        Level index of each cell, shape (nx, ny).
    dT_lev : ndarray
        Mean offset of each level (°C), shape (Nlev,).
    n_lev : ndarray of int
        Number of cells in each level, shape (Nlev,).
        
    Notes
    -----
    The levels are equally spaced, so the offset resolution is
    ``(dT_z.max() - dT_z.min()) / Nlev``. For example, an offset range of 20 °C
    (lapse rate times maximum altitude) gives 0.04 °C with the default Nlev = 500.
    '''
    edges = np.linspace(dT_z.min(), dT_z.max(), Nlev + 1)
    lev = np.clip(np.digitize(dT_z, edges) - 1, 0, Nlev - 1)
    n_lev = np.bincount(lev.ravel(), minlength = Nlev)
    dT_lev = np.bincount(lev.ravel(), weights = dT_z.ravel(), minlength = Nlev) / np.maximum(n_lev, 1)
    return lev, dT_lev, n_lev


def gen_fpCatalog_HW(YET, T_sim, T_th, Si, dT_z, Nmax = 100, seed = 0):
    '''
    Generate one representative heatwave footprint per HW size class.

    The footprint depends on the position only through the offset dT_z, so it is computed on
    offset levels and mapped back to the spatial grid. For each class, the max-T maps of up to
    Nmax sampled events are averaged; a level is kept if it is in a heatwave in at least half of them.

    Parameters
    ----------
    YET : pandas.DataFrame
        Year event table with columns simID, evID and t (day of year).
        HW classes have evID starting with 'HW'.
    T_sim : ndarray
        Simulated daily reference temperature (°C), shape (Nsim, Ndays).
    T_th : float
        Heatwave temperature threshold (°C).
    Si : array_like
        HW size classes; Si[0] is the minimum duration Dt (days).
    dT_z : ndarray
        Static temperature offset vs sea level (°C), shape (nx, ny).
    Nmax : int, optional
        Maximum number of events sampled per class. Default is 100.
    seed : int, optional
        Random state of the event sampling. Default is 0.

    Returns
    -------
    catalog : dict
        evID -> ndarray of shape (nx, ny), max temperature (°C) in the footprint, NaN outside.
    '''
    lev, dT_lev, _ = _get_dT_levels(dT_z)
    Dt = int(Si[0])
    catalog = {}
    for evID in sorted(YET.loc[YET['evID'].str.startswith('HW'), 'evID'].unique()):
        sub = YET[YET['evID'] == evID]
        sub = sub.sample(min(Nmax, len(sub)), random_state = seed)
        maps = []
        for sim, t in zip(sub['simID'], sub['t']):
            dur = dict(extract_HW(T_sim[sim-1], T_th, Si))[t]
            window = T_sim[sim-1, int(t) - 1:int(t) - 1 + dur][:, None, None] + dT_lev[None, :, None]   # (dur, Nlev, 1)
            maps.append(GenMR_perils.HazardFootprintGenerator.get_HW_footprint(window, T_th, Dt)[0][:, 0])
        maps = np.array(maps)
        freq = np.mean(~np.isnan(maps), axis = 0)
        fp_lev = np.where(freq >= .5, np.nanmean(maps, axis = 0), np.nan)
        catalog[evID] = fp_lev[lev]
    return catalog


def sample_WFseeds(T_sim, hw_sim, dT_z, grid, par, rng, Nchunk = 10000, Nz = 20000):
    '''
    Sample wildfire ignition seeds on the grid.

    The ignition rate per cell is a_cell * (T(x,y) - Tmin)^n * exp(-b z), with T(x,y) = T_sim + dT_z
    and z the z-score of soil water per day of year (dry = negative), used as proxy to SPEI. The parameter
    `a` is defined for a cell of area par['A_ref_km2'] and is scaled to the grid cell area. The seed cell 
    is drawn by offset level first, then at random within the level.

    Parameters
    ----------
    T_sim : ndarray
        Simulated daily reference temperature (°C), shape (Nsim, Ndays).
    hw_sim : ndarray
        Simulated daily root-zone soil water, shape (Nsim, Ndays).
    dT_z : ndarray
        Static temperature offset vs sea level (°C), shape (nx, ny).
    grid : RasterGrid
        Full-resolution grid; grid.w is the cell size (km).
    par : dict
        Ignition parameters: 'Tmin', 'n', 'a', 'b', 'A_ref_km2' (km2).
    rng : numpy.random.Generator
        Random number generator.
    Nchunk : int, optional
        Number of simulated years processed at once (memory). Default is 10000.
    Nz : int, optional
        Number of simulated years used for the daily mean and std of hw_sim. Default is 20000.

    Returns
    -------
    seeds : pandas.DataFrame
        Columns simID, t (day of year, 1-based), x0, y0 (cell indices on the grid).
    '''
    Nsim = T_sim.shape[0]
    lev, dT_lev, n_lev = _get_dT_levels(dT_z)
    a_cell = par['a'] * grid.w**2 / par['A_ref_km2']
    z_mu = hw_sim[:Nz].mean(axis = 0, dtype = np.float64)
    z_sd = np.maximum(hw_sim[:Nz].std(axis = 0, dtype = np.float64), 1e-6)

    order = np.argsort(lev.ravel(), kind = 'stable')                  # cells sorted by level
    start = np.concatenate([[0], np.cumsum(n_lev)[:-1]])

    # domain ignition rate (per day, before the dryness factor) as a function of the reference T
    Tref = np.arange(-30., 60., .05)
    lbd_Tdomain = (a_cell * n_lev[None] * np.clip(Tref[:, None] + 
                            dT_lev[None] - par['Tmin'], 0., None)**par['n']).sum(axis = 1)
    
    out = []
    for i0 in trange(0, Nsim, Nchunk, desc = 'WF seeds'):
        sl = slice(i0, min(i0 + Nchunk, Nsim))
        z = np.clip((hw_sim[sl] - z_mu) / z_sd, -3., 3.)
        n_ev = rng.poisson(np.interp(T_sim[sl], Tref, lbd_Tdomain) * np.exp(-par['b'] * z))
        s, d = np.nonzero(n_ev)
        k = n_ev[s, d]
        s, d = np.repeat(s, k), np.repeat(d, k)
        if len(s) == 0:
            continue
        w = n_lev[None] * np.clip(T_sim[sl][s, d][:, None] + dT_lev[None] - par['Tmin'], 0., None)**par['n']
        cum = w.cumsum(axis = 1)
        l = (cum < (rng.random(len(s)) * cum[:, -1])[:, None]).sum(axis = 1)
        cell = order[start[l] + (rng.random(len(s)) * n_lev[l]).astype(int)]
        x0, y0 = np.unravel_index(cell, lev.shape)
        out.append(pd.DataFrame({'simID': s + i0 + 1, 't': d + 1, 'x0': x0, 'y0': y0}))
    return pd.concat(out, ignore_index = True)


def gen_YET_wfpCatalog_WF(seeds, urbLandLayer, par, rng):
    '''
    Propagate wildfire seeds by bond percolation.

    Natural fuel (forest, crops; a fraction ratio_grass is converted to grass, redrawn each
    simulated year) is where a WF can start. Wood buildings are added where it can only propagate.
    A seed on a cell that is not natural fuel gives no WF. Burnt cells cannot burn again within the same year.

    Parameters
    ----------
    seeds : pandas.DataFrame
        Ignition seeds with columns simID, t, x0, y0 (see sample_WF_seeds).
    urbLandLayer : EnvLayer_urbLand
        Land-use layer; uses S (land-use classes) and bldg_type.
    par : dict
        Propagation parameters: 'p_spread', 'ratio_grass', 'Smin_ha' (minimum burnt area kept, ha).
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    YET_WF : pandas.DataFrame
        Columns simID, t, S_raw (burnt area, ha), fpID; events with S_raw >= par['Smin_ha'].
    catalog_fp : dict
        fpID -> ndarray of int32, flat indices of the burnt cells on the full-resolution grid.
    seed_xy : ndarray of int32, shape (Nfp, 2)
        Grid indices (x0, y0) of the ignition cell of each footprint; row index = fpID.
    '''
    fuel0 = np.isin(urbLandLayer.S, [1, 5, 6])         # forest, wheat, maize
    woodB = urbLandLayer.bldg_type == 'W'
    idx_fuel0 = np.flatnonzero(fuel0)
    p_edge = np.broadcast_to(par['p_spread'], fuel0.shape)
    cell_ha = urbLandLayer.grid.w**2 * 100

    seeds = seeds[fuel0[seeds['x0'].values, seeds['y0'].values]].sort_values(['simID', 't'])
    print(f'{len(seeds)} seeds on natural-fuel cells')
    rows, catalog_fp, seed_xy = [], {}, []
    k_Si = np.ones(len(par['Si']), dtype = int)
    for sim, g in tqdm(seeds.groupby('simID'), total = seeds['simID'].nunique(), desc = 'WF propagation'):
        fuel_nat = np.zeros(fuel0.shape, dtype = bool)
        fuel_nat.flat[idx_fuel0[rng.random(len(idx_fuel0)) >= par['ratio_grass']]] = True
        fuel = fuel_nat | woodB
        for t, x0, y0 in g[['t', 'x0', 'y0']].itertuples(index = False):
            if not fuel_nat[x0, y0]:                   # grass after the redraw, or already burnt
                continue
            fp = GenMR_perils.percolate_cluster((x0, y0), p_edge, fuel, rng)
            fuel &= ~fp
            fuel_nat &= ~fp
            area_ha = fp.sum() * cell_ha
            if area_ha >= par['Si'][0]:
                S = GenMR_utils.get_S_floor(area_ha, par['Si'])
                indev = np.searchsorted(par['Si'], S)
                evID = 'WF' + str(indev + 1) + '_' + str(k_Si[indev])
                k_Si[indev] += 1
                catalog_fp[evID] = np.flatnonzero(fp).astype(np.int32)
                seed_xy.append((x0, y0))
                rows.append((sim, evID, t, S, area_ha))

    return (pd.DataFrame(rows, columns = ['simID', 'evID', 't', 'S', 'S_raw']), catalog_fp, np.array(seed_xy, dtype = np.int32))


############################
## PRIMARY EVENT SAMPLING ##
############################

def sample_seasonal_t(peak_day, kappa, Nevents, Ndays = 365, rng = None):
    '''
    Sample event occurrence times (decimal-year fraction) from a von Mises
    seasonal distribution, for perils without a direct thermodynamic driver
    in the present framework (TC, WS, CS, To).

    Parameters
    ----------
    peak_day : float
        Day of year (1-365) of peak seasonal occurrence.
    kappa : float
        Concentration parameter. kappa=0 -> uniform (no seasonality).
        Higher kappa -> more sharply peaked season.
    Nevents : int
        Number of event times to draw.
    Ndays : int
        Days per year, for angle conversion.
    rng : numpy.random.Generator
        Random number generator (optional).

    Returns
    -------
    t : ndarray of shape (Nevents,)
        Decimal-year fraction in [0, 1).
    '''
    rng = np.random if rng is None else rng
    mu = 2 * np.pi * (peak_day / Ndays)
    theta = rng.vonmises(mu, kappa, Nevents)   # in (-pi, pi]
    theta = np.mod(theta, 2*np.pi)                   # wrap to [0, 2pi)
    t = theta / (2 * np.pi)
    return t

def gen_YET_primary(evTable, Nsim, par, rng):
    '''
    Generate a Year Event Table (YET) for primary perils.

    Parameters
    ----------
    evTable : pandas.DataFrame
        Event table with columns 'ID', 'evID', 'S' and 'lbd' (annual rate).
    Nsim : int
        Number of simulated years.
    par : dict
        One entry per primary peril to simulate, {ID: dict} with keys:

        - 'count'  : 'Poisson' or 'negative binomial'
        - 'phi'    : overdispersion var/mean - 1 (negative binomial only)
        - 'season' : optional, {'peak_day', 'kappa'}; uniform in time if absent
    rng : numpy.random.Generator
        Random number generator (optional).

    Returns
    -------
    YET : pandas.DataFrame
        Columns 'simID' (1 to Nsim), 'evID', 'ID', 't' (day of year), 'S'.
    '''
    years = np.arange(1, Nsim + 1)
    out = []

    for peril, p in par.items():
        sub = evTable[evTable['ID'] == peril]
        if len(sub) == 0:
            continue
        lbd = sub['lbd'].sum()

        # number of events per year
        if p['count'] == 'Poisson':
            k = rng.poisson(lbd, Nsim)
        elif p['count'] == 'negative binomial':
            k = rng.negative_binomial(lbd / p['phi'], 1 / (1 + p['phi']), Nsim)
        else:
            raise ValueError(f"unknown count distribution: {p['count']}")
        n = int(k.sum())

        # which events
        # Original explicit inverse-CDF version (same statistics as np.random.choice):
        # sub_s = sub_evTable.sort_values('lbd').reset_index(drop=True)
        # EF_norm = sub_s['lbd'].cumsum().values / lbd
        # u = np.random.random(int(k.sum()))
        # idx = np.clip(np.searchsorted(EF_norm, u, side='left'), 0, len(sub_s) - 1)
        # evIDs = sub_s['evID'].values[idx]
        evIDs = rng.choice(sub['evID'].values, size=n, p=(sub['lbd'] / lbd).values.astype(float))

        # when
        if 'season' in p:
            t = sample_seasonal_t(p['season']['peak_day'], p['season']['kappa'], n, rng = rng)
        else:
            t = rng.random(n)
        t = np.minimum((t * 365).astype(int) + 1, 365)      # day of year (1-365)
        out.append(pd.DataFrame({'simID': np.repeat(years, k), 'evID': evIDs, 'ID': peril, 't': t}))

    YET = pd.concat(out, ignore_index=True)
    YET['S'] = YET['evID'].map(evTable.set_index('evID')['S'])
    return YET.sort_values(['simID', 't']).reset_index(drop=True)


######################
## EVENT TRIGGERING ##
######################

## EQ CLUSTERING ##
def rupture_overlap(rup1, rup2):
    s1 = set(map(tuple, rup1))
    s2 = set(map(tuple, rup2))
    return len(s1 & s2) > 0

def get_evPairs_EQ(EQrup, EQfault):
    '''
    Identify physically admissible earthquake rupture pairs for clustering
    interactions.

    Potential earthquake clustering interactions are defined by rupture pairs
    that satisfy two geometric constraints:
    (1) both events occur on the same fault;
    (2) the rupture segments do not overlap.

    For each admissible pair, the minimum Euclidean distance between rupture
    meshes is calculated. This distance is later used to estimate the static
    stress perturbation and conditional triggering probability.

    Parameters
    ----------
    EQrup : dict
        Dictionary containing rupture coordinates for each earthquake event.
        Keys are earthquake event IDs and values are arrays of rupture points
        with shape (n, 2), containing x and y coordinates (km).

    EQfault : dict
        Dictionary assigning each earthquake event ID to its hosting fault
        segment/source.

    Returns
    -------
    EQcluster : pandas.DataFrame
        Table of potential earthquake clustering interactions with columns:

        - trigger : str
            Earthquake event ID considered as the potential triggering event.
        - target : str
            Earthquake event ID considered as the potentially triggered event.
        - fault : str
            Common fault identifier shared by the two events.
        - distance : float
            Minimum rupture-to-rupture separation distance (km).
    '''
    pairs = []
    evIDs = list(EQrup.keys())
    for i, ev1 in enumerate(evIDs):
        for ev2 in evIDs[i+1:]:
            # same fault?
            if EQfault[ev1] != EQfault[ev2]:
                continue
            rup1 = EQrup[ev1]
            rup2 = EQrup[ev2]
            # overlapping rupture?
            if rupture_overlap(rup1, rup2):
                continue
            d = cdist(rup1, rup2).min()
            pairs.append({'trigger': ev1, 'target': ev2, 'fault': EQfault[ev1], 'distance': d})
    EQcluster = pd.DataFrame(pairs)
    # make symmetric
    EQcluster_rev = EQcluster.rename(columns={'trigger': 'target', 'target': 'trigger'})
    EQcluster = pd.concat([EQcluster, EQcluster_rev], ignore_index=True)
    return EQcluster

def calc_EQ_Dsigma(d_ij, Li, Dsigma0):
    '''
    Calculate the positive static stress perturbation induced by an earthquake
    on a potential target rupture.

    The stress-transfer kernel follows the analytical approximation proposed
    by Mignan (2018, Eq. 6), which reproduces the square-root singularity at
    the crack tip and the 1/r³ decay of the static stress field away from the
    rupture. Here, the interaction is restricted to positive tip-lobe
    stress transfer between non-overlapping ruptures of identical focal
    mechanism on the same fault.

    Parameters
    ----------
    d_ij : float or ndarray
        Minimum rupture separation (km).
    Li : float or ndarray
        Trigger rupture length (km).
    Dsigma0 : float
        Static stress drop (MPa), positive by convention.

    Returns
    -------
    Dsigma : float or ndarray
        Positive Coulomb stress change (MPa).

    References
    ----------
    Dieterich, J.H. (1994).
        A constitutive law for rate of earthquake production and its
        application to earthquake clustering.
        Journal of Geophysical Research, 99(B2), 2601-2618.

    Mignan, A. (2018).
        Utsu aftershock productivity law explained from geometric operations
        on the permanent static stress field of mainshocks.
        Nonlinear Processes in Geophysics, 25, 241-250.
        Eq. (6).
    '''
    c = Li / 2.     # crack radius
    Dsigma = Dsigma0 * ((1. - (c / (d_ij + c))**3)**(-.5) - 1.)
    return Dsigma

def fill_transitionMatrix_EQ(EQi, EQcluster, evTable_EQ, EQdyn_par, verbose=False):
    '''
    Build the earthquake-to-earthquake transition matrix from static stress
    transfer and clock-advance triggering.

    The interaction graph is defined by EQcluster, which contains all
    physically admissible rupture associations (same fault, non-overlapping
    ruptures). Static stress transfer follows the geometric approximation of
    Mignan (2018, Eq. 6). The resulting stress perturbation is converted into
    the clock advance concept,
    and then into a conditional triggering probability assuming a Poisson
    background occurrence rate.

    Parameters
    ----------
    EQi : list
        Ordered list of earthquake event IDs.
    EQcluster : pandas.DataFrame
        Admissible earthquake interaction pairs with columns:
        ['trigger', 'target', 'distance'].
    evTable_EQ : pandas.DataFrame
        Earthquake event table containing:
        ['evID', 'S', 'lbd'].
    EQdyn_par : dict
        Dynamic parameters:
        - Dsig0_MPa : characteristic static stress drop (MPa)
        - dtau_dt_MPa_yz : tectonic stressing rate (MPa/yr)
    verbose : bool
        Print intermediate stress transfer and clock-change values.

    Returns
    -------
    p_ij : pandas.DataFrame
        EQ-to-EQ transition probability matrix.

    References
    ----------
    Mignan, A., Danciu, L., & Giardini, D. (2018).
        Considering large earthquake clustering in seismic risk analysis.
        Natural Hazards, 91(Suppl 1), S149-S172.
        https://doi.org/10.1007/s11069-016-2549-9
    '''

    p_ij = pd.DataFrame(0., index = EQi, columns = EQi)

    lbd = evTable_EQ.set_index('evID')['lbd']
    M = evTable_EQ.set_index('evID')['S']
    L = GenMR_perils.calc_EQ_magnitude2length(M)

    for _, row in EQcluster.iterrows():
        eq_i = row['trigger']
        eq_j = row['target']
        d_ij = row['distance']

        # stress transfer
        Dsigma = calc_EQ_Dsigma(d_ij, L.loc[eq_i], EQdyn_par['Dsig0_MPa'])
        # clock advance
        dt = Dsigma / EQdyn_par['dtau_dt_MPa_yr']

        # probability gained from Poisson clock shift
        RP_j = 1 / lbd.loc[eq_j]     # original return period on target segment
        RP_new = RP_j - dt           # time shift on target segment

        if RP_new <= 0:
            lbd_j = np.inf
            p = 1.0
        else:
            lbd_j = 1. / RP_new           # new rate according to clock change
            p = 1. - np.exp(-lbd_j * 1.)  # annualised

        p_ij.loc[eq_i, eq_j] = p

        if verbose:
            print(
                f"{eq_i} -> {eq_j} | "
                f"d={d_ij:.2f} km | "
                f"Δσ={Dsigma:.4e} MPa | "
                f"Δt={dt:.2f} yr | "
                f"RP={RP_j:.2f} yr -> {RP_new:.2f} yr | "
                f"P={p:.4e}"
            )

    return p_ij

def update_YET_EQ2EQ(YET, evTable, EQpairs, p_ij, rng):
    '''
    Add EQ-to-EQ triggered events (cascades) to a YET. All existing events are kept.

    Parameters
    ----------
    YET : pandas.DataFrame
        Columns 'simID', 'evID', 'ID', 't', 'S' (any perils).
    evTable : pandas.DataFrame
        Event table with 'evID', 'srcID' (fault for EQ) and 'S'.
    EQpairs : pandas.DataFrame
        Admissible pairs ('trigger', 'target'): same fault, no overlap.
    p_ij : pandas.DataFrame
        Triggering probability matrix, p_ij.loc[trigger, target].
    rng : numpy.random.Generator

    Returns
    -------
    YET : pandas.DataFrame
        With 'gen' (generation, 0 = background) and 'parent' (triggering evID).
    '''
    srcID = evTable.set_index('evID')['srcID'].to_dict()
    S = evTable.set_index('evID')['S'].to_dict()
    allowed = set(zip(EQpairs['trigger'], EQpairs['target']))
    children = {i: [(j, p) for j, p in row.items() if p > 0] for i, row in p_ij.iterrows()}

    YET = YET.copy()
    if 'parent' not in YET:
        YET['gen'], YET['parent'] = 0, None

    new = []
    for simID, sim in YET[YET['ID'] == 'EQ'].groupby('simID'):
        occurred = set(sim['evID'])
        queue = sim.sort_values('t')[['evID', 't', 'gen']].to_dict('records')
        while queue:
            parent = queue.pop(0)
            candidates = children.get(parent['evID'], [])
            for i in rng.permutation(len(candidates)):
                ev, p = candidates[i]
                # no repeat, and no overlap with a rupture of the same fault
                if ev in occurred or any(srcID[old] == srcID[ev] and (old, ev) not in allowed
                                         for old in occurred):
                    continue
                if rng.random() < p:
                    t_child = parent['t'] + int(366**rng.random()) - 1      # Omori: delay ~ 1/t, up to 1 yr
                    if t_child > 365:                                       # not included if beyond the simulated year
                        continue
                    child = {'simID': simID, 'evID': ev, 'ID': 'EQ', 't': t_child, 'S': S[ev],
                             'gen': parent['gen'] + 1, 'parent': parent['evID']}
                    new.append(child)
                    queue.append(child)
                    occurred.add(ev)
    if new:
        YET = pd.concat([YET, pd.DataFrame(new)], ignore_index = True)
    return YET.sort_values(['simID', 't', 'gen']).reset_index(drop = True)


## EQ+RS -> LS ##
def calc_drainage_LS(d, par):
    '''
    Drainage of the perched water table after a rainstorm.

    The water table drains downslope (Darcy flow) and decays as exp(-d / tau),
    with tau = n_drain * L / (K * sin(beta)).

    Parameters
    ----------
    d : float or numpy.ndarray
        Time since the end of the rainstorm (days).
    par : dict
        Soil parameters:

        - 'n_drain' : drainable porosity (-); higher means slower drainage
        - 'K_ms' : lateral saturated hydraulic conductivity (m/s); higher means faster drainage
        - 'L_slope_m' : hillslope drainage length (m); longer means slower drainage
        - 'beta_drain_deg' : representative slope (deg); steeper means faster drainage

    Returns
    -------
    frac : float or numpy.ndarray
        Fraction of the initial water table remaining at time d.
    t_half : float
        Half-life of the water table (days).
    '''
    beta = np.radians(par['beta_drain_deg'])
    tau = par['n_drain'] * par['L_slope_m'] / (par['K_ms'] * np.sin(beta)) / 86400     # (days)
    return np.exp(-d / tau), tau * np.log(2)

def update_YET_EQRS2LS(YET, Dt_RS):
    '''
    Add landslides (LS) triggered by earthquakes (EQ) and rainstorms (RS) to a YET.

    One LS is added per RS and one per EQ. An EQ LS occurs on wet soil if an RS
    started within the previous Dt_RS days (the largest RS is kept), otherwise on
    dry soil.

    Parameters
    ----------
    YET : pandas.DataFrame
        Year event table with columns 'simID', 'evID', 'ID', 't' (day of year),
        'S', 'gen' and 'parent'.
    Dt_RS : float
        Time window between the first day of an RS and an EQ (days).

    Returns
    -------
    YET : pandas.DataFrame
        Input table with the LS rows added. LS evIDs are 'LS_fromRS1',
        'LS_fromEQ1_1' (dry) or 'LS_fromEQ1_1_RS1' (after RS).
    '''
    YET = YET.reset_index(drop=True)
    if 'gen' not in YET:
        YET['gen'], YET['parent'] = 0, None
    YET['gen'] = YET['gen'].fillna(0).astype(int)

    eq = YET[YET['ID'] == 'EQ']
    rs = YET[YET['ID'] == 'RS']
    # for each EQ, find the largest RS of the same year that started at most Dt_RS days before
    m = eq.reset_index().merge(rs[['simID', 'evID', 't', 'S']], on='simID', suffixes=('', '_RS'))
    m = m[(m['t'] - m['t_RS']).between(0, Dt_RS)]
    best = m.sort_values('S_RS').drop_duplicates('index', keep='last').set_index('index')['evID_RS']

    ls = YET[YET['ID'].isin(['EQ', 'RS'])].copy()
    ls['parent'] = ls['evID']
    ls['evID'] = 'LS_from' + ls['evID']
    ls.loc[best.index, 'evID'] += '_' + best
    ls['ID'], ls['S'], ls['gen'] = 'LS', np.nan, ls['gen'] + 1

    out = pd.concat([YET, ls], ignore_index=True)
    return out.sort_values(['simID', 't', 'gen']).reset_index(drop=True)


## RS -> FF ##
def update_YET_RS2FF(YET):
    '''
    Add one fluvial flood (FF) per rainstorm (RS) to a YET.

    Parameters
    ----------
    YET : pandas.DataFrame
        Year event table with columns 'simID', 'evID', 'ID', 't' (day of year) and 'S'.

    Returns
    -------
    YET : pandas.DataFrame
        Input table with the FF rows added: evID 'FF_fromRS1', same day as the parent RS.
    '''
    YET = YET.reset_index(drop=True)
    if 'gen' not in YET:
        YET['gen'], YET['parent'] = 0, None
    YET['gen'] = YET['gen'].fillna(0).astype(int)

    ff = YET[YET['ID'] == 'RS'].copy()
    ff['parent'] = ff['evID']
    ff['evID'] = 'FF_from' + ff['evID']
    ff['ID'], ff['S'], ff['gen'] = 'FF', np.nan, ff['gen'] + 1

    out = pd.concat([YET, ff], ignore_index=True)
    return out.sort_values(['simID', 't', 'gen']).reset_index(drop=True)















##############################################################################################
#### OLD - DEPRECATED 
##############################################################################################

def gen_YLT_1block(ELT, Nsim, distr, phi = 0.):
    '''
    Generate a Year Loss Table (YLT) from an Event Loss Table (ELT) using a
    single frequency distribution for all perils combined.

    Parameters
    ----------
    ELT : pandas.DataFrame
        Event Loss Table with columns:

        - ``evID`` : unique event identifier
        - ``lbd``  : annual occurrence rate of the event
        - ``loss`` : mean loss associated with the event
    Nsim : int
        Number of simulated years.
    distr : str
        Count distribution. Either ``'Poisson'`` or ``'negative binomial'``.
    phi : float, optional
        Overdispersion parameter (Mailier et al., 2006), defined as
        ``phi = var/lbd - 1``, where ``var`` is the variance of the annual
        event count and ``lbd`` is its mean. Required when
        ``distr='negative binomial'``; ignored otherwise.
        ``phi=0`` recovers the Poisson process (default).

    Returns
    -------
    YLT : pandas.DataFrame
        Year Loss Table with columns:

        - ``simID`` : simulated year identifier (1 to Nsim)
        - ``evID``  : sampled event identifier
        - ``loss``  : loss of the sampled event

    Notes
    -----
    Event sampling uses inverse-CDF on the normalised cumulative occurrence
    rate, implemented via ``np.searchsorted`` for O(n log m) complexity.
    '''
    # 1. Overall rate
    lbd = np.sum(ELT['lbd'])

    # 2. Simulate number of events per year
    if distr == 'Poisson':
        k = np.random.poisson(lbd, Nsim)
    elif distr == 'negative binomial':
        var = lbd * (1 + phi)
        p = lbd / var
        r = lbd * p / (1 - p)
        k = np.random.negative_binomial(r, p, Nsim)

    # 3. Simulation IDs
    simIDs = np.repeat(np.arange(1, Nsim + 1), k)

    # 4. Sample events — sort by lbd so EF is monotonically increasing
    ELT_s = ELT.sort_values(by='lbd', ascending=True).reset_index(drop=True)
    ELT_s['EF_cum'] = ELT_s['lbd'].cumsum()
    EF_norm = ELT_s['EF_cum'].values / lbd

    n = int(np.sum(k))
    u = np.random.random(n)

    # searchsorted is O(n log m) vs your O(n*m) list comprehension
    idx = np.searchsorted(EF_norm, u, side='left')
    idx = np.clip(idx, 0, len(ELT_s) - 1)
    evIDs = ELT_s['evID'].values[idx]

    # 5. Build YLT and attach losses
    loss_map = ELT.set_index('evID')['loss']
    YLT = pd.DataFrame({'simID': simIDs, 'evID': evIDs})
    YLT['loss'] = YLT['evID'].map(loss_map)

    return YLT


def gen_YLT(ELT, Nsim, distr_dict, phi_dict = None):
    '''
    Generate a Year Loss Table (YLT) from a multi-peril Event Loss Table (ELT),
    with a per-peril count distribution.

    Parameters
    ----------
    ELT : pandas.DataFrame
        Event Loss Table with columns:

        - ``evID`` : unique event identifier
        - ``lbd``  : annual occurrence rate of the event
        - ``loss`` : mean loss associated with the event
        - ``ID``   : peril identifier
    Nsim : int
        Number of simulated years.
    distr_dict : dict
        Mapping of peril identifier to count distribution
        Accepted values are ``'Poisson'`` and ``'negative binomial'``.
    phi_dict : dict, optional
        Mapping of peril identifier to overdispersion parameter
        ``phi = var/lbd - 1`` (Mailier et al., 2006). Required for perils
        assigned ``'negative binomial'`` in ``distr_dict``; ignored for
        Poisson perils. Default is ``None``.

    Returns
    -------
    YLT : pandas.DataFrame
        Year Loss Table with columns:

        - ``simID`` : simulated year identifier (1 to Nsim)
        - ``evID``  : sampled event identifier
        - ``loss``  : loss of the sampled event

    Notes
    -----
    Each peril is simulated independently. Annual event counts for peril
    ``p`` follow either Poisson(lbd_p) or NegativeBinomial(lbd_p, phi_p),
    where ``lbd_p = sum(ELT.loc[ELT.ID==p, 'lbd'])``. The sum of
    independent Poisson variates is itself Poisson, so results are
    statistically equivalent to ``gen_YLT_1block`` when all perils use
    ``'Poisson'``.
    '''
    years = np.arange(1, Nsim + 1)
    all_simIDs = []
    all_evIDs = []

    for peril, sub_ELT in ELT.groupby('ID'):
        distr = distr_dict[peril]
        lbd = sub_ELT['lbd'].sum()

        if distr == 'Poisson':
            k = np.random.poisson(lbd, Nsim)
        elif distr == 'negative binomial':
            var = lbd * (1 + phi_dict[peril])
            p = lbd / var
            r = lbd * p / (1 - p)
            k = np.random.negative_binomial(r, p, Nsim)

        simIDs = np.repeat(years, k)

        sub_s = sub_ELT.sort_values('lbd').reset_index(drop=True)
        EF_norm = sub_s['lbd'].cumsum().values / lbd
        u = np.random.random(int(k.sum()))
        idx = np.clip(np.searchsorted(EF_norm, u, side='left'), 0, len(sub_s) - 1)
        evIDs = sub_s['evID'].values[idx]

        all_simIDs.append(simIDs)
        all_evIDs.append(evIDs)

    loss_map = ELT.set_index('evID')['loss']
    S_map = ELT.set_index('evID')['S']
    YLT = pd.DataFrame({
        'simID': np.concatenate(all_simIDs),
        'evID' : np.concatenate(all_evIDs),
    })
    YLT['S'] = YLT['evID'].map(S_map)
    YLT['loss'] = YLT['evID'].map(loss_map)

    return YLT






#################################
## T-COMPOUNDING (SEASONALITY) ##
#################################
def sample_DT_stoch(par, Nsim, Ndays, rng):
    '''
    Draw the shared inter-annual + monthly advective temperature anomaly
    used to drive all thermodynamically-coupled perils (HW, Dr, HR).

    Parameters
    ----------
    par : dict
        Heatwave parameters. Must contain:
        - ``sigmaT_yearly`` : float
            Standard deviation of the yearly temperature shift (°C).
        - ``lat_deg`` : float
            Latitude (degrees), used by the advective model.
    Nsim : int
        Number of simulated years.
    Ndays : int
        Number of days per year.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    DT_peryr : ndarray, shape (Nsim,)
        Yearly temperature shift (°C).
    DT_adv_month : ndarray, shape (Nsim, 12)
        Monthly advective anomaly (°C). Sign gives the synoptic regime:
        > 0 anticyclonic (subsidence, clear sky) -> HW / Dr potential
        < 0 cyclonic (ascent, cloudy)            -> HR potential
    DT_adv_daily : ndarray, shape (Nsim, Ndays)
        DT_adv_month repeated to daily resolution, for gen_YET_HW.
    '''
    days_per_mon = GenMR_utils.days_per_mon
    DT_peryr = rng.normal(0, par['sigmaT_yearly'], Nsim)
    DT_adv_month = np.empty((Nsim, 12))
    DT_adv_daily = np.empty((Nsim, Ndays))
    for sim in range(Nsim):
        DT_adv_month[sim] = GenMR_perils.HazardFootprintGenerator.sample_T_advectivemodel(np.zeros(12), par['lat_deg'], rng)
        DT_adv_daily[sim] = np.repeat(DT_adv_month[sim], days_per_mon)
    return DT_peryr, DT_adv_month, DT_adv_daily


## HEATWAVE ##
def gen_YET_HW(T0, T, par, DT_peryr, DT_adv_daily, Nsim):
    '''
    Generate a stochastic Year-Event Table (YET) of heatwave events with associated spatial footprints.

    For each simulated year, this function applies a precomputed inter-annual and
    advective temperature offset, generates a daily AR(1) temperature trajectory,
    detects heatwave events at a coastal reference location, and reconstructs the
    spatial footprint of each detected event over the full grid.

    This implementation uses a simplified detection scheme: the heatwave time window
    ``(start, end)`` for each event is determined once, at the coastal reference location
    (``T0``, ``T_loc_daily_stoch``), via :func:`get_HW_atloc`. That same ``(start, end)``
    window is then reused to slice the entire spatial field when computing the footprint,
    rather than re-detecting the heatwave independently at every grid cell.

    Why this works here: by construction, ``T0`` is the coastal/sea-level reference
    temperature, and the spatial field ``T`` is built via a fixed lapse-rate correction,
    decreasing monotonically with elevation ``z``. Since daily temperature variation is a
    single scalar time series shared across the whole domain, every grid cell's daily
    temperature is just ``T0``'s trajectory plus a constant spatial offset
    (elevation-dependent, but time-invariant). Detecting the heatwave once at ``T0`` is
    therefore equivalent to detecting it separately at each ``(x, y)`` location.

    Limitation: this shortcut breaks down if daily fluctuations were made to vary
    independently across space. In that more general case, different grid cells could
    cross the heatwave threshold on different days.

    Parameters
    ----------
    T0 : ndarray of shape (Ndays,)
        Daily baseline temperature (°C) at the coastal/sea-level reference location,
        before inter-annual, advective, or AR(1) stochastic perturbations are applied.
    T : ndarray of shape (Ndays, nx, ny)
        Daily baseline temperature field (°C) over the full spatial grid, built from
        ``T0`` via a fixed lapse-rate correction as a function of elevation.
    par : dict
        Dictionary of heatwave model parameters, expected to contain:

        - ``'T_AR1'`` : tuple of (phi, sigma), AR(1) persistence and innovation std. dev. (°C) for daily fluctuations.
        - ``'T_th'`` : float, heatwave temperature threshold (°C).
        - ``'Dt_da'`` : int, minimum number of consecutive days above threshold to qualify as a heatwave.
    DT_peryr : ndarray of shape (Nsim,)
        Precomputed inter-annual temperature offset (°C) for each simulated year.
    DT_adv_daily : ndarray of shape (Nsim, Ndays)
        Precomputed advective temperature offset (°C), resolved at daily resolution,
        for each simulated year.
    Nsim : int
        Number of simulated years to generate.

    Returns
    -------
    YET_HW : DataFrame
        Year Event Table of simulated heatwave events, with one row per event and columns:

        - ``'simID'`` : int, simulated year index (1-based).
        - ``'evID'`` : str, unique event identifier (``'HW'`` + running integer counter across all sims).
        - ``'ID'`` : str, peril code (``'HW'``).
        - ``'t'`` : float, event start time as a decimal-year fraction within the simulated year.
        - ``'S'`` : int, event duration in days (inclusive day count).
    catalog_hazFp_HW : dict
        Mapping from ``evID`` to the corresponding spatial footprint (ndarray of shape
        ``(nx, ny)``), giving the maximum temperature (°C) reached during heatwave days
        at each grid cell.
    T_sav_daily_stoch : ndarray of shape (Nsim,Ndays)
        Saved temperature time series
    '''
    Ndays = T.shape[0]

    DT_stoch = DT_peryr[:, None] + DT_adv_daily 

    YET_list = []
    catalog_hazFp_HW = {}
    evID_counter = 0
    T_sav_daily_stoch = np.full((Nsim, Ndays), np.nan, dtype=np.float32)
    for sim in range(Nsim):
        simID = sim + 1
        if simID % 1000 == 0:
            print(f'{simID}/{Nsim}', end='\r', flush=True)

        dT_daily_stoch = GenMR_perils.HazardFootprintGenerator.sample_T_AR1process(DT_stoch[sim], \
                                                                Ndays, par['T_AR1'][0], par['T_AR1'][1])
        T_loc_daily_stoch = T0 + dT_daily_stoch
        T_map_daily_stoch = T + dT_daily_stoch[:, None, None]
        T_sav_daily_stoch[sim,:] = T_loc_daily_stoch    # saved for other climatic perils

        HW_ti_stoch, _ = GenMR_perils.HazardFootprintGenerator.get_HW_atloc(T_loc_daily_stoch, \
                                                        par['T_th'],  par['Dt_da'])
        for (start, end) in HW_ti_stoch:
            evID_counter += 1
            evID = f'HW{evID_counter}'

            t = start / Ndays           # decimal-year start time
            duration = end - start + 1  # per-event duration in days

            window = T_map_daily_stoch[start:end]
            fp_HW, _ = GenMR_perils.HazardFootprintGenerator.get_HW_footprint(
                window, Tth = par['T_th'], Dt = par['Dt_da'])

            catalog_hazFp_HW[evID] = fp_HW

            YET_list.append({'simID': simID, 'evID': evID, 'ID': 'HW', 't': t, 'S': duration})


    YET_HW = pd.DataFrame(YET_list)
    return YET_HW, catalog_hazFp_HW, T_sav_daily_stoch


## DROUGHT & RAINSTORM ##
def sample_Dr_stress(par, Nsim):
    '''
    Draw a stochastic antecedent soil-moisture stress fraction per simulated year.

    Parameters
    ----------
    par : dict
        Expected keys:
        - 'Dr_stress_mean' : float, mean stress fraction in [0,1]
        - 'Dr_stress_k'    : float, Beta concentration (higher = tighter around mean)
    Nsim : int

    Returns
    -------
    Dr_stress : ndarray of shape (Nsim,)
        Fraction of stable max soil-water content depleted before the year starts.
    '''
    m, k = par['Dr_stress_mean'], par['Dr_stress_k']
    a, b = m * k, (1 - m) * k
    return np.random.beta(a, b, Nsim)


def gen_YET_Dr_HR(T0_mo, par, atmo_par, soil_par, DT_peryr, DT_adv_month, Dr_stress, Nsim):
    w_subs, w_asc = atmo_par['vz_subs_asc']
    Smax = soil_par['hw_awc_m'] * 1e3
    Dr_th = soil_par['hw_awc_m'] * 1e3 * par['hw_th']

    YET_Dr_list, YET_HR_list = [], []
    evID_Dr, evID_HR = 0, 0
    I_rain_saved = np.full((Nsim, 12), np.nan, dtype=np.float32)
    S_t_saved = np.full((Nsim, 12), np.nan, dtype=np.float32)
    for sim in range(Nsim):
        simID = sim + 1
        if simID % 1000 == 0:
            print(f'{simID}/{Nsim}', end='\r', flush=True)

        T_mo_stoch = T0_mo + DT_peryr[sim] + DT_adv_month[sim]

        cyclonic = DT_adv_month[sim] < 0        # (12,) bool: True = ascent/cloudy/wet
        w_mo = np.where(cyclonic, w_asc, w_subs)

        ET0 = GenMR_perils.calc_PET(T_mo_stoch, par['lat_deg'], cloudy = cyclonic)
        I_rain = GenMR_perils.gen_precipitation(T_mo_stoch, w_mo, atmo_par)    # mm/day
        I_rain_mon = I_rain * GenMR_utils.days_per_mon 
        hw0 = (1. - Dr_stress[sim]) * soil_par['hw_awc_m'] * 1000.
                                        # fraction of stable maximum water content (mm)
        S_t = GenMR_perils.update_soil_moisture(I_rain_mon, ET0, hw0, Smax)
        I_rain_saved[sim,:] = I_rain_mon
        S_t_saved[sim,:] = S_t

        Dr_events, Dr_dur = GenMR_perils.get_Dr(S_t, Dr_th)
        for (start, end), dur in zip(Dr_events, Dr_dur):
            evID_Dr += 1
            YET_Dr_list.append({'simID': simID, 'evID': f'Dr{evID_Dr}', 'ID': 'Dr',
                                 't': start/12, 'S': dur})

        HR_events, HR_dur = GenMR_perils.get_HR(I_rain_mon, par['HR_th'])
        for (start, end), dur in zip(HR_events, HR_dur):
            evID_HR += 1
            YET_HR_list.append({'simID': simID, 'evID': f'HR{evID_HR}', 'ID': 'HR', 't': start/12, 'S': dur})

    return pd.DataFrame(YET_Dr_list), pd.DataFrame(YET_HR_list), S_t_saved, I_rain_saved


## WILDFIRE ##
def sample_WF_t(D_t_1sim, lbd0):
    '''
    D_t_1sim : daily dryness index for one simulated year (0-1), shape (Ndays,)
    lbd0 : calibrated scale so that lambda(t) = lbd0 * D_t is a daily ignition rate
    '''
    lbd_t = lbd0 * D_t_1sim
    lbd_max = lbd_t.max()
    if lbd_max <= 0:
        return np.array([], dtype=int)

    Ndays = len(D_t_1sim)
    # homogeneous proposal process at rate lbd_max
    n_candidates = np.random.poisson(lbd_max * Ndays)
    candidate_days = np.random.randint(0, Ndays, size=n_candidates)

    # thinning step
    accept_prob = lbd_t[candidate_days] / lbd_max
    accept = np.random.random(n_candidates) < accept_prob
    occurrence_days = np.sort(candidate_days[accept])
    return occurrence_days

def percolate_cluster(seed_idx, p_edge_grid):
    '''
    NOT YET FULLY TESTED - so far not used
    '''
    ny, nx = p_edge_grid.shape
    visited = np.zeros_like(p_edge_grid, dtype=bool)
    sy, sx = np.unravel_index(seed_idx, p_edge_grid.shape)
    stack = [(sy, sx)]
    visited[sy, sx] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1,0), (-1,0), (0,1), (0,-1)):
            ny_, nx_ = y+dy, x+dx
            if 0 <= ny_ < ny and 0 <= nx_ < nx and not visited[ny_, nx_] and S[ny_, nx_] == 1:
                if np.random.random() < p_edge_grid[ny_, nx_]:
                    visited[ny_, nx_] = True
                    stack.append((ny_, nx_))
    return visited

def gen_YET_WF(src, urbLandLayer, D_t, method = 'deterministic'):
    '''
    '''
    Nsim = D_t.shape[0]    # use same number as HW and Dr
    landuse_S = copy.copy(urbLandLayer.S)

    # Fuel includes forest (S=1), later updated with wood building
    FuelClass = [1]

    # only used if method = 'probabilistic' (to move to env. layer):
    FuelCoef_by_class = {
                -1: 0.,   # water
                0: 0.,    # grassland
                1: 1.,    # forest
                2: 0.,    # urban - residential
                3: 0.,    # urban - industrial
                4: 0.,    # urban - commercial
                5: .6,    # wheat
                6: .6,    # maize
    }
    FuelCoef = np.vectorize(FuelCoef_by_class.get)(landuse_S)
    

    YET_WF_list = []
    catalog_hazFp_WF = {}
    evID_counter = 0
    for sim in range(Nsim):
        # stochastic fuel to grass distribution
        indFuel = np.where(np.isin(landuse_S.flatten(), FuelClass))[0]
        indFuel2Grass = np.random.choice(indFuel, size = int(len(indFuel) * src.par['WF']['ratio_grass']),
                        replace = False)    
        landuse_S4WF_flat = landuse_S.flatten()
        landuse_S4WF_flat[indFuel2Grass] = 0                           # grassland
        indFuel = np.where(np.isin(landuse_S4WF_flat, FuelClass))[0]   # updated
        # add wood buildings to fuel state:
        indwoodBldg = np.where(urbLandLayer.bldg_type.flatten() == 'W')[0]
        landuse_S4WF_flat[indwoodBldg] = 1                             # forest-like
        landuse_S4WF0 = landuse_S4WF_flat.reshape(landuse_S.shape)
        # connectivity
        indconnect = np.where(np.isin(landuse_S4WF_flat, FuelClass))[0]
        grid_connect_flat = np.zeros_like(landuse_S4WF_flat)
        grid_connect_flat[indconnect] = 1
        grid_connect0 = grid_connect_flat.reshape(landuse_S.shape)
        
        # can be updated within a year
        grid_connect = grid_connect0.copy()
        landuse_S4WF = landuse_S4WF0.copy()
        
        simID = sim + 1
        if simID % 1000 == 0:
            print(f'{simID}/{Nsim}', end='\r', flush=True)

        WF_days = sample_WF_t(D_t[sim, :], src.par['WF']['lbd0'])

        for ev_i in range(len(WF_days)):
            ignition_xy = np.random.choice(indFuel)
            fp_WF = np.full(grid_connect.shape, np.nan)

            if grid_connect.flat[ignition_xy] == 1:
                if method == 'deterministic':
                    S_clumps = measure.label(grid_connect, connectivity = 1)
                    clump_WF = S_clumps.flatten()[ignition_xy]
                    indWF = S_clumps == clump_WF
                elif method == 'probabilistic':
                    pmax = .5   # critical regime
                    p_edge = pmax * D_t[sim, WF_days[ev_i]] * FuelCoef
                    indWF = percolate_cluster(ignition_xy[0], p_edge)
                
                fp_WF[indWF] = 1
                grid_connect[indWF] = 0
                landuse_S4WF[indWF] = 0

                burntArea_cells = np.sum(fp_WF == 1)
                area_ha = burntArea_cells * (urbLandLayer.grid.w ** 2) * 100

                #burntBldgBlocks_cells = np.sum(indWF.flatten()[indwoodBldg])   # to use later for loss calc...

                if area_ha >= src.par['WF']['Smin_ha']:
                    evID_counter += 1
                    evID = f'WF{evID_counter}'
                    
                    catalog_hazFp_WF[evID] = indWF   #fp_WF

                    t = WF_days[ev_i] / 365.
                    YET_WF_list.append({'simID': simID, 'evID': evID, 'ID': 'WF', 't': t, 'S': area_ha})


    return pd.DataFrame(YET_WF_list), catalog_hazFp_WF




###################################
## PERIL ONE-TO-ONE INTERACTIONS ##
###################################

## BASIC RELATIONSHIPS ##
def calc_lbd_CS2Li(h_km_CS, lat):
    '''
    Calculate the cloud-to-ground (CG) lightning rate per convective storm based on 
    storm top height and latitude, following the parameterizations of Price & Rind (1992, 1993).

    This function computes:
    1. The total lightning flash rate (flashes per minute per storm) as a function of 
       convective storm top height.
    2. The fraction of total lightning that is cloud-to-ground (CG), using an empirical 
       latitude-dependent formula for the mixed-phase layer depth.

    Notes
    -----
    - The CG fraction is empirical and not physically tied to the actual cloud height or 
      freezing level. It is latitude-dependent to reproduce observed CG maxima in subtropical regions.
    - The total lightning rate uses the continental storm scaling from Price & Rind (1992).

    Parameters
    ----------
    h_km_CS : float or ndarray
        Convective storm cloud top height in kilometres. This determines the total 
        lightning flash rate according to Price & Rind (1992).

    lat : float or ndarray
        Latitude in degrees. Used to compute the empirical cloud-to-ground fraction (Price & Rind, 1993).

    Returns
    -------
    lbd_Li_strike : float or ndarray
        Estimated cloud-to-ground lightning flash rate in flashes per minute per storm.

    rate_CG : float or ndarray
        Fraction of total lightning that is cloud-to-ground (dimensionless, between 0 and 1).


    References
    ----------
    Price & Rind (1992), A Simple Lightning Parameterization for Calculating Global Lightning Distributions.
    J. Geophys. Res. 97(D9), 9919-9933
    Price & Rind (1993), What determines the cloud-to-ground lightning fraction in thunderstorms?
    Geophys. Res. Lett. 20(6), 463-466
    '''
    lbd_Li_tot = 3.44 * 1e-5 * h_km_CS**4.9                # (flashes/min/storm) - Price & Rind (1992:eq.6)
    
    # deprecated:
    #T0, _, _ = calc_T0_EBCM(lat, mon)
    #z_freeze = calc_z_freeze(T0, lapse_rate)
    #dH_CS = h_km_CS - z_freeze
    dH_CS = -6.64e-5 * lat**2 -4.73e-3 * lat + 7.34                              # Price & Rind (1993:eq.3)
    
    IC2CG = .021*dH_CS**4 - .648*dH_CS**3 + 7.493*dH_CS**2 - 36.54*dH_CS +63.09  # Price & Rind (1993:eq.1)
    rate_CG = 1 / (1 + IC2CG)                                                    # Price & Rind (1993:eq.2)
    lbd_Li_strike = lbd_Li_tot * rate_CG
    
    return lbd_Li_strike, rate_CG

def calc_S_RS2FF(S_RS, par):
    '''
    # flow Q [m3/s] = RS [m/s] * A catchment [m2]
    '''
    S_FF = S_RS * 1e-3 / 3600 * par['A_km2'] * 1e6
    return np.round(S_FF)

def calc_S_TC2SS(v_max, relationship = 'generic'):
    '''
    Empirical relationships according to the Saffir-Simpson scale (generic) or 
    from Lin et al. (2010) (New York harbor).
    vmax: max wind speed [m/s] during storm passage
    S_SS: storm surge size at the source (coastline) 
    '''
    if relationship == 'generic':
        S_SS = .0011 * v_max**2 
    if relationship == 'New York harbor':
        S_SS = .031641 * v_max - .00075537 * v_max**2 + 3.1941e-5 * v_max**3
    return np.round(S_SS, decimals = 3)

def calc_S_WS2SS(v_max):
    '''
    Empirical relationship from Lin et al. (2010) - New York
    vmax: max wind speed [m/s] during storm passage
    '''
    S_SS = .031641 * v_max - .00075537 * v_max**2 + 3.1941e-5 * v_max**3
    return np.round(S_SS, decimals = 3)





def gen_YET_dyn_EQ(YET_poi, EQcluster, p_ij, eps_t = .01, seed = None):
    '''
    Generate dynamic earthquake clusters by cascading conditional triggering.

    Each simulation year is initialized from the first earthquake event in the
    corresponding YET realization. This seed event may trigger one or more
    secondary ruptures according to the conditional probability matrix `p_ij`.
    Newly triggered events can themselves trigger further generations,
    producing cascading earthquake clusters.

    Candidate triggered events are accepted only if they satisfy two
    conditions:

    (1) A Bernoulli trial with probability given by `p_ij`.
    (2) Physical compatibility with every rupture already present in the
        cluster, as defined by `EQcluster`. This prevents overlapping ruptures
        and repeated occurrence of the same event.

    Triggered events are assigned a small time increment (`eps_t`) relative to
    their parent event to preserve the triggering sequence within each
    simulation year.

    Parameters
    ----------
    YET_poi : pandas.DataFrame
        Year Event Table containing at least:

        - simID : int
            Simulation year identifier.
        - evID : str
            Earthquake event identifier.
        - t : float
            Event occurrence time within the simulated year.

        If multiple events are present within one simulation year, only the
        earliest event is retained and used as the cluster seed.

    EQcluster : pandas.DataFrame
        Admissible earthquake interaction pairs with columns:
        ['trigger', 'target', 'distance'].

    p_ij : pandas.DataFrame
        Square conditional probability matrix whose rows correspond to
        triggering events and columns to candidate triggered events:

            p_ij.loc[i, j] = P(event j | event i)

        Multiple candidate events may be triggered independently from the same
        parent event.

    eps_t : float, default=0.01
        Time increment added between a parent event and its triggered
        offspring.

    seed : int or None, default=None
        Random seed for reproducible stochastic sampling.

    Returns
    -------
    YET_dyn : pandas.DataFrame
        Dynamic Year Event Table containing:

        - simID : int
            Simulation year identifier.
        - evID : str
            Earthquake event identifier.
        - t : float
            Occurrence time.
        - child : int
            Triggering generation:
                0 = initial sampled event,
                1 = directly triggered event,
                2 = second-generation trigger,
                etc.
        - parent : str or None
            Event identifier of the triggering parent. The initial event has
            parent = None.
    '''
    rng = np.random.default_rng(seed)

    # lookup table: allowed[target] = set of events that can coexist with target
    allowed = {}
    for _, row in EQcluster.iterrows():
        allowed.setdefault(row['trigger'], set()).add(row['target'])

    results = []
    for simID, sim in YET_poi.groupby('simID'):
        # WARNING: only keep the first event of each sim. to generate clustering
        first = sim.sort_values('t').iloc[0]
        first_event = {'simID': simID, 'evID': first["evID"], 't': first['t'], 'child': 0, 'parent': None}

        cluster = [first_event]
        occurred = {first['evID']}
        queue = [first_event]     # events that can trigger offspring
        while queue:
            parent = queue.pop(0)
            source = parent['evID']
            probs = p_ij.loc[source].copy()
            for child_ev, prob in probs.items():
                if prob <= 0:
                    continue

                ## Physical compatibility check ##
                # child must be compatible with EVERY event already in the cluster
                admissible = True
                for old_ev in occurred:
                    if child_ev not in allowed.get(old_ev, set()):
                        admissible = False
                        break

                if not admissible:
                    continue

                # stochastic triggering
                if rng.random() < prob:
                    child = {'simID': simID, 'evID': child_ev, 't': parent['t'] + eps_t,
                             'child': parent['child'] + 1, 'parent': parent['evID']}

                    cluster.append(child)
                    occurred.add(child_ev)
                    # allow this event to trigger future generations
                    queue.append(child)

        results.extend(cluster)

    YET_dyn = pd.DataFrame(results).reset_index(drop=True)
    return YET_dyn