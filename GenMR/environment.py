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
GenMR Virtual Environment Generator
===================================

This module defines the environmental layers and objects used in the GenMR digital template. 
Environmental layers are implemented as classes, and associated environmental objects are 
defined as classes or methods.

Layers and Related Objects (v1.1.1)
-----------------------------------
* **Topography** - includes tectonic hills, river valleys, and volcanic edifices  
  - properties: slope, aspect
* **Soil**
  - properties: factor of safety
* **Natural land**
* **Urban land** - includes road network
  - properties: building block value

Layers and Related Objects (v1.1.2)
-----------------------------------
* **Atmosphere**
  - properties: freezing level, tropopause
* **Energy infrastructures**
  - properties: point CIs (refinery, hydrodam placeholder, wind farm, thermal plant), power grid (graph + power supply)
* **Socio-economic**:
  - properties: public safety services (hospitals, police and fire stations), power demand, economic output, grievance level


:Author: Arnaud Mignan, Mignan Risk Analytics GmbH
:Version: 1.2.3
:Date: 2026-12-18
:License: AGPL-3
"""

import numpy as np
import pandas as pd

import copy
from tqdm import tqdm, trange

import matplotlib.pyplot as plt
import matplotlib.colors as plt_col
from matplotlib.lines import Line2D
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MplPolygon
from matplotlib.patches import Patch
ls = plt_col.LightSource(azdeg=45, altdeg=45)

from shapely.geometry import Polygon, Point, MultiPoint, LineString

from scipy.interpolate import RegularGridInterpolator
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.sparse.linalg import spsolve
from skimage.graph import route_through_array
import networkx


from functools import cached_property
from dataclasses import dataclass
import networkx as netx

import GenMR.utils as GenMR_utils


#####################
# ENVIRONMENT SETUP #
#####################

class RasterGrid:
    '''
    Define the coordinates (x, y) of the square pixels of a 2D raster grid.

    Parameters
    ----------
    par : dict
        Dictionary containing the input parameters:
        - w (float) : Pixel width in km
        - xmin (float) : Minimum abscissa of buffer box
        - xmax (float) : Maximum abscissa of buffer box
        - ymin (float) : Minimum ordinate of buffer box
        - ymax (float) : Maximum ordinate of buffer box
        - xbuffer (float) : Buffer width in x direction
        - ybuffer (float) : Buffer width in y direction
        - x0 (float) : Abscissa of reference N-S coastline
        - lat_deg (float) : Latitude at center of grid
    '''
    
    def __init__(self, par):        
#        self.par = par
        self.w = par['w']
        self.xmin = par['xmin']
        self.xmax = par['xmax']
        self.ymin = par['ymin']
        self.ymax = par['ymax']
        self.xbuffer = par['xbuffer']
        self.ybuffer = par['ybuffer']
        self.x0 = par['x0']
        self.lat_deg = par['lat_deg']

        self.xmin_nobuffer = self.xmin + self.xbuffer
        self.xmax_nobuffer = self.xmax - self.xbuffer
        self.ymin_nobuffer = self.ymin + self.ybuffer
        self.ymax_nobuffer = self.ymax - self.ybuffer
        self.x = np.arange(self.xmin - self.w/2, self.xmax + self.w/2, self.w) + self.w/2
        self.y = np.arange(self.ymin - self.w/2, self.ymax + self.w/2, self.w) + self.w/2
        self.xx, self.yy = np.meshgrid(self.x, self.y, indexing='ij')
        self.nx = len(self.x)
        self.ny = len(self.y)

    def __repr__(self):
        return 'RasterGrid({})'.format(self.par)


def downscale_RasterGrid(grid, factor, appl = 'pooling'):
    '''
    Reduce the resolution of a RasterGrid for specific applications.

    The ``appl`` parameter controls how the downscaling is performed:
    - ``topo``    : for topography generation (with outer layer) for later upscaling.
    - ``pooling`` : for max- or mean-pooling.

    Parameters
    ----------
    grid : RasterGrid
        Input raster grid.
    factor : int
        Downscaling factor; the width of each new pixel will be `factor * grid.w`.
    appl : str, optional
        Application mode. Options are ``'topo'`` or ``'pooling'``. Default is ``'pooling'``.

    Returns
    -------
    RasterGrid
        Downscaled raster grid with modified pixel width and adjusted boundaries.
    '''
    w = grid.w * factor
    if appl == 'topo':
        grid_par_lowres = {'w': w,
                       'xmin': grid.xmin - w/2, 'x0': grid.x0, 'xmax': grid.xmax + w/2,
                       'ymin': grid.ymin - w/2, 'ymax': grid.ymax + w/2,
                       'xbuffer': grid.xbuffer, 'ybuffer': grid.ybuffer, 'lat_deg': grid.lat_deg}
    if appl == 'pooling':
        grid_par_lowres = {'w': w,
                       'xmin': grid.xmin + w/2, 'x0': grid.x0, 'xmax': grid.xmax + w/2,
                       'ymin': grid.ymin + w/2, 'ymax': grid.ymax + w/2,
                       'xbuffer': grid.xbuffer, 'ybuffer': grid.ybuffer, 'lat_deg': grid.lat_deg}
    return RasterGrid(grid_par_lowres)



##############################
# NATURAL ENVIRONMENT LAYERS #
##############################

## TOPOGRAPHY ##
class EnvLayer_topo:
    '''
    Define an environmental layer for the topography on a coarser grid before interpolating back to default.
    The state variable is the altitude z(x,y).
    
    Parameters
    ----------
    src : object
        Source object containing the original RasterGrid and perils information.
    par : dict
        Dictionary of parameters controlling topography generation. Keys include:
        - lores_f : int
            Downscaling factor for the raster grid.
        - bg_tan(phi) : float
            Background slope factor for altitude construction.
        - th : bool
            Include earthquake-related topography (EQ).
        - vo : bool
            Include volcanic eruption cone (VE).
        - fr : bool
            Include fractal diamondsquare topography.
        - fr_eta : float
            Scaling factor for fractal topography.
        - rv : bool
            Include river valley damped sine topography (FF).
        - cs : bool
            Include compound bevel topography.

    Attributes
    ----------
    ID : str
        Identifier of the environmental layer ('topo').
    src : object
        Copy of the source object passed as parameter.
    grid : RasterGrid
        Default-resolution grid associated with the source.
    par : dict
        Parameter dictionary passed at initialization.
    z : numpy.ndarray
        2D array of altitude values in meters at the default resolution.
    gridlow : RasterGrid
        Coarser downscaled grid used temporarily during topography construction (deleted after upscaling).
    '''
    def __init__(self, src, par):
        self.ID = 'topo'
        self.src = copy.copy(src)
        self.grid = self.src.grid
        self.par = par
        # downscaling
        self.gridlow = downscale_RasterGrid(self.grid, self.par['lores_f'], appl = 'topo')
        # topo construction by intrusion/extrusion
        zx = (self.gridlow.x - self.grid.x0) * self.par['bg_tan(phi)']
        self.z = np.repeat(zx, self.gridlow.ny).reshape(self.gridlow.nx, self.gridlow.ny)
        if self.par['th'] and 'EQ' in self.src.par['perils']:
            self.z += self.model_th_ellipsoid()
        if self.par['vo'] and 'VE' in self.src.par['perils']:
            self.z += self.model_vo_cone()
        if self.par['fr']:
            zfr = self.model_fr_diamondsquare()
            zfr = zfr / np.max(np.abs(zfr)) * np.max(self.z) * self.par['fr_eta']
            self.z += zfr
        if self.par['rv'] and 'FF' in self.src.par['perils']:
            self.z = self.model_rv_dampedsine()
        if self.par['cs']:
            self.z = self.model_cs_compoundbevel()
        # upscaling
        interp = RegularGridInterpolator((self.gridlow.x, self.gridlow.y), self.z)
        self.z = interp((self.grid.xx, self.grid.yy)) * 1e3
        delattr(self, 'gridlow')
        # intrude river channel
        if self.par['rv']:
            nriv = len(self.src.par['FF']['riv_y0'])
            river_xi, river_yi, river_zi, river_id = self.river_coord
            for riv in range(nriv):
                Q = self.src.par['FF']['Q_m3/s'][riv]
                river_h = Q / (2 * (self.grid.w * 1e3)**2)                       # 2 N-S pixels to facilitate CA flow
                indriv = np.where(river_id == riv)
                river_x = river_xi[indriv]
                river_y = river_yi[indriv]
                for i in range(len(river_x)):
                    indx0 = np.where(self.grid.x > river_x[i] - 1e-6)[0]
                    y0 = self.grid.y[self.grid.y > river_y[i] - 1e-6][0]
                    indy0 = np.where(self.grid.y == y0)[0]
                    self.z[indx0[0],indy0] = self.z[indx0[0],indy0] - river_h * 2       # river ordinate
                    self.z[indx0[0],indy0-1] = self.z[indx0[0],indy0-1] - river_h * 2   # pixel below river ordinate
        if self.par['calc_d2coastline']:
            self.d2coastline = self.calc_d2coastline()
        if self.par['calc_d2river']:
            self.d2river = self.calc_d2river()

    def __repr__(self):
        return 'EnvLayer_topo({},{},{})'.format(repr(self.grid), self.par, self.src)
    
    @property
    def coastline_coord(self):
        '''
        Compute the coordinates of the coastline based on the topography.

        Returns
        -------
        xc : list of float
            x-coordinates of the coastline points, taken as the last grid cell 
            in each column where elevation `z <= 0`.
        yc : ndarray of float
            y-coordinates of the grid columns corresponding to the coastline.
        '''
        if len(self.z) == self.grid.nx:
            xc = [self.grid.x[self.z[:,j] <= 0][-1] for j in range(self.grid.ny)]
            yc = self.grid.y
        else:
            xc = [self.gridlow.x[self.z[:,j] <= 0][-1] for j in range(self.gridlow.ny)]
            yc = self.gridlow.y
        return xc, yc

    @property
    def river_coord(self):
        '''
        Compute the coordinates and identifiers of rivers using a damped sine model.

        Returns
        -------
        river_xi : ndarray of float
            x-coordinates of river points.
        river_yi : ndarray of float
            y-coordinates of river points.
        river_zi : ndarray of float
            Elevation values at river points.
        river_id : ndarray of int
            Identifier for each river segment.
        '''
        return calc_coord_river_dampedsine(self.grid, self.src.par['FF'], z = self.z)

    @property
    def slope(self):
        '''
        Compute the slope of the topography in degrees.

        Uses a 3x3 kernel finite-difference method to estimate gradients 
        of the elevation field `z(x, y)`.

        Returns
        -------
        slope : ndarray of float
            2D array of slope values in degrees at each grid point.
        '''
        tan_slope, _ = self.calc_topo_attributes(self.z, self.grid.w)
        slope = np.arctan(tan_slope) * 180 / np.pi
        return slope

    @property
    def aspect(self):
        '''
        Compute the aspect (orientation) of the topography in degrees.

        Aspect is calculated from the x- and y- gradients of the elevation 
        field `z(x, y)` using a 3x3 kernel finite-difference method.

        Returns
        -------
        aspect : ndarray of float
            2D array of aspect values in degrees at each grid point.
            Values indicate the downslope direction.
        '''
        _, aspect = self.calc_topo_attributes(self.z, self.grid.w)
        return aspect

    ###############################################
    # layer modifiers, incl. peril source objects #
    ###############################################

    def algo_diamondsquare(self, i, roughness, sig, rng):
        '''
        Generate a fractal topography using the Diamond-Square algorithm.

        The algorithm creates a 2D height matrix with fractal properties, 
        controlled by the roughness parameter. The final matrix size is 
        (2^i + 1) × (2^i + 1).

        Parameters
        ----------
        i : int
            Number of iterations; determines the size of the final matrix as 2^i + 1.
        roughness : float
            Roughness parameter (0 < roughness < 1). Equivalent to 1-H, 
            where H is the Hurst exponent (fractal dimension D = 3-H).
        sig : float
            Standard deviation of the random deviations added at each step.
        rng : numpy.random.Generator
            Random number generator used to create Gaussian noise for the surface.

        Returns
        -------
        m : ndarray, shape (2^i + 1, 2^i + 1)
            2D array representing the generated fractal topography.
        '''
        size = 2**i+1
        m = np.zeros((size, size))
        # main loop
        for side_length in 2**np.flip(np.arange(1,i+1)):
            half_side = int(side_length/2)
            #square step
            for col in np.arange(1, size, side_length):
                for row in np.arange(1,size, side_length):
                    avg = np.mean([m[row-1, col-1],                          #upper left
                                   m[row+side_length-1, col-1],              #lower left
                                   m[row-1, col+side_length-1],              #upper right
                                   m[row+side_length-1, col+side_length-1]]) #lower right

                    m[row+half_side-1, col+half_side-1] = avg + rng.normal(0, sig, 1)
            #diamond step
            for row in np.arange(1, size, half_side):
                for col in np.arange((col+half_side)%side_length, size, side_length):
                    avg = np.mean([m[(row-half_side+size) % size-1, col-1],  #above
                                   m[(row+half_side) % size-1, col-1],       #below
                                   m[row-1, (col+half_side) % size-1],       #right
                                   m[row-1, (col-half_side) % size-1]])      #left

                    m[row-1, col-1] = avg + rng.normal(0, sig, 1)
                    #handle the edges by wrapping around to the other side of the array
                    if row == 0:
                        m[size-1-1, col-1] = avg
                    if col == 0: 
                        m[row-1, size-1-1] = avg
            #reduce standard deviation of random deviation by roughness factor
            sig = sig*roughness
        return m

    def model_th_ellipsoid(self):
        '''
        Generate a topography perturbation due to earthquake fault segments using ellipsoidal shapes.

        Each fault segment is represented as a 3D ellipsoid based on its geometry
        (length, width, strike, dip) and mechanical parameters.

        Returns
        -------
        zth : ndarray, shape (gridlow.nx, gridlow.ny)
            2D array representing the additional topography induced by 
            all earthquake fault segments. Values are added to the existing 
            topography during intrusion/extrusion.
        '''
        zth = np.zeros((self.gridlow.nx, self.gridlow.ny))
        flt_x, flt_y, flt_id, seg_id, seg_strike, seg_L = (
            self.src.EQ_char[k] for k in ['x', 'y', 'fltID', 'segID', 'strike', 'segL']
        )
        n_seg = len(np.unique(seg_id))
        xc, yc, zc = [np.zeros(n_seg), np.zeros(n_seg), np.zeros(n_seg)]
        for seg in range(n_seg):
            indseg = seg_id == seg
            indflt = int(flt_id[indseg][0])
            xi = flt_x[indseg]
            yi = flt_y[indseg]
            z_toptrace = self.src.par['EQ']['z_km'][indflt]
            W = self.src.par['EQ']['w_km'][indflt]
            dip = self.src.par['EQ']['dip_deg'][indflt] * np.pi / 180
            mec = self.src.par['EQ']['mec'][indflt]
            L = seg_L[seg]
            strike = seg_strike[seg] * np.pi / 180
            # ellipsoid axes
            Le = L/np.sqrt(2) # / 2
            We = W/np.sqrt(2) # / 2
            Pe = We/2
            # ellipsoid centroid
            xc_toptrace = np.median(xi)
            yc_toptrace = np.median(yi)
            W_toptrace = W * np.cos(dip)
            W_vert = W * np.sin(dip)
            sign = (xi[1] - xi[0]) / np.abs(xi[1] - xi[0])
            sign2 = strike/np.abs(strike)
            xc[seg] = xc_toptrace + sign*sign2 * np.cos(strike) * W_toptrace / 2
            yc[seg] = yc_toptrace - sign * np.sin(strike) * W_toptrace / 2            
            zc[seg] = z_toptrace - W_vert / 2 + self.par['th_Dz_km']
            # ellipsoid
            for i in range(self.gridlow.nx):
                for j in range(self.gridlow.ny):                
                    # rotate xi, yi, xc, yc
                    x_rot = self.gridlow.x[i] * np.sin(strike) + self.gridlow.y[j] * np.cos(strike)
                    y_rot = -self.gridlow.x[i] * np.cos(strike) + self.gridlow.y[j] * np.sin(strike)
                    xc_rot = xc[seg] * np.sin(strike) + yc[seg] * np.cos(strike)
                    yc_rot = -xc[seg] * np.cos(strike) + yc[seg] * np.sin(strike)  
                    with np.errstate(invalid='ignore', divide='ignore'):
                        zth_tmp = Pe * np.sqrt(1 - (x_rot-xc_rot)**2/Le**2 - (y_rot-yc_rot)**2/We**2) +zc[seg]
                    if not np.isnan(zth_tmp):
                        if zth[i,j] < zth_tmp:
                            zth[i,j] = zth_tmp
        return zth

    def model_vo_cone(self):
        '''
        Generate topography perturbations for volcanic eruptions using conical shapes.

        Each volcanic eruption source is represented as a truncated cone,
        with height and base width defined in the parameters.

        Returns
        -------
        zvo : ndarray, shape (gridlow.nx, gridlow.ny)
            2D array of elevation contributions from all volcanic cones.
            Values are additive to the existing topography.
        '''
        zvo = np.zeros((self.gridlow.nx, self.gridlow.ny))
        for src_i in range(len(self.src.par['VE']['x'])):
            r = np.sqrt((self.gridlow.xx - self.src.par['VE']['x'][src_i])**2 + \
                        (self.gridlow.yy - self.src.par['VE']['y'][src_i])**2).reshape(self.gridlow.nx, \
                                                                                       self.gridlow.ny)
            indr = np.where(r <= .5 * self.par['vo_w_km'][src_i])
            zvo[indr] = zvo[indr] + (.5 * self.par['vo_w_km'][src_i] - r[indr]) * \
                        self.par['vo_h_km'][src_i] / (.5 * self.par['vo_w_km'][src_i])
        return zvo
    
    def model_fr_diamondsquare(self):
        '''
        Generate fractal topography using the Diamond-Square algorithm.

        The fractal surface is created on the downscaled grid (`gridlow`) 
        with roughness determined by the Hurst exponent derived from the 
        fractal dimension parameter `fr_Df`.

        Returns
        -------
        zfr_cropped : ndarray, shape (gridlow.nx, gridlow.ny)
            2D array representing the fractal elevation field (unitless or in km
            depending on scaling). Cropped to match the low-resolution grid size.
        '''
        # topography parameters
        H = 3 - self.par['fr_Df']         # Hurst exponent = roughness max at H = 0
        itr_i = np.arange(3,15)
        nfrac_i = 2**itr_i + 1
        nmax = max([self.gridlow.nx, self.gridlow.ny])
        itr = itr_i[nfrac_i >= nmax][0]   # true fractal -> iter=Inf. Here gives resolution of system    
#        l = 2**itr + 1
        rng = np.random.RandomState(self.par['fr_seed'])
        zfr = self.algo_diamondsquare(itr, 1 - H, 1, rng)
        zfr_cropped = zfr[0:self.gridlow.nx, 0:self.gridlow.ny]
        return zfr_cropped

    def model_rv_dampedsine(self):
        '''
        Generate river valley topography using a damped sine function along the x-axis.

        Each river is modeled with an exponentially decaying sinusoidal profile
        in the north-south direction and a linear slope along the west-east direction.
        River depth is blended with the existing topography using a scaling factor.

        Returns
        -------
        zrv : ndarray, shape (gridlow.nx, gridlow.ny)
            2D array representing the elevation adjustments for all river valleys.
            Values are additive to the existing low-resolution topography.
        '''
        nriv = len(self.src.par['FF']['riv_y0'])
        for riv in range(nriv):
            zrv = np.zeros((self.gridlow.nx, self.gridlow.ny))
            # river valley contour            
            expdecay = self.src.par['FF']['riv_A_km'][riv] * \
                        np.exp(-self.src.par['FF']['riv_lbd'][riv] * self.gridlow.x)
            yrv_0 = expdecay * np.cos(self.src.par['FF']['riv_ome'][riv] * self.gridlow.x) \
                        + self.src.par['FF']['riv_y0'][riv]
            yrv_N = self.src.par['FF']['riv_y0'][riv] + (expdecay + self.gridlow.w/2)
            yrv_S = self.src.par['FF']['riv_y0'][riv] - (expdecay + self.gridlow.w/2)
            yrv_N[yrv_N > self.gridlow.ymax] = self.gridlow.ymax
            yrv_S[yrv_S < self.gridlow.ymin] = self.gridlow.ymin
            # river valley z(W-E profile)
            ind = np.where(self.gridlow.y >= self.src.par['FF']['riv_y0'][riv] - 1e-6)[0][0]
            indtmp = self.z[:,ind] >= 0
            x_coastline = self.gridlow.x[indtmp][0]
            zrv_0 = (self.gridlow.x - x_coastline) * self.par['rv_tan(phiWE)']
            # river valley z(x,y)
            for i in range(self.gridlow.nx):
                yS = self.gridlow.y[self.gridlow.y <= yrv_S[i]][-1]
                y0 = self.gridlow.y[self.gridlow.y >= yrv_0[i]][0]
                yN = self.gridlow.y[self.gridlow.y >= yrv_N[i]][0]
                indy0 = np.where(self.gridlow.y == y0)[0]
                zrv[i,indy0] = zrv_0[i]
                zrv[i,indy0-1] = zrv_0[i]
                zrv[i,np.logical_and(self.gridlow.y >= yS, self.gridlow.y < y0)] = zrv_0[i]
                zrv[i,np.logical_and(self.gridlow.y <= yN, self.gridlow.y > y0)] = zrv_0[i]
                zrv[i,self.gridlow.y < yS] = zrv_0[i] + \
                        np.abs(self.gridlow.y[self.gridlow.y < yS] - yS) * self.par['rv_tan(phiNS)']
                zrv[i,self.gridlow.y > yN] = zrv_0[i] + \
                        np.abs(self.gridlow.y[self.gridlow.y > yN] - yN) * self.par['rv_tan(phiNS)']
            for i in range(self.gridlow.nx):
                for j in range(self.gridlow.ny):
                    if zrv[i,j] >= self.z[i,j]:
                        zrv[i,j] = self.z[i,j]
                    else:
                        zrv[i,j] = zrv[i,j] + self.par['rv_eta'] * self.z[i,j]
        return zrv

    def model_cs_compoundbevel(self):
        '''
        Generate a compound bevel topography along the coastline.

        For each column in the grid, the topography is adjusted near the coastline 
        using a linear slope (bevel) over a specified width (`cs_w_km`) and blended 
        with the existing elevation using a scaling factor (`cs_eta`). The slope 
        does not exceed the maximum defined by `cs_tan(phi)` or the inland elevation.

        Returns
        -------
        zcs : ndarray, shape (gridlow.nx, gridlow.ny)
            2D array representing the adjusted elevation with compound bevels 
            along the coastline.
        '''
        xc, _ = self.coastline_coord
        zcs = np.copy(self.z)
        for j in range(self.gridlow.ny):
            indcs = np.logical_and(self.gridlow.x >= xc[j], self.gridlow.x < xc[j] + self.par['cs_w_km'])
            indinland = self.gridlow.x >= xc[j] + self.par['cs_w_km']
            zcs_max = np.min([self.par['cs_tan(phi)'] * self.par['cs_w_km'], self.z[indinland, j][0]])
            zcs[indcs,j] = np.linspace(0, zcs_max, np.sum(indcs)) + self.par['cs_eta'] * self.z[indcs,j]
        return zcs

    def calc_d2coastline(self):
        coast_x, coast_y = self.coastline_coord
        coastline = LineString(np.column_stack([coast_x, coast_y]))
        dist_to_coast = np.zeros_like(self.grid.xx)
        for i in trange(self.grid.xx.shape[0], desc = 'Calculating distance to coastline'):
            for j in range(self.grid.xx.shape[1]):
                p = Point(self.grid.xx[i, j], self.grid.yy[i, j])
                dist_to_coast[i, j] = coastline.distance(p)
        return dist_to_coast

    def calc_d2river(self):
        river_x, river_y, _, _ = self.river_coord
        river = LineString(np.column_stack([river_x, river_y]))
        dist_to_river = np.zeros_like(self.grid.xx)
        for i in trange(self.grid.xx.shape[0], desc = 'Calculating distance to river'):
            for j in range(self.grid.xx.shape[1]):
                p = Point(self.grid.xx[i, j], self.grid.yy[i, j])
                dist_to_river[i, j] = river.distance(p)
        return dist_to_river

    @staticmethod
    def calc_topo_attributes(z, w):
        '''
        Compute slope and aspect of a 2D topography grid using finite differences.

        The topography is first converted from meters to kilometers. Gradients 
        are computed with a 3x3 kernel (central differences) using `np.gradient`.
        Slope is expressed in degrees, and aspect is calculated following standard 
        geographic conventions.

        Parameters
        ----------
        z : ndarray, shape (nx, ny)
            2D array of elevation values in meters.
        w : float
            Grid spacing (pixel width) in km.

        Returns
        -------
        tan_slope : ndarray, shape (nx, ny)
            Tangent of the slope at each grid point (unitless).
        aspect : ndarray, shape (nx, ny)
            Aspect angle at each grid point in degrees, measured clockwise from north.
        '''
        z = np.pad(z*1e-3, 1, 'edge')   # from m to km
        # 3x3 kernel method to get dz/dx, dz/dy
        dz_dy, dz_dx = np.gradient(z)
        dz_dx = dz_dx[1:-1,1:-1] / w
        dz_dy = (dz_dy[1:-1,1:-1] / w) * (-1)
        tan_slope = np.sqrt(dz_dx**2 + dz_dy**2)
    #    slope = np.arctan(tan_slope) * 180 / np.pi
        aspect = 180 - np.arctan(dz_dy/dz_dx)*180/np.pi + 90 * (dz_dx + 1e-6) / (np.abs(dz_dx) + 1e-6)
        return tan_slope, aspect



## ATMOSPHERE ##
class EnvLayer_atmo:
    '''
    Environmental layer representing atmospheric properties over a raster grid.

    The state variable is near-surface air temperature `T`. IN CONSTRUCTION

    Space-time resolution:
    - Sea-level reference temperature `T0_day`: daily (Ndoy = 365, no leap year), single location
      (latitude of the grid), used for daily events (e.g., heatwaves, droughts, rainstorms).
    - Spatial fields `T` and `p`: monthly (12 layers) on the (ny, nx) grid, built from the monthly
      mean of `T0_day` and the topography. Daily spatial fields are not stored for memory reasons.

    Parameters
    ----------
    topo : EnvLayer_topo
        The topography layer used as reference for the atmosphere layer.
    par : dict
        Dictionary of parameters for the atmosphere layer. Expected keys include:
        - 'lapse_rate_degC/km' : float
            Temperature lapse rate (°C/km).
        - 'p0_kPa' : float
            Mean sea-level atmospheric pressure (kPa).

    Attributes
    ----------
    ID : str
        Identifier of the layer ('atmo').
    topo : EnvLayer_topo
        Reference topography layer.
    par : dict
        Parameter dictionary provided at initialization.
    grid : RasterGrid
        Grid associated with the topography layer (provides lat_deg).
    T0_day : ndarray, shape (365,)
        Daily reference near-surface air temperature (°C) at z=0 (EBCM), one value per day of year.
    T0 : ndarray, shape (12,)
        Monthly mean of `T0_day` (°C) at z=0, one value per calendar month.
    T : ndarray, shape (12, grid.ny, grid.nx)
        Monthly near-surface air temperature (°C) at z(x,y), from `T0` and the lapse rate.
    p0 : float
        Reference surface pressure at z=0 (kPa).
    p : ndarray, shape (12, grid.ny, grid.nx)
        Monthly surface pressure (kPa) at z(x,y), hydrostatic from (T0, p0) at z=0.
    '''
    def __init__(self, topo, par):
        self.ID = 'atmo'
        self.topo = copy.copy(topo)
        self.grid = self.topo.grid
        self.par = copy.copy(par)
        self.par['z_tropopause_km'] = self.calc_z_tropopause(self.grid.lat_deg)       # tropopause altitude (km)

        days_per_mon = GenMR_utils.days_per_mon                                       # 365 days, no leap year
        Ndoy = sum(days_per_mon)

        doy = np.arange(1, Ndoy + 1)
        ti = (doy - .5) / Ndoy                                                        # decimal year
        self.T0_day, _, _ = self.calc_T0_EBCM(self.grid.lat_deg, ti)
        self.T0 = np.bincount(np.repeat(np.arange(12), days_per_mon), weights = self.T0_day) / days_per_mon
        topo_z_corr = self.topo.z.copy() * 1e-3                                       # m to km
        topo_z_corr[topo_z_corr < 0.] = 0                                             # water surface at z=0
        self.T = self.calc_T_z(topo_z_corr[None, :, :], self.T0[:, None, None], lapse_rate = self.par['lapse_rate_degC/km'])
        self.p0 = self.par['p0_kPa']
        self.p = self.calc_p_hydrostatic(topo_z_corr[None, :, :] * 1e3,               # height above sea level (m)
                                         self.par['lapse_rate_degC/km'] * 1e-3,       # K/m
                                         self.T0[:, None, None],                      # sea-level T (°C), monthly mean
                                         self.p0)
        self.T = self.T.astype(np.float32)
        self.p = self.p.astype(np.float32)

    @property
    def z_freezinglevel(self):
        return self.calc_z_freeze(self.T0, self.par['lapse_rate_degC/km'])
    
    
    @staticmethod
    def calc_T0_EBCM(lat, t, phase = np.pi, s = 1.):
        '''
        Calculate the zonal and seasonal surface temperature in a simple Energy Balance Climate Model (EBCM).

        This function implements a 1-D diffusive EBM with constant albedo, solved analytically 
        following North et al. (1981). It includes:

        - Global annual-mean temperature (T0)
        - Annual-mean latitudinal deviations (T_zonal)
        - Approximate seasonal variation

        Parameters
        ----------
        lat : float or ndarray
            Latitude in degrees (−90° to 90°). Positive for Northern Hemisphere.
        t : int
            Time as fraction of year [0,1]. Used to compute the seasonal phase.
        phase : float, optional
            Phase shift of the seasonal cycle in radians. Default is π, 
            which aligns Northern Hemisphere summer with month ~6 (June).
        s : float, optional
            Calibration factor applied to the seasonal component of the EBCM.
            The factor scales the amplitude of the annual temperature cycle while
            preserving its phase and annual mean. Default is 1 (no calibration).

        Returns
        -------
        T : float or ndarray
            Temperature at the given latitude and month (°C), including seasonal variation.
        T_zonal : float or ndarray
            Annual-mean latitudinal temperature (zonal) at the given latitude (°C).
        T0 : float
            Global annual-mean temperature (°C).

        References
        ----------
        North et al. (1981), Energy Balance Climate Models. Rev. Geophys. Space Phys. 19(1), 91-121
        '''

        S0 = 1366  # Solar constant (W/m2): irradiance on flat surface perp. to the Sun’s rays at mean Earth–Sun dist.
        A = 211    # (W/m2) - value from Graves et al. (1993:tab.3) as used in North & Stevens (2006)
        B = 1.90   # (W/m2/°C) - value from Graves et al. (1993:tab.3) as used in North & Stevens (2006)
        ap = .7    # Earth coalbedo = 1 - albedo
        S2 = -.477
        D = .649   # (W/m2/°C)

        Q = S0/4.  # because of ratio of a sphere’s area to that of a disk (Adisk = π R**2, Asphere=4π R**2)

        x = np.sin(np.radians(lat))

        # global mean
        T0 = (Q * ap - A) / B               # eq.8, also eq.31

        # zonal deviation (analytic)
        P2 = .5 * (3 * x**2 - 1)            # second Legendre polynomial
        T2 = (Q * ap * S2) / (B + 6*D)      # deriv. from combining eqs.28 and 30 -> T2=Q*H2/(B+6D) (delta_kronecker=0)

        T_zonal = T0 + T2 * P2              # eq.32, see also eq.25 - no seasonality implemented

        # temporal effect (seasonality)
        P1 = x                              # first Legendre polynomial
        T = T0 + s * T0 * np.cos(2*np.pi * t - phase) * P1 + T2 * P2      # eq.168 with s=1 added

        return T, T_zonal, T0


    @staticmethod
    def calc_T_z(z, T0, lapse_rate = 6.5):
        '''
        Compute atmospheric temperature at height z above the surface.

        Parameters
        ----------
        z : float or ndarray
            Altitude above the surface (km)
        T0 : float or ndarray
            Surface temperature (°C) at z = 0
        lapse_rate : float, optional
            Temperature decrease with altitude (°C/km). Default is 6.5°C/km (average value).

        Returns
        -------
        T : float or ndarray
            Temperature at altitude z (°C)
        '''
        T_z = T0 - lapse_rate * z
        return T_z

        
    @staticmethod
    def calc_z_tropopause(lat, method = 'Mateus_etal2022'):
        '''
        Calculate the tropopause height as a function of latitude using empirical models.

        This function provides approximate tropopause height based on two different
        published methods:

        - `'Son_etal2011'`: Uses the minimum tropopause height from Son et al. (2011)
          and applies a correction to approximate the mean height.
        - `'Mateus_etal2022'`: Uses the sigmoid fit provided by Mateus et al. (2022),
          removing seasonal (day-of-year) dependence
          as its impact is negligible.

        Parameters
        ----------
        lat : float or ndarray
            Latitude in degrees (-90° to 90°). Positive for Northern Hemisphere.
        method : str, optional
            Choice of empirical method. Options are:
            - `'Son_etal2011'` : Uses Son et al. (2011) data with correction.
            - `'Mateus_etal2022'` : Uses Mateus et al. (2022) empirical model (default).

        Returns
        -------
        z_tropopause : float or ndarray
            Tropopause height in kilometers at the specified latitude(s).

        References
        ----------
        Son et al. (2011), The fine-scale structure of the global tropopause derived from 
          COSMIC GPS radio occultation measurements. J. Geophys. Res. 116, D20113, doi:10.1029/2011JD016030
        Mateus et al. (2022), Global Empirical Models for Tropopause Height Determination.
          Remote Sensing 14, 4303, doi: 10.3390/rs14174303
        '''
        if method == 'Son_etal2011':
            z_corr = 5.    # km - to be consistent with 'Mateus_etal2022'
            z_min_tropopause = 7.5 + 2.5 * np.cos(2*np.radians(lat))
            z_tropopause = z_min_tropopause + z_corr
        if method == 'Mateus_etal2022':
            # param. values for northern hemisphere, PVU=3.5 (tab.3)
            a0, a1, a2, a3, a4, a5 = 8.499, 7.823, 26.73, -1.58, .098, -.126
            #doy = (mon-.5) / 12 * 365.
            z_tropopause = a0 + a1 / (1 + np.exp(-(lat - a2)/a3))**a4 #+ a5 * np.cos(2*np.pi * (doy))
        z_tropopause = np.round(z_tropopause, decimals = 3)
        return z_tropopause   # km

    
    @staticmethod
    def calc_z_freeze(T0, lapse_rate):
        '''
        Calculate freezing level in kilometres.

        Parameters
        ----------
        T0 : float or ndarray
            Surface temperature (°C) at z = 0
        lapse_rate : float
            Temperature decrease with altitude (°C/km)

        Returns
        -------
        T : float or ndarray
            Temperature at altitude z (°C)
        '''
        z_freeze = T0 / lapse_rate
        return z_freeze


    @staticmethod
    def calc_p_hydrostatic(z_m, lapse_rate_m, T0_deg, p0_kPa, z0_m = 0.):
        '''
        Hydrostatic atmospheric pressure assuming a constant temperature lapse rate.

        Pressure is computed from the hydrostatic balance under the assumptions of:
        - ideal gas behavior,
        - constant gravitational acceleration,
        - a linear temperature profile with height.

        Parameters
        ----------
        z_m : ndarray
            Geometric height above the reference level z0 (m).
        lapse_rate_m : float
            Temperature lapse rate (K/m-1 or °C/m).
        T0_deg : float
            Air temperature at the reference level z0 (°C).
        p0_kPa : float
            Atmospheric pressure at the reference level z0 (kPa) with synoptic-scale pressure variations 
            prescribed through p0.
        z0_m : float, optional
            Reference altitude (m). Default is 0 m.

        Returns
        -------
        p_kPa : ndarray
            Atmospheric pressure at height z_m (kPa).

        Notes
        -----
        The temperature profile is assumed to be

            T(z) = T0 - Γ (z - z0)

        where Γ is the constant lapse rate.

        Under hydrostatic balance and the ideal gas law,

            dp/dz = -ρ g
            ρ = p / (R_d T)

        which yields the analytical solution

            p(z) = p0 * [ T(z) / T0 ]^( g / (R_d Γ) )

        where:
            g   = 9.80665 m s⁻² (gravitational acceleration)
            R_d = 287.05 J kg⁻¹ K⁻¹ (gas constant for dry air)
        '''
        g = 9.80665       # standard Gravity (m/s2)
        R_d = 287.05      # specific gas constant for dry air  (J/kg/K)
        
        T0_K = T0_deg + 273.15
        T_z = T0_K - lapse_rate_m * (z_m - z0_m)

        if np.any(T_z <= 0):
            raise ValueError('Computed temperature is non-physical (T <= 0 K)')

        exponent = g / (R_d * lapse_rate_m)
        p_Pa = p0_kPa * 1e3 * (T_z / T0_K) ** exponent
        p_kPa = p_Pa * 1e-3
        return p_kPa



## SOIL ##
class EnvLayer_soil:
    '''
    Environmental layer representing soil properties over a raster grid.

    The state variable is soil thickness `h`. Additional characteristics 
    include water height `hw` and optional corrections for unstable soil.

    Parameters
    ----------
    topo : EnvLayer_atmo
        The topography layer used as reference for the soil layer.
    par : dict
        Dictionary of parameters for the soil layer. Expected keys include:
        - 'h0_m' : float
            Reference soil thickness in meters.
        - 'wat_h_m' : float
            Water height in meters.
        - 'corr' : str
            Correction method for unstable soil, e.g., 'remove_unstable'.

    Attributes
    ----------
    ID : str
        Identifier of the layer ('soil').
    topo : EnvLayer_topo
        Reference topography layer.
    par : dict
        Parameter dictionary provided at initialization.
    grid : RasterGrid
        Grid associated with the topography layer.
    h : ndarray, shape (grid.nx, grid.ny)
        Soil thickness in meters.
    hw : float
        Water height in meters.
    '''
    def __init__(self, topo, par):
        self.ID = 'soil'
        self.topo = copy.deepcopy(topo)
        self.par = par
        self.grid = self.topo.grid
        self.h = np.repeat(self.par['h0_m'], self.grid.nx * self.grid.ny).reshape(self.grid.nx, self.grid.ny)
        self.hw = self.par['hw0_tot_m']
        
        if self.par['corr'] == 'remove_unstable':
            # fix h = 0 (scarp) for unstable soil FS<1
            self.h[self.FS_value <= 1] = 0

    @property
    def FS_value(self):
        '''
        Compute the factor of safety (FS) for slope stability.

        Returns
        -------
        FS : numpy.ndarray
            2D array of FS values computed using soil thickness, wetness, slope, and soil parameters.
        '''
        val = calc_FS(self.topo.slope, self.h, self.wetness, self.par)
        return val
    
    @property
    def FS_state(self):
        '''
        Determine the categorical FS state from FS values.

        Returns
        -------
        FS_code : numpy.ndarray
            2D array of integers representing soil stability:
            - 0: stable (FS > 1.5)
            - 1: critical (1 < FS <= 1.5)
            - 2: unstable (FS <= 1)
        '''
        FS = np.copy(self.FS_value)
        FS_code = get_FS_state(FS)
        return FS_code

    @property
    def wetness(self):
        '''
        Compute the soil wetness ratio for each grid cell.

        Returns
        -------
        wetness : numpy.ndarray
            2D array of wetness ratio (dimensionless) in [0,1].
        '''
        wetness = np.ones((self.grid.nx, self.grid.ny))
        indno0 = np.where(self.h != 0)
        wetness[indno0] = self.hw / self.h[indno0]            # hw a scalar for now, possible grid in future
        wetness[wetness > 1] = 1                              # max saturation
        return wetness

def calc_wetness_LS(h, S_mm, par, theta0 = None):
    '''
    Wetness ratio (saturated fraction of the soil thickness) after a rain event.

    The rain first fills the deficit to field capacity; only the excess builds a water table,
    whose thickness is the excess divided by the drainable porosity.

    Parameters
    ----------
    h : ndarray
        Soil thickness (m).
    S_mm : float
        Rain column of the event (mm).
    par : dict
        Soil parameters. Must contain ``theta_fc``, ``theta0`` and ``n_drain``.
    theta0 : float, optional
        Antecedent volumetric water content. Default is ``par['theta0']``.

    Returns
    -------
    wetness : ndarray
        Wetness ratio in [0, 1]; 0 where there is no soil.
    '''
    theta0 = par['theta0'] if theta0 is None else theta0
    wetness = np.zeros_like(h, dtype = float)
    m = h > 0
    wetness[m] = np.clip((S_mm * 1e-3 / h[m] - (par['theta_fc'] - theta0)) / par['n_drain'], 0., 1.)
    return wetness
        
def calc_FS(slope, h, w, par):
    '''
    Calculate the Factor of Safety (FS) for slope stability using the SINMAP approach 
    (Pack et al., 1998).

    Parameters
    ----------
    slope : numpy.ndarray
        2D array of slope angles in degrees.
    h : numpy.ndarray
        2D array of soil thickness (m).
    w : numpy.ndarray
        2D array of wetness ratio (dimensionless, typically between 0 and 1).
    par : dict
        Dictionary of soil and material parameters:
        - Ceff_Pa : float
            Effective cohesion (Pa).
        - rho_kg/m3 : float
            Soil density (kg/m³).
        - phieff_deg : float
            Effective friction angle (degrees).
        - (optional) Other constants: g_earth, rho_wat used in calculations.

    Returns
    -------
    FS : numpy.ndarray
        2D array of Factor of Safety values for each grid cell.
        Values > 1 indicate stability; values < 1 indicate potential failure.

    References
    ----------
    Pack RT, Tarboton DG, Goodwin CN (1998), The SINMAP Approach to Terrain Stability Mapping. 
    Proceedings of the 8th Congress of the International Association of Engineering Geology, Vancouver, BC, 
    Canada, 21 September 1998
    '''
    with np.errstate(divide='ignore', invalid='ignore'):
        FS = (par['Ceff_Pa'] / (par['rho_kg/m3'] * GenMR_utils.g_earth * h) + np.cos(slope * np.pi/180) * \
             (1 - w * GenMR_utils.rho_wat / par['rho_kg/m3']) * np.tan(par['phieff_deg'] * np.pi/180)) / \
             np.sin(slope * np.pi/180)
    return FS

def get_FS_state(FS):
    '''
    Assign a stability code based on the Factor of Safety (FS).

    Parameters
    ----------
    FS : numpy.ndarray
        Array of Factor of Safety values for each grid cell.

    Returns
    -------
    FS_code : numpy.ndarray
        Array of integer stability codes corresponding to FS:
        - 0 : stable (FS > 1.5)
        - 1 : critical (1 < FS <= 1.5)
        - 2 : unstable (FS <= 1)
    '''
    FS_code = np.zeros_like(FS)
    FS_code[FS > 1.5] = 0                                 # stable
    FS_code[np.logical_and(FS > 1, FS <= 1.5)] = 1        # critical
    FS_code[FS <= 1] = 2                                  # unstable
    return FS_code



## NATURAL LAND ##
class EnvLayer_natLand:
    '''
    Defines an environmental layer for natural land classification, including water, forest, and grassland.

    Parameters
    ----------
    soil : EnvLayer_soil
        Soil layer object containing topography, soil thickness, and wetness information.
    par : dict
        Dictionary of parameters controlling land classification. Keys include:
        - ve_treeline_m : float
            Elevation threshold (m) above which forest does not grow.

    Attributes
    ----------
    ID : str
        Identifier of the layer, set to 'natLand'.
    soil : EnvLayer_soil
        Copy of the input soil layer.
    grid : RasterGrid
        Grid object defining the spatial domain and resolution.
    topo : EnvLayer_topo
        Copy of the topography layer associated with the soil layer.
    src : object
        Source object containing original RasterGrid and perils information.
    par : dict
        Dictionary of parameters controlling land classification.
    S : numpy.ndarray
        Integer array of land class codes:
        - -1 : water
        - 0  : grassland
        - 1  : forest
    hW : numpy.ndarray
        River height (m) in river cells, zeros elsewhere.
    '''
    def __init__(self, soil, par):
        self.ID = 'natLand'
        self.soil = copy.deepcopy(soil)
        self.grid = self.soil.grid
        self.topo = self.soil.topo
        self.src = self.soil.topo.src
        self.par = par
        # class: -1 = water mask, 0 = grassland, 1 = forest, ...
        self.S = np.zeros((self.grid.nx, self.grid.ny))
        self.hW = np.zeros((self.grid.nx, self.grid.ny))
        # define vegetation
        indforest = np.logical_and(self.soil.h >= 0, \
                                   np.logical_and(self.topo.z >= 0, self.topo.z < par['ve_treeline_m']))
        self.S[indforest] = 1
        self.S[self.topo.z < 0] = -1
        # make river channel as 2 N-S bins for smooth flow
        if 'FF' in self.src.par['perils']:
            nriv = len(self.src.par['FF']['riv_y0'])
            river_xi, river_yi, river_zi, river_id = self.topo.river_coord
            for riv in range(nriv):
                indriv = np.where(river_id == riv)
                river_x = river_xi[indriv]
                river_y = river_yi[indriv]
                Q = self.src.par['FF']['Q_m3/s'][riv]
                river_h = Q / (2 * (self.grid.w * 1e3)**2)
                for i in range(len(river_x)):
                    indx0 = np.where(self.grid.x > river_x[i] - 1e-6)[0]
                    y0 = self.grid.y[self.grid.y > river_y[i] - 1e-6][0]
                    indy0 = np.where(self.grid.y == y0)[0]
                    self.S[indx0[0],indy0] = -1
                    self.S[indx0[0],indy0-1] = -1
                    self.hW[indx0[0],indy0] = river_h                      # fill river channel
                    self.hW[indx0[0],indy0-1] = river_h                    # fill river channel


def calc_coord_river_dampedsine(grid, par, z = ''):
    '''
    Calculate the (x, y, z) coordinates of river channels defined by damped sine waves.

    Parameters
    ----------
    grid : RasterGrid
        Raster grid object containing `x` and `y` coordinates of the spatial domain.
    par : dict
        Dictionary containing river parameters. Keys include:
        - riv_y0 : list or array
            Reference y-coordinate of each river source.
        - riv_A_km : list or array
            Amplitude of the damped sine wave (km).
        - riv_lbd : list or array
            Exponential decay coefficient of the wave.
        - riv_ome : list or array
            Angular frequency of the sine wave.
    z : numpy.ndarray or str, optional
        Elevation array of shape (nx, ny). If provided, only points with z >= 0 are included.
        Default is empty string, which treats all points as land (z = 0).

    Returns
    -------
    river_xi : numpy.ndarray
        X-coordinates of river points.
    river_yi : numpy.ndarray
        Y-coordinates of river points.
    river_zi : numpy.ndarray
        Z-coordinates (elevation) of river points.
    river_id : numpy.ndarray
        Integer array indicating the river index for each point.
    '''
    nriv = len(par['riv_y0'])
    river_xi = np.array([])
    river_id = np.array([])
    river_yi = np.array([])
    river_zi = np.array([])
    for riv in range(nriv):
        expdecay = par['riv_A_km'][riv] * np.exp(-par['riv_lbd'][riv] * grid.x)
        yrv_0 = expdecay * np.cos(par['riv_ome'][riv] * grid.x) + par['riv_y0'][riv]
        indy = np.where(grid.y > par['riv_y0'][riv] - 1e-6)[0][0]
        if len(z) != 0:
            zrv_0 = z[:,indy]
            indland = np.where(zrv_0 >= 0)
        else:
            zrv_0 = np.zeros(grid.nx)
            indland = np.arange(grid.nx)
        river_xi = np.append(river_xi, grid.x[indland])
        river_yi = np.append(river_yi, yrv_0[indland])
        river_zi = np.append(river_zi, zrv_0[indland])
        river_id = np.append(river_id, np.repeat(riv, grid.nx)[indland])
    return river_xi, river_yi, river_zi, river_id



####################################
# TECHNOLOGICAL ENVIRONMENT LAYERS #
####################################

## ROAD NETWORK ##
class EnvObj_roadNetwork():
    '''
    Generate a road network on a raster grid using a cellular automaton (CA) approach.
    Based on the approach developed by Koenig & Bauriedel (2009).

    Parameters
    ----------
    topo : EnvLayer_topo
        Environmental topography layer object containing elevation `z` and slope.
    land : EnvLayer_natLand
        Natural land classification layer, indicating vegetation, water, and land types.
    par : dict
        Dictionary of parameters controlling road network generation. Key entries include:
        - city_seed : tuple(float, float)
            Coordinates of the initial city node (x, y).
        - road_Rmax : float
            Maximum connection distance in units of grid cell width.
        - road_maxslope : float
            Maximum slope (degrees) allowed for road construction.

    Attributes
    ----------
    topo : EnvLayer_topo
        Copy of the input topography layer.
    land : EnvLayer_natLand
        Copy of the input land layer.
    par : dict
        Copy of the input parameter dictionary.
    grid : RasterGrid
        Raster grid associated with the topography layer.
    net : networkx.Graph
        Graph object storing nodes and edges of the road network.
    Rmax : float
        Maximum Euclidean distance for road connections.
    mask : numpy.ndarray
        Boolean array marking unbuildable locations (e.g., water, steep slopes, buffer areas).
    S : numpy.ndarray
        Status array of each grid cell: 0 = empty, 1 = node, 2 = node neighbor, 3 = available for node.
    id : numpy.ndarray
        Grid cell IDs for nodes (-1 for empty).
    eps : numpy.ndarray
        Random number array for stochastic CA processes, masked for invalid locations.
    nodeID : int
        Current maximum node ID in the network.

    References
    ----------
    Koenig R, Bauriedel C (2009), Generating settlement structures: a method for urban planning and analysis supported by cellular automata. 
    Environment and Planning B: Planning and Design, 36, 602-624
    '''
    def __init__(self, topo, land, par):
        self.topo = copy.copy(topo)
        self.land = copy.copy(land)
        self.par = par
        self.net = netx.Graph()
        self.net.add_node(0, pos = self.par['city_seed'])
        self.grid = self.topo.grid
        self.Rmax = self.grid.w * self.par['road_Rmax']
        self.mask = np.zeros((self.grid.nx, self.grid.ny), dtype = bool)
        self.S = np.zeros((self.grid.nx, self.grid.ny))     # 0: empty, 1:node, 2:node neighbor, 3:available for node
        self.id = np.full((self.grid.nx, self.grid.ny), -1, dtype = int)
        self.eps = np.random.random(self.grid.nx * self.grid.ny).reshape(self.grid.nx, self.grid.ny)
        self.nodeID = 0
        
        self.mask[self.land.S == -1] = 1
        self.eps[self.mask] = 0
        self.eps[self.topo.slope > self.par['road_maxslope']] = 0
        self.eps[np.logical_or(self.grid.x < self.grid.xmin+self.grid.xbuffer,
                                self.grid.x > self.grid.xmax-self.grid.xbuffer),:] = 0
        self.eps[:,np.logical_or(self.grid.y < self.grid.ymin+self.grid.ybuffer,
                                  self.grid.y > self.grid.ymax-self.grid.ybuffer)] = 0
        
        indxC = np.where(self.grid.x == self.par['city_seed'][0])[0][0]
        indyC = np.where(self.grid.y == self.par['city_seed'][1])[0][0]
        self.S[indxC, indyC] = 1
        self.id[indxC, indyC] = 0
        i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(indxC, indyC, self.S.shape, 1)
        self.S[i_neighbor, j_neighbor] = 2

    def __iter__(self):
        return self
    
    def __next__(self):
#        rng = np.random.RandomState(self.par['rdm_seed'])
        i2, j2 = np.where(self.S == 2)
        for k in range(len(i2)):
            i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i2[k], j2[k], self.S.shape, 1)
            S_neighbor = self.S[i_neighbor, j_neighbor]
            ind3 = np.where(S_neighbor == 0)[0]
            self.S[i_neighbor[ind3], j_neighbor[ind3]] = 3
        i3, j3 = np.where(self.S == 3)
        i_node, j_node = np.where(np.logical_and(self.eps == np.max(self.eps[i3, j3]), self.S == 3))
        #new node
        self.nodeID += 1
        self.net.add_node(self.nodeID, pos = (self.grid.x[i_node[0]], self.grid.y[j_node[0]]))
        self.S[i_node, j_node] = 1
        self.id[i_node, j_node] = self.nodeID
        i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_node[0], j_node[0], self.S.shape, 1)
        S_neighbor = self.S[i_neighbor, j_neighbor]
        ind3 = np.where(S_neighbor == 0)[0]
        self.S[i_neighbor, j_neighbor] = 2
        #new edge
        if self.nodeID == 0:
            self.net.add_edge(0, self.nodeID)    
        else:
            # find nodes within Rmax
            i1, j1 = np.where(self.S == 1)
            d2nodes = np.sqrt((self.grid.x[i1] - self.grid.x[i_node])**2 + \
                              (self.grid.y[j1] - self.grid.y[j_node])**2)
            ind2test = np.where(np.logical_and(d2nodes > 1e-6, d2nodes < self.par['road_Rmax']))[0]
            list_nodes = self.id[self.S == 1][ind2test]
            ntest = len(ind2test)
            Lpath = np.zeros(ntest)
            for k in range(ntest):
                testNet = self.net
                testNet.add_edge(list_nodes[k], self.nodeID)
                # get shortest path 
                sp = netx.astar_path(testNet, source = 0, target = self.nodeID)
                Lpath[k] = len(sp)
            # choose path longer than X if possible
            indX = np.where(Lpath >= self.par['road_X'])[0]
            if len(indX) != 0:
                indL = np.where(Lpath == np.min(Lpath[indX]))[0]
            else:
                indL = np.where(Lpath == np.max(Lpath))[0]
            self.net.add_edge(list_nodes[indL[0]], self.nodeID)
            


## URBAN LAND ##
class EnvLayer_urbLand:
    '''
    Generate an urban land use environmental layer.

    This model combines:
    - The SLEUTH city growth cellular automaton (CA), based on Clarke et al. (1997); Candau (2002)
    - A road network growth CA, based on Koenig & Bauriedel (2009)
    - Land use state transformation methods, based on White et al. (1997)

    Parameters
    ----------
    natLand : EnvLayer_natLand
        Natural land layer providing initial land cover, grid, and topography.
    par : dict
        Dictionary of parameters controlling urban growth and SLEUTH CA behavior.
        Keys include:
        - city_yr0 : int, initial year of the city
        - city_seed : tuple(float, float), coordinates of the initial city center
        - SLEUTH_maxslope : float, maximum slope allowed for urban expansion
        - SLEUTH_disp : float, dispersion parameter
        - SLEUTH_roadg : float, road gravity parameter
        - lores_f : int, downscaling factor for grids used in road CA

    Attributes
    ----------
    ID : str
        Layer identifier, here 'urbLand'.
    grid : RasterGrid
        Spatial mesh of the digital template.
    topo : EnvLayer_topo
        Topography layer used for slope calculations and urban constraints.
    par : dict
        Parameters controlling urban growth and CA rules (same as input `par`).
    S : ndarray
        Land use classification grid.
        -1: water
         0: grassland
         1: forest
         2: occupancy - residential
         3: occupancy - industrial
         4: occupancy - commercial
         5: crops - wheat
         6: crops - maize
    year : int
        Current simulation year.
    urban_yes : ndarray
        Boolean mask indicating which forest cells are eligible for urbanization.
    disp_val : int
        Dispersion value for SLEUTH CA.
    max_roadsearch : int
        Maximum search radius for road network growth.
    roadNet : EnvObj_roadNetwork
        Road network sublayer initialized on a coarsened grid.
    built : ndarray
        Boolean/int grid indicating whether a cell has built structures (0: no, 1: yes).
    roads : ndarray
        Grid indicating presence of roads (0: none, 1: road).
    built_type : ndarray
        Grid indicating type of built-up area:
        0: commercial, 1: industry, 2: residential, 3: water, etc.
    built_yr : ndarray
        Grid storing the year each cell was built.

    References
    ----------
    Candau JT (2002), Temporal calibration sensitivity of the SLEUTH urban growth model. Master Thesis, University of California Santa Barbara, 130 pp.
    Clarke KC, Hoppen S, Gaydos L (1997), A self-modifying cellular automaton model of historical urbanization in the San Francisco Bay area.
    Environment and Planning B: Planning and Design, 24, 247-261. 
    Koenig R, Bauriedel C (2009), Generating settlement structures: a method for urban planning and analysis supported by cellular automata. 
    Environment and Planning B: Planning and Design, 36, 602-624. 
    White R, Engelen G, Uljee I (1997), The use of constrained cellular automata for high-resolution modelling of urban land-use dynamics. 
    Environment and Planning B: Planning and Design, 24, 323-343. 
    '''
    def __init__(self, natLand, atmo, par):
        self.ID = 'urbLand'
        self.natLand = copy.deepcopy(natLand)
        self.grid = self.natLand.grid
        self.topo = self.natLand.topo
        self.soil = self.natLand.soil
        self.par = par
        self._u_bldg = np.random.default_rng(self.par['rdm_seed']).random((self.grid.nx, self.grid.ny))   # fixed per-cell draw
        np.random.seed(self.par['rdm_seed'])
        if self.par['crops']:
            self.atmo =  copy.deepcopy(atmo)
        # class: -1 = water mask, 0 = grassland, 1 = forest + built: 2 = residential, 3 = industrial, 4 = commercial + crop: 5 = wheat, 6 = maize
        self.S = self.natLand.S
        self.year = self.par['city_yr0']
        # SLEUTH parameters
        self.urban_yes = np.logical_and(self.S == 1, self.topo.slope < self.par['SLEUTH_maxslope'])
        self.disp_val = int((self.par['SLEUTH_disp'] * .005) * np.sqrt(self.grid.nx**2 + self.grid.ny**2))
        roadg_val = int(self.par['SLEUTH_roadg'] / 100 * (self.grid.nx + self.grid.ny) / 16)
        self.max_roadsearch = 4 * roadg_val * (1 + roadg_val)
        # init road network
        topo_low = copy.copy(self.topo)
        topo_low.grid = downscale_RasterGrid(self.grid, self.par['lores_f'], appl = 'pooling')
        topo_low.z = GenMR_utils.pooling(self.topo.z, self.par['lores_f'], method = 'mean')
        natLand_low = copy.copy(natLand)
        natLand_low.grid = downscale_RasterGrid(self.grid, self.par['lores_f'], appl = 'pooling')
        natLand_low.S = GenMR_utils.pooling(natLand.S, self.par['lores_f'], method = 'min')
        self.roadNet = EnvObj_roadNetwork(topo_low, natLand_low, self.par)
        # init sublayers
        self.built = np.zeros((self.grid.nx,self.grid.ny), dtype = int)         # 0: not built, 1: built
        self.roads = np.zeros((self.grid.nx,self.grid.ny), dtype = int)         # 0: no road, 1: road
        self.built_type = np.full((self.grid.nx,self.grid.ny), -1, dtype = int) # 0: commercial, 1: industry, 2: residential
        self.built_type[natLand.S == -1] = 3                                    # 3: water (+4: roads)
        self.built[np.where(self.grid.x > self.par['city_seed'][0]-1e-6)[0][0], 
                   np.where(self.grid.y > self.par['city_seed'][1]-1e-6)[0][0]] = 1
        self.built_yr = np.full((self.grid.nx,self.grid.ny), np.nan)
        self.built_yr[self.built == 1] = self.year
        self.bldg_Nstories = np.full((self.grid.nx, self.grid.ny), np.nan)

    def generate(self):
        # generate city with intertwinned road network
        self.run()
        self.bldg_Nstories = self.assign_bldg_Nstories()

        # add crops
        if self.par['crops']:
            mask_slope = self.topo.slope < self.par['crop_slope_max']
            mask_z = self.topo.z < self.par['crop_z_max']
            mask_h = self.soil.h >= self.par['crop_h_min']
            mask_forest = self.S == 1
            mask_coast = self.topo.d2coastline > self.par['crop_dcoast_min']
            mask_crop = mask_slope & mask_z & mask_h & mask_forest & mask_coast
            mask_crop_int = mask_crop.astype(int)

            T_index_wheat = self.crop_T_suitability(self.atmo.T, 'wheat') * mask_crop_int
            T_index_maize = self.crop_T_suitability(self.atmo.T, 'maize') * mask_crop_int

            S_crop = np.where(T_index_wheat > T_index_maize, 5, 6)                               # wheat, maize classes
            S_crop[np.maximum(T_index_wheat,T_index_maize) <= self.par['crop_Tindex_min']] = 1   # forest class
            self.S[mask_crop] = S_crop[mask_crop]

    def __iter__(self):
        return self

    def __next__(self):
        self.year += 1
        built_new = np.zeros((self.grid.nx,self.grid.ny))
        slope = self.topo.slope
        # spontaneous growth
        for k in range(self.disp_val):
            nroad_px = np.sum(self.roads == 1)
            if nroad_px != 0:
                i_road, j_road = np.where(self.roads == 1)
                rdm = np.random.choice(np.arange(nroad_px))
                i_rdm, j_rdm = [i_road[rdm], j_road[rdm]]
                if self.urban_yes[i_rdm,j_rdm] and np.random.random(1) < \
                        self.calc_Pr_urbanise(slope[i_rdm,j_rdm], self.par) \
                        and i_rdm > 1 and i_rdm < self.grid.nx-2 and j_rdm > 1 and j_rdm < self.grid.ny-2:
                    self.built[i_rdm,j_rdm] = 1                          # step (i)
                    # new spreading center growth
                    if np.random.random(1) < self.par['SLEUTH_breed'] / 100:
                        i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_rdm, j_rdm, self.built.shape, 1)
                        urban_yes_neighbor = self.urban_yes[i_neighbor, j_neighbor]
                        built_neighbor = self.built[i_neighbor, j_neighbor]
                        slope_neighbor = slope[i_neighbor, j_neighbor]
                        indbuild = np.logical_and(urban_yes_neighbor, built_neighbor != 1)
                        nbuild = np.sum(indbuild)
                        if nbuild > 0:
                            for l in range(np.min([nbuild, 2])):
                                indnew = np.random.choice(np.where(indbuild)[0], 1)[0]
                                if np.random.random(1) < self.calc_Pr_urbanise(slope_neighbor[indnew], self.par):
                                    i_new = i_neighbor[indnew]
                                    j_new = j_neighbor[indnew]
                                    self.built[i_new,j_new] = 1          # step (ii)
                                    built_new[i_new,j_new] = 1
        # edge growth
        i_built, j_built = np.where(self.built == 1)
        nbuilt = len(i_built)
        for k in range(nbuilt):
            if self.urban_yes[i_built[k], j_built[k]] and np.random.random(1) < self.par['SLEUTH_spread'] / 100 \
                    and i_built[k] > 1 and i_built[k] < self.grid.nx - 2 \
                    and j_built[k] > 1 and j_built[k] < self.grid.ny - 2:
                i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_built[k], j_built[k], self.built.shape, 1)
                built_neighbor = self.built[i_neighbor, j_neighbor]
                slope_neighbor = slope[i_neighbor, j_neighbor]
                indempty = np.where(built_neighbor == 0)[0]
                nempty = len(indempty)
                if nempty > 0:
                    n_builtneighbors = np.array([np.sum(self.built[ \
                                        GenMR_utils.get_neighborhood_ind(i_neighbor[indempty][l], \
                                        j_neighbor[indempty][l], self.built.shape, 1)]) for l in range(nempty)])

                    valid_cell = np.where(n_builtneighbors > 1)[0]
                    for l in range(np.min([len(valid_cell), 2])):
                        indnew = np.random.choice(valid_cell, 1)[0]
                        if np.random.random(1) < self.calc_Pr_urbanise(slope_neighbor[indempty][indnew], self.par):
                            self.built[i_neighbor[indempty][indnew], j_neighbor[indempty][indnew]] = 1  # step (iii)
                            built_new[i_neighbor[indempty][indnew], j_neighbor[indempty][indnew]] = 1
        # Insert road network growth within SLEUTH    
        for rr in range(self.par['road_growth']):
               next(self.roadNet)
        # transfer road network to SLEUTH grid
        node_x, node_y, edge_x, edge_y = GenMR_utils.get_net_coord(self.roadNet.net)
        nedge = int(len(edge_x)/3)
        for i in range(nedge):
            k = i*3
            if edge_x[k+1] - edge_x[k] < 0:
                graph_road_x = np.arange(edge_x[k+1], edge_x[k], self.grid.w / 10)
                graph_road_y = edge_y[k] + (graph_road_x - edge_x[k]) * \
                                (edge_y[k+1] - edge_y[k]) / (edge_x[k+1] - edge_x[k])
            if edge_x[k+1] - edge_x[k] == 0:
                graph_road_x = np.repeat(edge_x[k+1], 200)
                graph_road_y = np.linspace(edge_y[k], edge_y[k+1], 200)
            if edge_x[k+1] - edge_x[k] > 0:
                graph_road_x = np.arange(edge_x[k], edge_x[k+1], self.grid.w / 10)
                graph_road_y = edge_y[k] + (graph_road_x - edge_x[k]) * \
                                (edge_y[k+1] - edge_y[k]) / (edge_x[k+1] - edge_x[k])
            for l in range(len(graph_road_x)):
                ix = np.where(self.grid.x > graph_road_x[l]-1e-6)[0]
                iy = np.where(self.grid.y > graph_road_y[l]-1e-6)[0]
                self.roads[ix[0],iy[0]] = 1
            if i == 0:
                road_coords = np.array([graph_road_x, graph_road_y, np.repeat(i, len(graph_road_x))])
            else:
                road_coords = np.append(road_coords, [graph_road_x, graph_road_y, \
                                                      np.repeat(i, len(graph_road_x))], axis=1)
        self.built_type[self.roads == 1] = 4
        # road-influenced growth
        i_newbuilt, j_newbuilt = np.where(built_new == 1)
        n_newbuilt = len(i_newbuilt)
        kk = 0
        for k in range(n_newbuilt):
            loc_rdm = np.random.choice(np.arange(n_newbuilt), 1)[0]
            d2road = np.sqrt((road_coords[0,:] - self.grid.x[i_newbuilt][loc_rdm])**2 + \
                             (road_coords[1,:] - self.grid.y[j_newbuilt][loc_rdm])**2)
            mind2road = np.min(d2road)
            if mind2road <= self.max_roadsearch * self.grid.w and kk < self.par['SLEUTH_breed']:
                kk += 1
                loc_roadpixel = np.where(d2road == mind2road)[0][0]
                loc_roadrdm = loc_roadpixel + np.random.choice([-1,1],1)[0] * \
                                    int(np.random.random(1)* self.par['SLEUTH_disp'] * 200)
                if loc_roadrdm < 0:
                    loc_roadrdm = 0
                if loc_roadrdm >= len(road_coords[0,:]):
                    loc_roadrdm = len(road_coords[0,:])-1
                x_road = road_coords[0,loc_roadrdm]
                y_road = road_coords[1,loc_roadrdm]
                i_road = np.where(self.grid.x > x_road-1e-6)[0][0]
                j_road = np.where(self.grid.y > y_road-1e-6)[0][0]
                i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_road, j_road, self.built.shape, 1)
                built_neighbor = self.built[i_neighbor, j_neighbor]
                slope_neighbor = slope[i_neighbor, j_neighbor]
                indempty = np.where(built_neighbor == 0)[0]
                nempty = len(indempty)
                if nempty > 0:
                    indnew = np.random.choice(indempty, 1)[0]
                    if np.random.random(1) < self.calc_Pr_urbanise(slope_neighbor[indnew], self.par):
                        self.built[i_neighbor[indnew], j_neighbor[indnew]] = 1    # step (iv)
                        i_neighbor2, j_neighbor2 = GenMR_utils.get_neighborhood_ind(i_neighbor[indnew], \
                                                                        j_neighbor[indnew], self.built.shape, 1)
                        built_neighbor = self.built[i_neighbor2, j_neighbor2]
                        slope_neighbor = slope[i_neighbor2, j_neighbor2]
                        indempty = np.where(built_neighbor == 0)[0]
                        nempty = len(indempty)
                        if nempty >= 2:
                            indnew = np.random.choice(indempty, 2)
                            self.built[i_neighbor2[indnew], j_neighbor2[indnew]] = 1    # step (iv)
        # remove what grew into the mask
        self.built[~self.urban_yes] = 0
        # urban use
        self.built_type = self.get_S_urban(self.built, self.built_type)
        # update final built type: change road to C,I or H
        m_kd = self.transform_landUse()
        indroad = np.where(np.logical_and(self.built == 1, self.built_type == 4))[0]
        nroad = len(indroad)
        #state0_rdm = np.random.choice([0,1,1,1,1,2,2,2,2,2,2,2], nroad)
        state0_rdm = np.repeat(2, nroad)
        newstate_road = np.zeros(nroad, dtype = int)
        newstate_road[:] = -1
        for k in range(nroad):
            i_road, j_road = np.where(np.logical_and(self.built == 1, self.built_type == 4))
            i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_road[k], j_road[k], \
                                                                      self.built.shape, 6, 'White_etal1997')
            neighbor_k = self.built_type[i_neighbor, j_neighbor]
            neighbor_d = self.get_d4mkd(i_road[k], j_road[k], i_neighbor, j_neighbor)
            newstate_road[k] = self.get_state_built(state0_rdm[k], neighbor_k, neighbor_d, m_kd)
        self.built_type[np.logical_and(self.built == 1, self.built_type == 4)] = newstate_road
        # land use state
        self.S[self.built_type == 2] = 2  # housing
        self.S[self.built_type == 1] = 3  # industry
        self.S[self.built_type == 0] = 4  # commercial
        # built attributes
        self.built_yr[np.logical_and(self.S >= 2, np.isnan(self.built_yr))] = self.year

    def run(self):
        for _ in tqdm(range(self.par['city_yrs'])):
            next(self)
        return self


    @property
    def roadNet_coord(self):
        '''
        Return the coordinates of the road network nodes and edges for plotting.

        Returns
        -------
        node_x : list of float
            X-coordinates of all road network nodes.
        node_y : list of float
            Y-coordinates of all road network nodes.
        edge_x : list of float
            X-coordinates of edges, formatted for plotting line segments 
            as [x0, x1, None, x0, x1, None, ...].
        edge_y : list of float
            Y-coordinates of edges, formatted similarly to `edge_x`.
        '''
        node_x, node_y, edge_x, edge_y = GenMR_utils.get_net_coord(self.roadNet.net)
        return node_x, node_y, edge_x, edge_y
    
    @property
    def bldg_type(self):
        '''
        Assign building construction types based on urban land class and probability rules.

        Returns
        -------
        val : ndarray(dtype=object, shape=(nx, ny))
            Array storing building types for each grid cell:
            - 'M' : masonry (residential)
            - 'W' : wood (residential)
            - 'S' : steel (industrial)
            - 'RC': reinforced concrete (commercial)
            Cells not built or outside urban areas are `nan`.
        '''
        val = np.full((self.grid.nx, self.grid.ny), np.nan, dtype = object)
        val[self.S == 2] = np.where(self._u_bldg[self.S == 2] >= self.par['bldg_RES_wood2brick'], 'M', 'W')
        val[self.S == 3] = 'S'
        val[self.S == 4] = 'RC'
        return val

    @property
    def bldg_roofpitch(self):
        '''
        Assign a roof pitch type to buildings based on urban land class. Not used yet in damage assessment.

        Returns
        -------
        val : ndarray(dtype=object, shape=(nx, ny))
            Array storing roof pitch type for each grid cell:
            - 'H' : high-pitch roof (residential)
            - 'L' : low-pitch roof (industrial)
            - 'M' : medium-pitch roof (commercial)
            Cells not built or outside urban areas are `nan`.
        '''
        val = np.full((self.grid.nx, self.grid.ny), np.nan, dtype = object)
        val[self.S == 2] = 'H'
        val[self.S == 3] = 'L'
        val[self.S == 4] = 'M'
        return val

    @property
    def bldg_blockValue(self):
        '''
        Estimate the replacement/building value for each urban block according to Huizinga et al. (2017:tab.3.25)

        Returns
        -------
        val : ndarray(dtype=float, shape=(nx, ny))
            Array of building values (USD) per grid cell based on:
            - Residential (S==2)
            - Industrial (S==3)
            - Commercial (S==4)
            Computed as: c1 * (GDP_percapita_USD)**c2 * (cell_area_m2)
            Cells not built or outside urban areas are `nan`.

        References
        ----------
        Huizinga J, de Moel H, Szewczyk W (2017), Global Flood Depth-Damage Functions. Methodology and the Database with Guidelines. 
        JRC Technical Reports. EUR 28552 EN.
        '''
        c1 = [24.1, 30.8, 33.6]      # tab.3.25
        c2 = [.385, .325, .357]      # tab.3.25
        val = np.full((self.grid.nx, self.grid.ny), np.nan)
        indR = self.S == 2
        indI = self.S == 3
        indC = self.S == 4
        Aratio = self._get_Aratio_map()
        val[indR] = c1[0] * self.par['GPD_percapita_EUR'] **c2[0] * (self.grid.w*1e3)**2 * self.bldg_Nstories[indR] * Aratio[indR]
        val[indI] = c1[1] * self.par['GPD_percapita_EUR'] **c2[1] * (self.grid.w*1e3)**2 * self.bldg_Nstories[indI] * Aratio[indI]
        val[indC] = c1[2] * self.par['GPD_percapita_EUR'] **c2[2] * (self.grid.w*1e3)**2 * self.bldg_Nstories[indC] * Aratio[indC]
        return val


    @cached_property
    def industrialZones(self):
        '''
        Cached version of industrial zones.
        '''
        return self._get_economicZones('industrial')

    @cached_property
    def commercialZones(self):
        '''
        Cached version of commercial zones.
        '''
        return self._get_economicZones('commercial')

    def assign_bldg_Nstories(self):
        '''
        Assign number of building stories based on land-use class
        and construction period using fully land-use–specific
        (vector length 3) parameters.

        Parameter order:
        0 → Residential (S=2)
        1 → Industrial  (S=3)
        2 → Commercial  (S=4)
        '''
        stories = np.full((self.grid.nx, self.grid.ny), np.nan)

        # Map land-use code → parameter index
        lu_map = {2: 0, 3: 1, 4: 2}
        mask = np.isin(self.S, list(lu_map.keys()))
        ii, jj = np.where(mask)
        for i, j in zip(ii, jj):
            lu = self.S[i, j]
            idx = lu_map[lu]
            yr = self.built_yr[i, j]
            if yr < self.par['ResIndCom_yr_lowrise_end'][idx]:
                stories[i, j] = np.random.randint(1, self.par['ResIndCom_lowrise_max'][idx] + 1)
            else:
                if np.random.random() < self.par['ResIndCom_mix_pr_high'][idx]:
                    stories[i, j] = np.random.randint(
                        self.par['ResIndCom_lowrise_max'][idx] + 1,
                        self.par['ResIndCom_highrise_max'][idx] + 1
                    )
                else:
                    stories[i, j] = np.random.randint(1, self.par['ResIndCom_lowrise_max'][idx] + 1)
        return stories.astype(int)

#    @property
#    def infiltration(self):
#        # to add - function of built, forest, grassland -> to be used in FF model
#        return None


    ## city extension functions ##
    def calc_Pr_urbanise(self, slope, par):
        '''
        Calculate the probability of urbanisation based on local slope using the SLEUTH model.

        Parameters
        ----------
        slope : float or ndarray
            Local slope [degrees] at a grid cell or array of slopes.
        par : dict
            Dictionary of SLEUTH parameters:
            - 'SLEUTH_maxslope' : float
                Maximum slope that can be urbanized [degrees].
            - 'SLEUTH_slope' : float
                Slope influence coefficient [%].

        Returns
        -------
        pr : float or ndarray
            Probability of urbanisation for the given slope(s), in the range [0, 1].
            Returns 0 if slope exceeds 'SLEUTH_maxslope'.
        '''
        expo = par['SLEUTH_slope'] /100 /2.
        if slope >= par['SLEUTH_maxslope']:
            pr = 0
        else:
            pr = ((par['SLEUTH_maxslope'] - np.round(slope)) / par['SLEUTH_maxslope'])**expo
        return pr
    
    def transform_landUse(self):
        '''
        Return the land-use transition potential matrix from White et al. (1997).

        This function constructs the **mₖd matrix**, which encodes the potentials
        for converting existing land-use classes into new urban land-use types
        (Commercial, Industrial, Housing) as a function of distance classes.

        The formulation follows White et al. (1997), where each entry
        ``m_kd[k, current_state, d]`` represents the potential for land of type
        ``current_state`` to transform into target class ``k`` at distance index ``d``.

        Notes
        -----
        - Number of target land-use classes: ``nk = 5``  
        (`0 = C`, `1 = I`, `2 = H`, `3 = W`, `4 = R`)
        - Number of distance classes: ``nd = 18``  
        - Only the 3 *urbanising* target classes have potentials:
        ``k = 0 → Commercial``, ``k = 1 → Industrial``, ``k = 2 → Housing``.

        Returns
        -------
        m_kd : ndarray, shape (3, 5, 18)
            Transition potential matrix where:
            - Axis 0 → target land-use class (C, I, H)
            - Axis 1 → current land-use class
            - Axis 2 → distance classes (0-17)

            Values are integers representing conversion strengths, with
            positive values indicating attraction and negative values indicating
            repulsion for conversion.

        References
        ----------
        White R, Engelen G, Uljee I (1997), The use of constrained cellular automata for high-resolution modelling of urban land-use dynamics. 
        Environment and Planning B: Planning and Design, 24, 323-343. 
        '''
        nk = 5       # state 0=C, 1=I, 2=H, 3=W, 4=R
        nd = 18      # distances
        m_kd = np.zeros(shape=(3,nk,nd)) # potential to transform to Commercial, Industry, Housing
        m_kd[0,0,:] = [98,98,98,98,38,19,-20,-21,-21,-20,-20,-21,-21,-21,-21,-20,-20,-20]
        m_kd[0,2,:] = [12,8,7,5,5,4,4,3,2,3,2,2,3,2,3,2,3,2]
        m_kd[0,4,0:2] = [98,97]
        m_kd[1,1,:] = [98,97,98,41,15,5,6,5,5,6,7,3,4,0,0,0,0,0]
        m_kd[1,2,:] = [0,0,1,1,2,2,3,4,5,6,7,7,7,7,7,6,6,5]
        m_kd[1,3,0:7] = [56,50,43,35,24,15,6]
        m_kd[2,0,:] = [-20,0,22,21,18,18,16,15,14,13,11,10,8,7,7,5,5,5]
        m_kd[2,1,:] = [-31,-27,-21,-8,-1,3,4,6,6,6,5,6,6,6,6,6,6,6]
        m_kd[2,2,:] = [34,27,23,21,15,14,11,10,9,7,7,6,4,3,4,3,4,3]
        m_kd[2,3,0:3] = [43,23,8]
        m_kd[2,4,:] = [-5,-1,3,3,4,4,4,4,4,3,4,3,3,3,3,3,3,4]
        return m_kd

    def get_d4mkd(self, ic, jc, i_test, j_test):
        '''
        Return the distance-class indices for a set of test coordinates.

        This computes distance classes used in the White et al. (1997) land-use
        transition potentials. Each `(i_test[k], j_test[k])` pair is assigned to one
        of 18 discrete distance bins based on its Euclidean distance from the
        reference cell `(ic, jc)`.

        Parameters
        ----------
        ic, jc : int
            Indices of the reference grid cell.
        i_test, j_test : array_like
            Arrays of test cell indices for which distance classes will be computed.
            Must be equal-length and indexable.

        Returns
        -------
        neighbor_d : ndarray of int
            Flattened array of distance-class indices in the range `[0, 17]`.  
            For each test coordinate, the returned value is the index of the
            corresponding distance bin.
        '''
        r = np.sqrt((i_test-ic)**2 + (j_test-jc)**2)
        d = [1, np.sqrt(2), 2, np.sqrt(5), np.sqrt(8), 3, np.sqrt(10), np.sqrt(13), 4, np.sqrt(17), \
             np.sqrt(18), np.sqrt(20), 5, np.sqrt(26), np.sqrt(29), np.sqrt(32), np.sqrt(34), 6]
        neighbor_d = np.concatenate([np.where(d == r[i])[0] for i in range(112)]).ravel()
        return neighbor_d

    def get_state_built(self, state0, neighbor_k, neighbor_d, m_kd):
        '''
        Determine the new built-type state based on transition potentials.

        Computes the Commercial/Industrial/Housing (C/I/H) transition potentials
        following White et al. (1997), using:
        - neighbor land-use classes ``neighbor_k``
        - distance classes ``neighbor_d``
        - the transition matrix ``m_kd`` (shape: 3 x 5 x 18)

        Parameters
        ----------
        state0 : int
            Current land-use state of the cell (0=C, 1=I, 2=H, 3=W, 4=R).
        neighbor_k : ndarray of int
            Land-use types of neighbors. ``-1`` marks invalid neighbors.
        neighbor_d : ndarray of int
            Distance-class indices of the neighbors (0-17).
        m_kd : ndarray
            Transition potential matrix of shape (3, 5, 18), as returned by
            :meth:`transform_landUse`.

        Returns
        -------
        new_state : int
            The selected new state among:
            - 0 → Commercial
            - 1 → Industrial
            - 2 → Housing

            If no valid neighbors exist, the function returns ``state0``.
        '''
        alpha = 1.5
        v = 1 + (-np.log(np.random.random(3)))**alpha
        H = np.identity(3)
        indnoNaN = np.where(neighbor_k != -1)[0]
        if len(indnoNaN) != 0:
            prC = v[0] * (1 + np.sum(m_kd[0, neighbor_k[indnoNaN], neighbor_d[indnoNaN]])) + H[state0,0]*4000
            prI = v[1] * (1 + np.sum(m_kd[1, neighbor_k[indnoNaN], neighbor_d[indnoNaN]])) + H[state0,1]*2000  #3000
            prH = v[2] * (1 + np.sum(m_kd[2, neighbor_k[indnoNaN], neighbor_d[indnoNaN]])) + H[state0,2]*4000
            pr = [prC, prI, prH]
            new_state = np.where(pr == np.max(pr))[0]
        else:
            new_state = state0
        return new_state

    def get_S_urban(self, built, built_type):
        '''
        Classify built land-use states using the White et al. (1997) land-use
        transition model.

        Parameters
        ----------
        built : ndarray of shape (nx, ny)
            Binary grid where 1 indicates a built cell and 0 indicates
            non-built.
        built_type : ndarray of shape (nx, ny)
            Integer grid encoding the preliminary building type:
            -1 : unclassified
             0 : commercial
             1 : industry
             2 : housing
             3 : water
             4 : road

        Returns
        -------
        built_type : ndarray of shape (nx, ny)
            Updated building type grid following land-use transitions from
            White et al. (1997).
        '''
        m_kd = self.transform_landUse()
        i_built, j_built = np.where(built == 1)
        indinit = np.where(built_type[i_built, j_built] == -1)[0]
    #    built_type[i_built[indinit], j_built[indinit]] = np.random.choice([0,1,1,1,1,2,2,2,2,2,2,2], len(indinit))
        built_type[i_built[indinit], j_built[indinit]] = np.repeat(2, len(indinit))
        # all built environment follows White et al. 1997 distribution 
        for k in range(len(i_built)):
            i_neighbor, j_neighbor = GenMR_utils.get_neighborhood_ind(i_built[k], j_built[k], built.shape, \
                                                                      6, 'White_etal1997')
            neighbor_k = built_type[i_neighbor, j_neighbor]
            neighbor_d = self.get_d4mkd(i_built[k], j_built[k], i_neighbor, j_neighbor)
            state0 = built_type[i_built[k], j_built[k]]
            if state0 < 4:   # water (3) state fixed - roads (4) too in loop
                built_type[i_built[k], j_built[k]] = self.get_state_built(state0, neighbor_k, neighbor_d, m_kd)
        return built_type


    def _get_Aratio_map(self):
        '''
        Compute stepwise built-area ratio based on construction year.
        '''
        nx, ny = self.grid.nx, self.grid.ny
        
        t0 = self.par['city_yr0']
        tmax = t0 + self.par['city_yrs']
        
        rmax = np.array(self.par['ResIndCom_Aratio_max'])
        alpha = self.par['ResIndCom_Aratio_alpha']
        resol = self.par['ResIndCom_Aratio_resol']
        
        rmin = alpha * rmax
        n_steps = int(np.ceil((tmax - t0) / resol))
        # step size per class
        dr = (rmax - rmin) / n_steps
        
        Aratio_map = np.full((nx, ny), np.nan)
        tau = (self.built_yr - t0)
        step_idx = np.floor(tau / resol)
        step_idx = np.clip(step_idx, 0, n_steps)
        for lu_class, idx in zip([2,3,4], [0,1,2]):
            mask = self.S == lu_class
            if not np.any(mask):
                continue
            rb = rmax[idx] - dr[idx] * step_idx[mask]
            rb = np.maximum(rb, rmin[idx])
            Aratio_map[mask] = rb
        
        return Aratio_map


    def _get_economicZones(self, occ):
        '''
    Extract and classify economic zones (industrial or commercial) 
    from the current land-use grid.

    Areas corresponding to the selected occupancy type are grouped into 
    connected components using a von Neumann neighbourhood. Each component 
    is converted into a polygon via contour extraction, and classified 
    based on proximity to coastline and river.

    Parameters
    ----------
    occ : str
        Occupancy type to extract. Must be one of:
        - ``"industrial"``
        - ``"commercial"``

    Returns
    -------
    list of dict
        One dictionary per detected zone. Each dictionary contains:
        - ``state`` : str  
          Zone category (``"industrial"`` or ``"commercial"``).
        - ``zone_type`` : str  
          Type of zone depending on location:
          * Industrial:
              - ``"industrial harbor"``
              - ``"riverside industrial park"``
              - ``"city industrial park"``
          * Commercial:
              - ``"waterfront commercial district"``
              - ``"riverside commercial district"``
              - ``"city commercial district"``
        - ``polygon`` : shapely.geometry.Polygon  
          Zone geometry.
        - ``area`` : float  
          Polygon area.
        - ``distance_to_coast`` : float  
          Minimum distance to coastline.
        - ``distance_to_river`` : float  
          Minimum distance to river.
        - ``closed`` : bool  
          Always ``True``.
        '''
        buffer = self.grid.w * 2

        vonNeumann_struct = np.array([[0,1,0],
                                      [1,1,1],
                                      [0,1,0]], dtype=bool)

        if occ == 'industrial':
            zone_mask = (self.S == 3)
        elif occ == 'commercial':
            zone_mask = (self.S == 4)

        labeled, n_components = ndimage.label(zone_mask, structure=vonNeumann_struct)

        polygons = []
        plt.figure(figsize=(4,4))
        min_size = 10

        for comp_id in trange(1, n_components + 1, desc = f'extracting {occ} zones as polygons'):
            component_mask = labeled == comp_id
            component_mask_float = component_mask.astype(float)

            if np.sum(component_mask) > min_size:
                cs = plt.contour(self.grid.xx, self.grid.yy, component_mask_float, levels=[0.5])
                if not cs.collections:
                    continue

                paths = cs.collections[0].get_paths()
                if not paths:
                    continue
                exterior_path = max(paths, key=lambda p: len(p.vertices))
                vertices = exterior_path.vertices.copy()

                if not np.allclose(vertices[0], vertices[-1]):
                    vertices = np.vstack([vertices, vertices[0]])

                poly = Polygon(vertices)
                area = poly.area

                dist_coast = self.topo.d2coastline[component_mask].min()
                dist_river = self.topo.d2river[component_mask].min()

                if occ == 'industrial':
                    if dist_coast <= buffer:
                        zone_type = 'industrial harbor'
                    elif dist_river <= buffer:
                        zone_type = 'riverside industrial park'
                    else:
                        zone_type = 'city industrial park'
                elif occ == 'commercial':
                    if dist_coast <= buffer:
                        zone_type = 'waterfront commercial district'
                    elif dist_river <= buffer:
                        zone_type = 'riverside commercial district'
                    else:
                        zone_type = 'city commercial district'

                polygons.append({
                    "state": occ,
                    "zone_type": zone_type,
                    "polygon": Polygon(vertices),
                    "area": area,
                    "distance_to_coast": dist_coast,
                    "distance_to_river": dist_river,
                    "closed": True,
                })

        plt.close()
        return polygons



    ## define population ##
    def _get_occ_pers_m2(self, occ_ft2_pers):
        '''
        Convert square feet per person (ft²/person) to persons per square metre (persons/m²).
        '''
        ft2_to_m2 = .092903    
        occ_pers_m2 = {}
        for occ in occ_ft2_pers:
            occ_pers_m2[occ] = {
                'day': 1.0 / (occ_ft2_pers[occ]['day'] * ft2_to_m2),
                'night': 1.0 / (occ_ft2_pers[occ]['night'] * ft2_to_m2)
            }
        return occ_pers_m2

    def _compute_population(self):
        '''
        Compute day/night population per grid cell.

        Returns
        -------
        pop_day : ndarray(nx, ny)
        pop_night : ndarray(nx, ny)
        '''
        nx, ny = self.grid.nx, self.grid.ny
        Acell = (self.grid.w * 1e3) ** 2         # m2

        occ_pers_m2 = self._get_occ_pers_m2(self.par['occ_ft2_pers'])
        S_to_occ = {
            2: 'RES',  # Residential
            3: 'IND',  # Industrial
            4: 'COM'   # Commercial
        }
        pop_day = np.full((nx, ny), np.nan)
        pop_night = np.full((nx, ny), np.nan)
        Aratio = self._get_Aratio_map()
        for lu_class, occ_type in S_to_occ.items():
            mask = self.S == lu_class  # only cells of this land-use class
            if not np.any(mask):
                continue
            floor_area = Acell * Aratio[mask] * self.bldg_Nstories[mask]
            pop_day[mask] = floor_area * occ_pers_m2[occ_type]['day']
            pop_night[mask] = floor_area * occ_pers_m2[occ_type]['night']

        total_day_raw = np.nansum(pop_day)
        total_night = np.nansum(pop_night)
        scale = total_night / total_day_raw if total_day_raw > 0 else 0.
        pop_day *= scale

        return pop_day, pop_night

    @cached_property
    def pop_day(self):
        '''
        Daytime population per cell (persons).
        '''
        pop_day, _ = self._compute_population()
        return pop_day

    @cached_property
    def pop_night(self):
        '''
        Nighttime population per cell (residents, persons).
        '''
        _, pop_night = self._compute_population()
        return pop_night



    ## define crops ##
    def crop_T_suitability(self, atmoLayer_T, crop):
        '''
        Compute a temperature-based crop suitability index from monthly
        near-surface air temperature.

        Suitability is evaluated using a Gaussian response to warm-season
        temperature and a hard constraint on minimum winter temperature.
        The warmest month controls growth potential, while the coldest
        month determines thermal viability.

        Parameters
        ----------
        atmoLayer_T : ndarray
            Monthly temperature field (°C) with shape (12, nx, ny).
            January and July are assumed to represent the coldest and
            warmest months, respectively (Northern Hemisphere assumption).
        crop : {'wheat', 'maize'}
            Crop type for which temperature suitability is evaluated.

        Returns
        -------
        T_index : ndarray
            Dimensionless temperature suitability index in the range [0, 1],
            with shape (nx, ny). Values near 1 indicate optimal thermal
            conditions, while 0 indicates unsuitable temperatures.
        '''
        T_opt = {'wheat': 22., 'maize': 26.}
        #T_opt = {'wheat': 25., 'maize': 30.}
        T_min = {'wheat': 0.,  'maize': 10.}   # Paredes et al. (2025)
        T_max = {'wheat': 30., 'maize': 40.}   # Paredes et al. (2025)
        t_opt, t_min, t_max = T_opt[crop], T_min[crop], T_max[crop]
        
        T_cold = atmoLayer_T[0,:,:]   # hardcoded for northern hemisphere
        T_warm = atmoLayer_T[6,:,:]   #

        sigma_low  = (t_opt - t_min) / 3.
        sigma_high = (t_max - t_opt) / 3.
        
        T_index = np.zeros_like(T_warm, dtype = float)
        mask_lo = (T_warm <= t_opt)
        if sigma_low > 0:
            T_index[mask_lo] = np.exp(-.5 * ((T_warm[mask_lo] - t_opt) / sigma_low)**2)
        mask_hi = (T_warm > t_opt)
        if sigma_high > 0:
            T_index[mask_hi] = np.exp(-.5 * ((T_warm[mask_hi] - t_opt) / sigma_high)**2)
        T_index[T_warm < t_min] = 0.
        T_index[T_warm > t_max] = 0.
        
        mask_Tmin = (T_cold >= T_min[crop]).astype(float)
        T_index = T_index * mask_Tmin

        return T_index

    @property
    def kcal_prod(self):
        Acell = (self.grid.w * 1e3) ** 2     # m2
        kcal_prod = np.full_like(self.S, np.nan)
        wheat_mask = self.S == 5
        maize_mask = self.S == 6
        kcal_prod[wheat_mask] = self.par['crop_yield_perm2'][0] * Acell * self.par['crop_kcal_perkg'][0] * \
                                self.par['crop_edible_fraction'][0] * (1 - self.par['crop_loss_fraction'])
        kcal_prod[maize_mask] = self.par['crop_yield_perm2'][1] * Acell * self.par['crop_kcal_perkg'][1] * \
                                self.par['crop_edible_fraction'][1] * (1 - self.par['crop_loss_fraction'])
        return kcal_prod





## ENERGY SYSTEMS ##
@dataclass
class CriticalInfrastructure:
    '''
    Represents a critical infrastructure facility or asset.

    Parameters
    ----------
    name : str
        Name or identifier of the infrastructure.
    zone_type : str
        Type of industrial zone.
    area : float
        Area of the facility.
    centroid : tuple of float
        Coordinates (x, y) of the facility's centroid.
    polygon : shapely.geometry.Polygon
        Polygon representing the infrastructure footprint.
    Ex_S_kton : float
        Explosive or hazard-related characteristic, e.g., explosive stock in kilotons.
    '''
    name: str
    zone_type: str
    area: float
    centroid: tuple
    polygon: Polygon
    Ex_S_kton: float


class EnvLayer_energy:
    '''
    Energy infrastructure layer representing the spatial structure and operation of the power grid.
    It generates critical energy infrastructures (e.g., generators, substations), constructs the
    transmission and distribution network, and computes power redistribution using a DC power flow
    approximation based on externally defined demand.

    Parameters
    ----------
    urbLand : object
        Urban land-use layer providing spatial information, industrial zones,
        and topology used for infrastructure placement and routing.

    par : dict
        Dictionary of energy system parameters controlling infrastructure siting,
        grid topology, routing costs, and generation capacity.

    Attributes
    ----------
    ID : str
        Identifier of the layer ('energy').

    powergrid : tuple
        Tuple containing the network graph, node names, node coordinates,
        and initial node supply (MW).

    flows_day, flows_night : dict
        Power flows on network edges for day/night periods. Keys are edge tuples ``(i, j)``.

    theta_day, theta_night : ndarray
        Node potential (voltage angle) solutions from DC power flow.

    node_served_day, node_served_night : ndarray
        Updated node supply after redistribution of power flows (MW).

    Notes
    -----
    - The power grid includes load (L), substation (S), generator (G), and transmission (T) nodes.
    - Generation is initially distributed uniformly across load nodes.
    - Demand is provided externally (from the socio-economic environmental layer).
    - Power flows are computed using a linear DC approximation.
    - Updated node supply reflects the effective redistribution of power across the network.
    '''
    def __init__(self, urbLand, par, coords_Gs = None, coords_Ss = None):
        self.ID = 'energy'
        self.urbLand = copy.deepcopy(urbLand)
        self.grid = self.urbLand.grid
        self.topo = self.urbLand.topo
        self.industrialZones = urbLand.industrialZones
        self.par = par

        self.coords_Gs = coords_Gs   # Optional user-defined generator coordinates, generic (not necessarily dam, thermal, windfarm although same IDs kept)
        self.coords_Ss = coords_Ss

        self.load_ID = None
        self.flows_day = None
        self.flows_night = None
        self.theta_day = None
        self.theta_night = None
        self.node_demand_served_day = None
        self.node_demand_served_night = None
        self.node_served_day = None
        self.node_served_night = None

    ## Energy CI points ##
    def _CI_from_largest_harbor_zone(self, name, rank=1):
        '''
        Returns a critical infrastructure (CI) from the nth largest industrial harbor zone.
        rank=1 → largest (refinery), rank=2 → second largest (thermal plant).
        '''
        zones = self.industrialZones
        harbor_polys = [p for p in zones if p['zone_type'] == 'industrial harbor']

        if len(harbor_polys) < rank:
            print(f'No {name} defined: fewer than {rank} industrial harbor polygon(s) found.')
            return None

        sorted_zones = sorted(harbor_polys, key=lambda p: p['area'], reverse=True)
        largest = sorted_zones[rank - 1]
        poly = largest['polygon']
        centroid = (poly.centroid.x, poly.centroid.y)

        return CriticalInfrastructure(
            name = name,
            zone_type = largest['zone_type'],
            area = largest['area'],
            centroid = centroid,
            polygon = poly,
            Ex_S_kton = None,
        )

    def get_windfarm_mask(self):
        '''
        Generate a boolean mask of suitable wind farm locations based on
        topographic and land use constraints.

        Parameters
        ----------
        par : dict
            Dictionary of energy infrastructure parameters.

        Returns
        -------
        windfarm_mask : np.ndarray of bool
            Boolean array of shape ``(nx, ny)`` where ``True`` indicates a suitable wind farm cell.
        '''
        windfarm_mask = (
            (self.topo.z > self.par['windfarm_zminmax_m'][0]) &
            (self.topo.z < self.par['windfarm_zminmax_m'][1]) &
            (self.topo.slope < self.par['windfarm_maxslope_deg']) &
            (self.urbLand.S < 3) &
            (self.grid.xx < self.par['windfarm_xmax_km'])
        )
        return windfarm_mask


    @property
    def CI_hydrodam(self):
        centroid = self.par['hydrodam_coords']
        return CriticalInfrastructure(
            name = 'CI_hydrodam',
            zone_type = 'upstream river',
            area = None,
            centroid = centroid,
            polygon = None,
            Ex_S_kton = None,
        )

    @cached_property
    def CI_refinery(self):
        return self._CI_from_largest_harbor_zone('CI_refinery', rank = self.par['refinery_loc'])

    @cached_property
    def CI_thermalplant(self):
        return self._CI_from_largest_harbor_zone('CI_thermalplant', rank = self.par['thermalplant_loc'])

    @cached_property
    def CI_windfarm(self):
        '''
        '''
        windfarm_mask = self.get_windfarm_mask()
        labeled, n_features = ndimage.label(windfarm_mask)
        cluster_S = ndimage.sum(windfarm_mask, labeled, range(1, n_features+1))
        cluster_Smax = np.argmax(cluster_S) + 1
        windfarm_mask_selected = labeled == cluster_Smax
        rows, cols = np.where(windfarm_mask_selected)
        centroid_x = self.grid.x[int(rows.mean())]
        centroid_y = self.grid.y[int(cols.mean())]
        area = windfarm_mask_selected.sum() * self.grid.w ** 2

        pts_x = self.grid.x[rows]
        pts_y = self.grid.y[cols]
        poly = MultiPoint(list(zip(pts_x, pts_y))).convex_hull

        return CriticalInfrastructure(
            name = 'CI_windfarm',
            zone_type = '',
            area = area,
            centroid = (centroid_x, centroid_y),
            polygon = poly,
            Ex_S_kton = None         # no CI hazard, just node failure potentially participating to blackout
        )


    ## Energy CI network (power grid) ##
    # create transmission lines from generator nodes to substation nodes
    def downscale_layers4powergrid(self):
        '''
        '''
        w0 = self.grid.w
        tower_spacing = self.par['powergrid_route_towerSpacing_km'] 
        f = int(tower_spacing / w0)
        # DOWNSCALING for transmission line generation
        grid_downscaled = downscale_RasterGrid(self.grid, f, appl = 'pooling')
        topoLayer_downscaled = copy.deepcopy(self.topo)
        topoLayer_downscaled.grid = grid_downscaled
        topoLayer_downscaled.z = GenMR_utils.pooling(self.topo.z, f, method = 'mean')        # mean-pooling example
        urbLandLayer_downscaled = copy.deepcopy(self.urbLand)
        urbLandLayer_downscaled.grid = grid_downscaled
        urbLandLayer_downscaled.S = GenMR_utils.pooling(self.urbLand.S, f, method = 'min')   # min-pooling example
        return grid_downscaled, topoLayer_downscaled, urbLandLayer_downscaled

    def gen_powergrid_1line_G2S(self, coords_G, coords_S):
        '''
        Routing decision...
        '''
        grid_downscaled, topoLayer_downscaled, urbLandLayer_downscaled = self.downscale_layers4powergrid()
        
        # Cost surface: penalize high slope and water cells
        mesh_C = 1 + topoLayer_downscaled.slope * self.par['powergrid_route_costSlope']          # flat = cost 1, steep = cost 10+
        mesh_C[urbLandLayer_downscaled.S == 0] = self.par['powergrid_route_costWater']             # avoid river/sea

        coords_G = GenMR_utils.xy_to_rc(coords_G[0], coords_G[1], grid_downscaled)   # generator
        coords_S = GenMR_utils.xy_to_rc(coords_S[0], coords_S[1], grid_downscaled)   # entry substation

        # optimal rooting
        path, _ = route_through_array(mesh_C, coords_G, coords_S, fully_connected = True)
        path = np.array(path)
        path_x = grid_downscaled.x[path[:,0]]
        path_y = grid_downscaled.y[path[:,1]]
        return path_x, path_y

    @cached_property
    def powergrid_nlines_G2S_OLD(self):
        '''
        '''
        N_INDzones = len(self.urbLand.industrialZones)
        if N_INDzones == 0:
            print('No industrial zone found (consider generating a larger city).')

        coords_S_pot = [self.urbLand.industrialZones[i]['polygon'].centroid for i in range(N_INDzones)]
        coords_Gs = {
            'CI_hydrodam': self.CI_hydrodam.centroid,
            'CI_thermalplant': self.CI_thermalplant.centroid,
            'CI_windfarm': self.CI_windfarm.centroid
        }
        x, y = coords_Gs['CI_windfarm']
        dx, dy = self.par['windfarm_centroid_shift']
        coords_Gs['CI_windfarm'] = (x+dx, y+dy)

        pathLines = {}
        for ci_name, coords_G in coords_Gs.items():
            distG2Ss = [Point(coords_G).distance(s) for s in coords_S_pot]
            indmin = np.argmin(distG2Ss)
            coords_S = coords_S_pot[indmin]
            coords_S = (coords_S.x, coords_S.y)
            pathLines[ci_name] = self.gen_powergrid_1line_G2S(coords_G, coords_S)
            
        return pathLines


    @cached_property
    def powergrid_nlines_G2S(self):
        '''
        '''
        if self.coords_Gs is None:
            coords_Gs = {
                    'Gdam': self.CI_hydrodam.centroid,      # hydropower dam
                    'Gth': self.CI_thermalplant.centroid,   # thermal plant
                    'Gwf': self.CI_windfarm.centroid        # wind farm
                }
        else:
            coords_Gs = self.coords_Gs

        x, y = coords_Gs['Gwf']
        dx, dy = self.par['windfarm_centroid_shift']
        coords_Gs['Gwf'] = (x + dx, y + dy)

        if self.coords_Ss is None:
            N_INDzones = len(self.urbLand.industrialZones)
            if N_INDzones == 0:
                print(
                    'No industrial zone found: '
                    'Consider generating a larger city or provide '
                    'substation coords_Ss.'
                )
                return {}
            coords_S_pot = [self.urbLand.industrialZones[i]['polygon'].centroid for i in range(N_INDzones)]
        else:
            coords_S_pot = [Point(x, y) for x, y in self.coords_Ss]

        pathLines = {}
        n_copies = self.par['powergrid_redundanciesGS']
        for ci_name, coords_G in coords_Gs.items():
            distG2Ss = [Point(coords_G).distance(s) for s in coords_S_pot]
            sorted_idx = sorted(range(len(distG2Ss)), key=lambda i: distG2Ss[i])
            for copy_idx in range(n_copies):
                gen_key = f"{ci_name}_{copy_idx+1}"
                # Pick the copy_idx-th nearest substation (wrap around if n_copies > N_INDzones)
                sub_idx = sorted_idx[copy_idx % len(sorted_idx)]
                coords_S = coords_S_pot[sub_idx]
                coords_S = (coords_S.x, coords_S.y)

                path_x, path_y = self.gen_powergrid_1line_G2S(coords_G, coords_S)
                pathLines[gen_key] = (path_x, path_y)
        return pathLines



    # create urban network of load nodes
    def gen_loadnodes(self):
        '''
        Generate regularly spaced load nodes on the urban area. 

        Returns
        -------
        load_nodes : ndarray of shape (n_loads, 2)
            Coordinates of load nodes (x, y).
        load_index : ndarray
            2D array of same shape as grid indicating load node indices (-1 if non-load).
        '''
        f_spacing = int(self.par['powergrid_load_spacing_km'] / self.grid.w)
        xx = self.grid.xx[::f_spacing, ::f_spacing]
        yy = self.grid.yy[::f_spacing, ::f_spacing]
        S = self.urbLand.S[::f_spacing, ::f_spacing]

        urban_mask = np.isin(S, [2, 3, 4])   # urban classes
        load_x = xx[urban_mask]
        load_y = yy[urban_mask]
        load_nodes = np.column_stack((load_x, load_y))

        load_index = -np.ones_like(S, dtype=int)
        load_index[urban_mask] = np.arange(len(load_nodes))

        self.load_nodes = load_nodes
        return load_nodes, load_index

    def gen_urbangrid_OLD(self, load_index):
        '''
        Create a graph representing the urban power grid (load nodes only) and connect isolated
        components to the main grid.

        Parameters
        ----------
        load_index : ndarray
            2D array indicating load node indices (-1 if non-load).

        Returns
        -------
        urbangrid : networkx.Graph
            Graph of urban load nodes connected.
        edges_new : list of tuples
            List of edges added to connect isolated components.
        '''
        rows, cols = load_index.shape
        edges = []
        for i in range(rows):
            for j in range(cols):
                idx = load_index[i, j]
                if idx == -1:
                    continue
                if j+1 < cols and load_index[i, j+1] != -1:
                    edges.append((idx, load_index[i, j+1]))
                if i+1 < rows and load_index[i+1, j] != -1:
                    edges.append((idx, load_index[i+1, j]))

        urbangrid = networkx.Graph()
        urbangrid.add_nodes_from(range(len(self.load_nodes)))
        urbangrid.add_edges_from(edges)

        # Connect isolated components
        island_comps = list(networkx.connected_components(urbangrid))
        comp_list = [list(c) for c in island_comps]
        centroids = [self.load_nodes[c].mean(axis=0) for c in comp_list]
        tree_comp = cKDTree(centroids)
        trees = [cKDTree(self.load_nodes[c]) for c in comp_list]

        edges_new = []
        for i, comp in enumerate(comp_list):
            centroid = centroids[i]
            dists, idxs = tree_comp.query(centroid, k=min(3, len(comp_list)))
            for j in idxs[1:]:
                if j <= i:
                    continue
                comp_a, comp_b = comp_list[i], comp_list[j]
                coords_a, coords_b = self.load_nodes[comp_a], self.load_nodes[comp_b]
                tree_b = trees[j]
                dists_ab, idxs_ab = tree_b.query(coords_a)
                k_min = np.argmin(dists_ab)
                node_a = comp_a[k_min]
                node_b = comp_b[idxs_ab[k_min]]
                urbangrid.add_edge(node_a, node_b)
                edges_new.append((node_a, node_b))
        return urbangrid, edges_new



    def gen_urbangrid(self, load_index):  # new version to get any number of islands to connect to main grid
        '''
        Create a graph representing the urban power grid (load nodes only) and connect isolated
        components to the main grid.

        Parameters
        ----------
        load_index : ndarray
            2D array indicating load node indices (-1 if non-load).

        Returns
        -------
        urbangrid : networkx.Graph
            Graph of urban load nodes connected.
        edges_new : list of tuples
            List of edges added to connect isolated components.
        '''
        rows, cols = load_index.shape
        edges = []
        for i in range(rows):
            for j in range(cols):
                idx = load_index[i, j]
                if idx == -1:
                    continue
                if j+1 < cols and load_index[i, j+1] != -1:
                    edges.append((idx, load_index[i, j+1]))
                if i+1 < rows and load_index[i+1, j] != -1:
                    edges.append((idx, load_index[i+1, j]))

        urbangrid = networkx.Graph()
        urbangrid.add_nodes_from(range(len(self.load_nodes)))
        urbangrid.add_edges_from(edges)

        island_comps = list(networkx.connected_components(urbangrid))
        comp_list = [list(c) for c in island_comps]

        if len(comp_list) > 1:
            centroids = [self.load_nodes[c].mean(axis=0) for c in comp_list]
            n_comp = len(comp_list)

            # closest pair of physical nodes between every component pair
            trees = [cKDTree(self.load_nodes[c]) for c in comp_list]
            comp_graph = networkx.Graph()
            comp_graph.add_nodes_from(range(n_comp))
            for i in range(n_comp):
                for j in range(i+1, n_comp):
                    dists_ij, idxs_ij = trees[j].query(self.load_nodes[comp_list[i]])
                    k_min = np.argmin(dists_ij)
                    node_a = comp_list[i][k_min]
                    node_b = comp_list[j][idxs_ij[k_min]]
                    comp_graph.add_edge(i, j, weight=dists_ij[k_min], pair=(node_a, node_b))

            mst = networkx.minimum_spanning_tree(comp_graph, weight='weight')
            edges_new = []
            for i, j in mst.edges():
                node_a, node_b = comp_graph[i][j]['pair']
                urbangrid.add_edge(node_a, node_b)
                edges_new.append((node_a, node_b))
        else:
            edges_new = []

        return urbangrid, edges_new





    # connect generator nodes to urban network via substations
    def connect_generators_substations(self, urbangrid):
        '''
        Add generators (G), substations (S), and transmission lines (T) to the urban grid of loads (L).

        Parameters
        ----------
        urbangrid : networkx.Graph
            Graph of urban load nodes.

        Returns
        -------
        powergrid : networkx.Graph
            Fully connected power grid including loads, substations, generators, and transmission lines.
        node_names : dict
            Mapping of node IDs to names (L#, S#, G#, or T).
        all_coords : ndarray of shape (n_nodes, 2)
            Cartesian coordinates of all nodes in the power grid.  
        '''
        powergrid = urbangrid.copy()
        load_nodes = self.load_nodes

        node_names = {i: f'L{i+1}' for i in range(len(load_nodes))}

        substations, generators = [], []
        for key in self.powergrid_nlines_G2S:
            x_line, y_line = self.powergrid_nlines_G2S[key]
            substations.append(np.array([x_line[-1], y_line[-1]]))
            generators.append(np.array([x_line[0], y_line[0]]))

        next_id = len(load_nodes)
        sub_ids, gen_ids = [], []

        for S in substations:
            sub_ids.append(next_id)
            powergrid.add_node(next_id)
            next_id += 1
        gen_keys = list(self.powergrid_nlines_G2S.keys())
        for key in gen_keys:
            gen_ids.append(next_id)
            powergrid.add_node(next_id)
            node_names[next_id] = key
            next_id += 1

        for i, sid in enumerate(sub_ids):
            node_names[sid] = f'S{i+1}'

        all_coords = np.vstack([load_nodes, substations, generators])

        # Add transmission lines
        T_counter = 1
        for i, (key, (x_line, y_line)) in enumerate(self.powergrid_nlines_G2S.items()):
            prev_node = None
            first_T_node_id = None

            for x, y in zip(x_line, y_line):
                node_id = next_id
                powergrid.add_node(node_id)
                node_names[node_id] = f'T{T_counter}'
                T_counter += 1
                all_coords = np.vstack([all_coords, [x, y]])

                if prev_node is not None:
                    powergrid.add_edge(prev_node, node_id)
                else:
                    first_T_node_id = node_id
                prev_node = node_id
                next_id += 1

            # Connect transmission line endpoints
            g_id, s_id = gen_ids[i], sub_ids[i]
            last_T_node_id = prev_node
            powergrid.add_edge(first_T_node_id, g_id)
            powergrid.add_edge(last_T_node_id, s_id)

        # Connect substations to nearest loads
        tree_loads = cKDTree(load_nodes)
        for sid, S_coord in zip(sub_ids, substations):
            dists, idxs = tree_loads.query(S_coord, k = self.par['powergrid_redundanciesSL'])
            for idx in np.atleast_1d(idxs):
                powergrid.add_edge(sid, idx)

        return powergrid, node_names, all_coords


    ## POWER GRID MODEL ##
    @cached_property
    def powergrid(self):
        '''
        Complete pipeline to build the power grid:
        1. Generate load nodes
        2. Create urban load network
        3. Connect isolated components
        4. Add generators, substations, and transmission lines
 
        Returns
        -------
        powergrid_g : networkx.Graph
            Fully connected power grid graph.
        node_names : dict
            Dictionary mapping node IDs to names.
        node_coords : ndarray of shape (n_nodes, 2)
            Cartesian coordinates of all nodes in the power grid.
        node_supply : ndarray of shape (n_nodes, )
            Power supply (MW) per node: positive on generator nodes (G*),
            zero on all other nodes (L*, S*, T*).
 
        Notes
        -----
        CONVENTION:
            Generators are the only sources: node_supply[G] = P_gen_per_node.
            Load nodes are pure sinks: demand is set in solve_power_flow.
            Net injection b = node_supply - node_demand gives:
                b[G] > 0  (source)
                b[L] < 0  (sink)
                b[S] = b[T] = 0  (passive routing)
        '''
        _, load_index = self.gen_loadnodes()
        urbangrid, _ = self.gen_urbangrid(load_index)
        powergrid_g, node_names, node_coords = self.connect_generators_substations(urbangrid)
 
        # Total generation capacity
        nG_phys = sum(1 for name in node_names.values() if name.startswith('G')) \
                  / self.par['powergrid_redundanciesGS']
        Ptot = nG_phys * self.par['powergrid_power_perGnode_GW'] * 1e3  # MW
 
        # Distribute equally across all generator nodes (including redundant lines)
        gen_node_ids = [i for i, name in node_names.items() if name.startswith('G')]
        P_per_gen_node = Ptot / len(gen_node_ids)
        node_supply = np.zeros(len(node_names))
        for i in gen_node_ids:
            node_supply[i] = P_per_gen_node
 
        return powergrid_g, node_names, node_coords, node_supply


    ## POWER DISTRIBUTION ONCE NODE_DEMAND KNOWN ##
    def _compute_flows_dc(self, powergrid, node_supply, node_demand, slack_id=0, rebalance=False):
        # relabel nodes to contiguous 0..N-1
        # (necessary after node removals leave gaps in node indices during blackout - see perils.py)
        nodes = list(powergrid.nodes())
        mapping = {old: new for new, old in enumerate(nodes)}
        g = networkx.relabel_nodes(powergrid, mapping)

        # slice supply/demand to only present nodes, in order
        node_supply_g = np.array([node_supply[i] for i in nodes])
        node_demand_g = np.array([node_demand[i] for i in nodes])

        nodes_present = list(powergrid.nodes())  # after relabeling inside _compute_flows_dc
        if slack_id in nodes_present:
            slack_id_eff = slack_id
        else:
            # fall back to first available generator
            slack_id_eff = next((mapping[i] for i in nodes if node_supply_g[mapping[i]] > 0),
            0)  # last resort if no generators present (pure load island)

        # per-component load shedding
        node_demand_served_g = node_demand_g.copy().astype(float)
        for comp in networkx.connected_components(g):
            comp = list(comp)
            S = node_supply_g[comp].sum()
            D = node_demand_g[comp].sum()
            if D == 0:
                continue
            if S <= 0:
                node_demand_served_g[comp] = 0.
            elif S < D and rebalance:
                scale = S / D
                for i in comp:
                    node_demand_served_g[i] = node_demand_g[i] * scale

        b = node_supply_g - node_demand_served_g
        b[slack_id_eff] -= np.sum(b)
        L = networkx.laplacian_matrix(g).astype(float).tolil()
        for comp in networkx.connected_components(g):
            ref = min(comp)
            L[ref, :] = 0
            L[:, ref] = 0
            L[ref, ref] = 1
            b[ref] = 0

        theta_g = spsolve(L.tocsr(), b)

        # map flows back to original node indices
        flows = {}
        for i, j in g.edges():
            f = theta_g[i] - theta_g[j]
            orig_i, orig_j = nodes[i], nodes[j]
            flows[(orig_i, orig_j)] = f
            flows[(orig_j, orig_i)] = -f
        # map node_demand_served back to full array
        node_demand_served = np.zeros(len(node_supply))
        for new, old in enumerate(nodes):
            node_demand_served[old] = node_demand_served_g[new]

        theta = np.zeros(len(node_supply))
        for new, old in enumerate(nodes):
            theta[old] = theta_g[new]

        return flows, theta, node_demand_served



    def solve_power_flow(self, node_demand_day, node_demand_night, load_ID, slack_id = 0):
        '''
        Solve DC power flow for day and night demand.
 
        Parameters
        ----------
        node_demand_day : ndarray
            Demand per load node (MW), length = number of L nodes.
        node_demand_night : ndarray
            Demand per load node (MW), length = number of L nodes.
        load_ID : ndarray
            Mapping from each mesh cell to the nearest power grid load node ID.
 
        Notes
        -----
        With the corrected convention:
            node_supply[G] = P_gen  →  generators inject power
            node_demand[L] = demand →  loads consume power
            b = supply - demand:  b[G]>0, b[L]<0, b[S]=b[T]=0
        The DC flow solution carries power FROM generators TO loads
        through the transmission network. Generator failures now
        directly reduce injections and force flow rerouting.
        '''
        self.load_ID = load_ID
        powergrid_g, node_names, _, node_supply = self.powergrid
        n_nodes = len(node_supply)
 
        indL = [i for i, name in node_names.items() if name.startswith('L')]
 
        ## DAY ##
        node_demand_full = np.zeros(n_nodes)
        node_demand_full[indL] = node_demand_day
        total_supply = np.sum(node_supply)
        total_demand = np.sum(node_demand_full)
        balance_day = total_supply - total_demand
        if balance_day < 0:
            print(f"Power deficit (day): {balance_day:.2f} MW — generators undersized for demand.")
        else:
            print(f"Power surplus (day): {balance_day:.2f} MW")
        self.flows_day, self.theta_day, self.node_demand_served_day = self._compute_flows_dc(powergrid_g, node_supply, node_demand_full, slack_id = slack_id)
        served_day = node_supply.copy()
        for (i, j) in powergrid_g.edges():
            f = self.flows_day[(i, j)]
            served_day[i] -= f
            served_day[j] += f
        self.node_served_day = served_day
 
        ## NIGHT ##
        node_demand_full = np.zeros(n_nodes)
        node_demand_full[indL] = node_demand_night
        total_supply = np.sum(node_supply)
        total_demand = np.sum(node_demand_full)
        balance_night = total_supply - total_demand
        if balance_night < 0:
            print(f"Power deficit (night): {balance_night:.2f} MW — generators undersized for demand.")
        else:
            print(f"Power surplus (night): {balance_night:.2f} MW")
        self.flows_night, self.theta_night, self.node_demand_served_night = self._compute_flows_dc(powergrid_g, node_supply, node_demand_full, slack_id = slack_id)
        served_night = node_supply.copy()
        for (i, j) in powergrid_g.edges():
            f = self.flows_night[(i, j)]
            served_night[i] -= f
            served_night[j] += f
        self.node_served_night = served_night



#####################################
# SOCIO-ECONOMIC ENVIRONMENT LAYERS #
#####################################
class EnvLayer_socioeco:
    '''
    Socio-economic environment layer linking urban land use, population,
    and energy demand within the digital template.

    The layer generates spatial distributions of public safety facilities,
    computes electricity demand at the mesh-cell level, and maps this demand
    to power grid load nodes.

    Parameters
    ----------
    par : dict
        Socio-economic parameters, including:
        - ``rdm_seed`` : int  
        Random seed for reproducibility.
        - ``W_per_pers_RES`` : list[float]
        Residential demand per person (W) for day/night.
        - ``W_per_m2_IND`` : list[float]
        Industrial demand per floor area (W/m²) for day/night.
        - ``W_per_m2_COM`` : list[float]
        Commercial demand per floor area (W/m²) for day/night.
        - ``pop_perHospital`` : int
        Population served per hospital.
        - ``pop_perPoliceStation`` : int
        Population served per police station.
        - ``pop_perFireStation`` : int
        Population served per fire station.

    grid : object
        Spatial grid with coordinates (``xx``, ``yy``) and cell size (``w``).

    urbLandLayer : object
        Urban land-use layer providing land-use classes (``S``),
        population (day/night), and building properties.

    energyLayer : object
        Energy layer providing the power grid structure and node information.

    Attributes
    ----------
    ID : str
        Layer identifier ('socioeco').

    hosp_coords, pol_coords, fire_coords : ndarray
        Coordinates of public safety facilities (hospitals, police, fire).

    load_ID : ndarray of shape (nx, ny)
        Mapping of each mesh cell to the nearest load node (NaN for non-urban cells).

    demand_day, demand_night : ndarray of shape (nx, ny)
        Electricity demand per mesh cell (W) for day and night.

    node_demand_day, node_demand_night : ndarray of shape (n_nodes,)
        Aggregated electricity demand per load node (MW).

    Notes
    -----
    - Facilities are randomly placed within commercial (COM) areas.
    - Demand depends on land-use type (RES, IND, COM) and building characteristics.
    - Mesh-cell demand is aggregated to the nearest load node using a KD-tree.
    '''
    def __init__(self, par, grid, urbLandLayer, energyLayer):
        self.ID = 'socioeco'
        self.par = par
        self.grid = grid
        self.urb = urbLandLayer
        self.energy = energyLayer
        self.rng = np.random.default_rng(self.par['rdm_seed'])
        self.kcal_peryr_need = self.urb.pop_night * self.par['kcal_target_perday'] * 365.

        self.hosp_coords = None
        self.pol_coords = None
        self.fire_coords = None
        # grid mesh cells
        self.load_ID = None
        self.demand_day = None
        self.demand_night = None
        # power grid nodes
        self.node_demand_day = None
        self.node_demand_night = None

        self.econ_output = None

    def build(self):
        self._place_facilities()
        self._assign_power_nodes()
        self._compute_demand()
        self._aggregate_node_demand()
        self._compute_economic_output()
        self._compute_wealth()


    ## 1. FACILITIES ##
    def _sample_facilities(self, mask, n):
        ii, jj = np.where(mask)
        if len(ii) == 0:
            return np.empty((0, 2))
        n = min(n, len(ii))
        ind = self.rng.choice(len(ii), size=n, replace=False)
        x = self.grid.xx[ii[ind], jj[ind]]
        y = self.grid.yy[ii[ind], jj[ind]]
        return np.column_stack((x, y))

    def _place_facilities(self):
        pop_tot = np.nansum(self.urb.pop_night)
        n_hospital = int(pop_tot / self.par['pop_perHospital'])
        n_police = int(pop_tot / self.par['pop_perPoliceStation'])
        n_fire = int(pop_tot / self.par['pop_perFireStation'])
        mask_COM = self.urb.S == 4
        self.hosp_coords = self._sample_facilities(mask_COM, n_hospital)
        self.pol_coords = self._sample_facilities(mask_COM, n_police)
        self.fire_coords = self._sample_facilities(mask_COM, n_fire)


    ## 2a POWER NODE MAPPING ##
    def _assign_power_nodes(self):
        powergrid, node_names, node_coords, node_supply = self.energy.powergrid

        load_nodes = [i for i, name in node_names.items() if name.startswith('L')]
        load_coords = node_coords[load_nodes]

        tree = cKDTree(load_coords)
        mask = np.isin(self.urb.S, [2, 3, 4])        # urban area RES, IND, COM
        cell_coords = np.column_stack((self.grid.xx[mask], self.grid.yy[mask]))
        _, idx = tree.query(cell_coords)
        nearest_load_ids = np.array(load_nodes)[idx]

        self.load_ID = np.full(self.urb.S.shape, np.nan)
        self.load_ID[mask] = nearest_load_ids
        self.load_nodes = load_nodes
        self.node_supply = np.array(node_supply)

    ## 2b DEMAND PER CELL ##
    def _compute_demand(self):
        nx, ny = self.urb.S.shape
        demand = np.zeros((2, nx, ny), dtype=float)
        Acell = (self.grid.w * 1e3) ** 2
        Aratio = self.urb._get_Aratio_map()
        # RES
        mask = self.urb.S == 2
        demand[0, mask] = self.urb.pop_day[mask] * self.par['P_W_per_pers_RES'][0]
        demand[1, mask] = self.urb.pop_night[mask] * self.par['P_W_per_pers_RES'][1]
        # IND
        mask = self.urb.S == 3
        floor_area = Acell * Aratio[mask] * self.urb.bldg_Nstories[mask]
        demand[0, mask] = floor_area * self.par['P_W_per_m2_IND'][0]
        demand[1, mask] = floor_area * self.par['P_W_per_m2_IND'][1]
        # COM
        mask = self.urb.S == 4
        floor_area = Acell * Aratio[mask] * self.urb.bldg_Nstories[mask]
        demand[0, mask] = floor_area * self.par['P_W_per_m2_COM'][0]
        demand[1, mask] = floor_area * self.par['P_W_per_m2_COM'][1]
        self.demand_day = demand[0]
        self.demand_night = demand[1]

    ## 2c AGGREGATION TO GRID NODES ##
    def _aggregate_node_demand(self):
        valid_mask = ~np.isnan(self.load_ID)
        node_ids = self.load_ID[valid_mask].astype(int)
        n_nodes = int(np.nanmax(self.load_ID)) + 1
        self.node_demand_day = (np.bincount(node_ids, weights = self.demand_day[valid_mask], minlength = n_nodes) * 1e-6)
        self.node_demand_night = (np.bincount(node_ids, weights = self.demand_night[valid_mask], minlength = n_nodes) * 1e-6)

    ## 3 ECONOMIC OUTPUT ##
    def _compute_economic_output(self):
        nx, ny = self.urb.S.shape
        econ = np.full((nx, ny), np.nan)
        Acell = (self.grid.w * 1e3) ** 2
        Aratio = self.urb._get_Aratio_map()
        O_tot = np.nansum(self.urb.pop_night) * self.urb.par['GPD_percapita_EUR']
        mask = (self.urb.S == 3) | (self.urb.S == 4)
        Abiz = Acell * Aratio[mask] * self.urb.bldg_Nstories[mask]
        O_m2_yr = O_tot / np.sum(Abiz)
        # INDUSTRIAL
        mask = self.urb.S == 3
        floor_area = Acell * Aratio[mask] * self.urb.bldg_Nstories[mask]
        econ[mask] = floor_area * O_m2_yr * self.par['GDP_fraction_IND']
        # COMMERCIAL
        mask = self.urb.S == 4
        floor_area = Acell * Aratio[mask] * self.urb.bldg_Nstories[mask]
        econ[mask] = floor_area * O_m2_yr * self.par['GDP_fraction_COM']
        self.O = econ     # EUR/yr per cell
        self.econ_output_IND_m2_yr = O_m2_yr * self.par['GDP_fraction_IND']
        self.econ_output_COM_m2_yr = O_m2_yr * self.par['GDP_fraction_COM']

    ## 4 WEALTH ##
    def _compute_wealth(self):
        '''
        Compute wealth index (0-1).
        '''
        water_mask = (self.urb.S == -1)
        green_mask = (self.urb.S == 0) | (self.urb.S == 1)
        res_mask = (self.urb.S == 2)
        ind_mask = (self.urb.S == 3)
        com_mask = (self.urb.S == 4)
        crop_mask = (self.urb.S == 5) | (self.urb.S == 6)
        hist_mask = self.urb.built_yr <= self.par['wealth']['historic_maxyr']

        dist_water = ndimage.distance_transform_edt(~water_mask) * self.grid.w
        dist_green = ndimage.distance_transform_edt(~green_mask) * self.grid.w
        dist_com = ndimage.distance_transform_edt(~com_mask) * self.grid.w
        dist_ind = ndimage.distance_transform_edt(~ind_mask) * self.grid.w
        dist_crop = ndimage.distance_transform_edt(~crop_mask) * self.grid.w

        water_term = self.par['wealth']['w_water'] * np.exp(-dist_water / self.par['wealth']['decay_char'])
        green_term = self.par['wealth']['w_green'] * np.exp(-dist_green / self.par['wealth']['decay_char'])
        com_term = self.par['wealth']['w_commerce'] * np.exp(-dist_com / self.par['wealth']['decay_char'])
        ind_term = self.par['wealth']['w_industrial'] * np.exp(-dist_ind / self.par['wealth']['decay_char'])
        crop_term = self.par['wealth']['w_industrial'] * np.exp(-dist_crop / self.par['wealth']['decay_char'])
        hist_term = self.par['wealth']['w_historic_centre'] * hist_mask.astype(float)

        wealth_index = water_term + green_term + com_term + ind_term + crop_term + hist_term
        wealth_index[~res_mask] = np.nan
        wealth_min = np.nanmin(wealth_index)
        wealth_max = np.nanmax(wealth_index)
        self.wealth_index = (wealth_index - wealth_min) / (wealth_max - wealth_min)

    @property
    def bldg_blockValue_modif(self):
        '''
        Update bldg_blockValue property given wealth distribution
        '''
        res_mask = (self.urb.S == 2)
        wealth_factor = 1 + self.par['wealth']['contrast'] * self.wealth_index

        total_base = np.sum(self.urb.bldg_blockValue[res_mask])
        total_modif = np.sum(self.urb.bldg_blockValue[res_mask] * wealth_factor[res_mask])

        # correction factor to enforce sum conservation
        correction = total_base / total_modif
        wealth_factor[res_mask] *= correction

        bldg_blockValue_modif = self.urb.bldg_blockValue.copy()
        bldg_blockValue_modif[res_mask] = bldg_blockValue_modif[res_mask] * wealth_factor[res_mask]
        return bldg_blockValue_modif



############
# PLOTTING #
############

lgd_industrialZone = [
    mpatches.Patch(
        facecolor=GenMR_utils.col_industrialZone['industrial harbor'], 
        edgecolor='black',
        label='Industrial Harbor'
    ),
    mpatches.Patch(
        facecolor=GenMR_utils.col_industrialZone['riverside industrial park'], 
        edgecolor='black',
        label='Riverside Industrial Park'
    ),
    mpatches.Patch(
        facecolor=GenMR_utils.col_industrialZone['city industrial park'], 
        edgecolor='black',
        label='City Industrial Park'
    )
]

lgd_commercialZone = [
    mpatches.Patch(
        facecolor=GenMR_utils.col_commercialZone['waterfront commercial district'], 
        edgecolor='black',
        label='Waterfront commercial district'
    ),
    mpatches.Patch(
        facecolor=GenMR_utils.col_commercialZone['riverside commercial district'], 
        edgecolor='black',
        label='Riverside commercial district'
    ),
    mpatches.Patch(
        facecolor=GenMR_utils.col_commercialZone['city commercial district'], 
        edgecolor='black',
        label='City commercial district'
    )
]

def plot_EnvLayer_attr(envLayer, attr, hillshading_z = '', file_ext = '-', box = None):
    '''
    Plot a specific attribute of an environmental layer.

    This function handles plotting for multiple environmental layers including
    topography, soil, natural land, and urban land. Optionally, hillshading
    can be applied for topography visualization. Legends are added for categorical
    variables, and continuous variables display colorbars.

    Parameters
    ----------
    envLayer : object
        Instance of an environmental layer class (e.g., EnvLayer_topo, EnvLayer_atmo, EnvLayer_soil, EnvLayer_natLand, EnvLayer_urbLand).
    attr : str
        Name of the attribute to plot. Examples:
        - Topography: 'z', 'slope', 'aspect'
        - Atmosphere: 'T'
        - Soil: 'h', 'FS'
        - Natural/Urban Land: 'S', 'roadNet', 'bldg_blockValue', 'built_yr', 'industrialZones'
    hillshading_z : ndarray, optional
        2D array of elevation values for hillshading overlay. Default is empty string, meaning no hillshading.
    file_ext : str, optional
        File extension for saving the figure (e.g., 'jpg', 'pdf'). Default is '-' meaning the figure is not saved.

    Returns
    -------
    None
        Displays the plot. Optionally saves the figure if `file_ext` is not '-'.

    Notes
    -----
    - The attribute argument `attr` must match the string name of the variable inside the `envLayer` object.
    - Legends and colormaps are automatically selected based on the layer type and attribute.
    - For `urban` layers, industrial zones are plotted as polygons with colors corresponding to their zone type.
    '''
    if box is not None:
        xmin, xmax, ymin, ymax = box
    else:
        xmin, xmax, ymin, ymax = envLayer.grid.xmin, envLayer.grid.xmax, envLayer.grid.ymin, envLayer.grid.ymax

    fig, ax = plt.subplots(1,1)
    alpha = 1.
    if len(hillshading_z) != 0:
        plt.contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(hillshading_z, vert_exag=.1), cmap='gray')
        alpha = .5

    if envLayer.ID == 'topo':
        if attr == 'z':
            z_plot = np.copy(envLayer.z)
            z_plot[z_plot < envLayer.par['plt_zmin_m']] = envLayer.par['plt_zmin_m']
            z_plot[z_plot > envLayer.par['plt_zmax_m']] = envLayer.par['plt_zmax_m']
            img = plt.contourf(envLayer.grid.xx, envLayer.grid.yy, z_plot, norm = \
                                     GenMR_utils.norm_z(sealevel = 0, vmax = envLayer.par['plt_zmax_m']), \
                                     cmap = GenMR_utils.cmap_z, levels = np.arange(envLayer.par['plt_zmin_m'], \
                                                            envLayer.par['plt_zmax_m']+100, 100), alpha = .8)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'z (m)')
        elif attr == 'slope':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.slope, cmap = 'inferno', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'slope ($^\circ$)')
        elif attr == 'aspect':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.aspect, cmap = 'coolwarm', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'aspect ($^\circ$)')
        else:
            return print('No match found for attribute identifier in topo layer.')

    if envLayer.ID == 'atmo':
        if attr == 'T':
            month = 7
            img1 = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.T[month-1,:,:], cmap = 'bwr', vmin=-10, vmax=20, alpha = alpha)
            month_label = GenMR_utils.month_labels[month-1]
            fig.colorbar(img1, ax = ax, fraction = .04, pad = .04, label = f'temperature ($^\circ$C) in {month_label}')
        else:
            return print('No match found for attribute identifier in atmosphere layer.')

    if envLayer.ID == 'soil':
        if attr == 'h':
            legend_h = [Patch(facecolor=(105/255,105/255,105/255, .5), edgecolor='black', label='h=0 (scarp)'),
                        Patch(facecolor=(216/255,228/255,188/255, .5), edgecolor='black', label='h=$h_0$ (soil)')]
            h_state = GenMR_utils.col_state_h(envLayer.h, envLayer.par['h0_m'])
            plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, h_state, cmap = GenMR_utils.col_h, \
                                         vmin=0, vmax=5, alpha = alpha)
            plt.legend(handles=legend_h, loc='upper left')
        elif attr == 'FS':
            legend_FS = [Patch(facecolor=(0, 100/255., 0, .5), edgecolor='black', label='>1.5 (stable)'),
                        Patch(facecolor=(255/255.,215/255.,0/255., .5), edgecolor='black',label='[1,1.5] (critical)'),
                        Patch(facecolor=(178/255.,34/255.,34/255., .5), edgecolor='black', label='<1 (unstable)')]
            plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.FS_state, cmap = GenMR_utils.col_FS, \
                                         vmin=0, vmax=2, alpha = alpha)
            plt.legend(handles=legend_FS, loc='upper left')
        else:
            return print('No match found for attribute identifier in soil layer.')

    if envLayer.ID == 'natLand':
        if attr == 'S':
            legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                        Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                        Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest')]
            plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.S, cmap = GenMR_utils.col_S, \
                                         vmin=-1, vmax=7, alpha = alpha)
            plt.legend(handles=legend_S, loc='upper left')   
        else:
            return print('No match found for attribute identifier in natural land layer.')

    if envLayer.ID == 'urbLand':
        if attr == 'S':
            if np.max(np.unique(envLayer.S)) < 5:
                legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                            Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                            Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest'),
                            Patch(facecolor=(131/255.,137/255.,150/255.,.5), edgecolor='black', label='Residential'),
                            Patch(facecolor=(10/255.,10/255.,10/255.,.5), edgecolor='black', label='Industrial'),
                            Patch(facecolor=(230/255.,230/255.,230/255.,.5), edgecolor='black', label='Commercial')]
            else:
                legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                            Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                            Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest'),
                            Patch(facecolor=(131/255.,137/255.,150/255.,.5), edgecolor='black', label='Residential'),
                            Patch(facecolor=(10/255.,10/255.,10/255.,.5), edgecolor='black', label='Industrial'),
                            Patch(facecolor=(230/255.,230/255.,230/255.,.5), edgecolor='black', label='Commercial'),
                            Patch(facecolor=(255/255.,215/255.,0/255.,.5), edgecolor='black', label='Wheat'),
                            Patch(facecolor=(255/255.,140/255.,0/255.,.5), edgecolor='black', label='Maize')]
            plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.S, cmap = GenMR_utils.col_S, \
                                         vmin=-1, vmax=7, alpha = alpha)
            plt.legend(handles=legend_S, loc='upper left')
        elif attr == 'roadNet':
            plt.plot(envLayer.roadNet_coord[2], envLayer.roadNet_coord[3], color='darkred', lw = 1)
        elif attr == 'bldg_blockValue':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.bldg_blockValue, cmap = 'inferno_r', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Value (EUR)')
        elif attr == 'built_yr':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.built_yr, cmap = 'inferno_r', alpha = alpha,\
                                vmin = envLayer.par['city_yr0'], vmax = np.nanmax(envLayer.built_yr))
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Year built')
        elif attr == 'pop_day':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.pop_day, cmap = 'Reds', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Population count')
        elif attr == 'pop_night':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.pop_night, cmap = 'Reds', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Population count')
        elif attr == 'industrialZones':
            for poly in envLayer.industrialZones:
                patch = MplPolygon(poly['polygon'].exterior.coords, closed = True, color=GenMR_utils.col_industrialZone.get(poly['zone_type'], 'gray'), alpha=1.)
                ax.add_patch(patch)
            labels_industrialZone = [h.get_label() for h in lgd_industrialZone]
            ax.legend(lgd_industrialZone, labels_industrialZone, loc='upper left')
        elif attr == 'commercialZones':
            for poly in envLayer.commercialZones:
                patch = MplPolygon(poly['polygon'].exterior.coords, closed = True, color=GenMR_utils.col_commercialZone.get(poly['zone_type'], 'gray'), alpha=1.)
                ax.add_patch(patch)
            labels_commercialZone = [h.get_label() for h in lgd_commercialZone]
            ax.legend(lgd_commercialZone, labels_commercialZone, loc='upper left')
        else:
            return print('No match found for attribute identifier in urban land layer.')

    ## ENERGY LAYER ##
    if envLayer.ID == 'energy':
        if attr == 'powergrid' or attr == 'powergrid_wID':
            powergrid, node_names, node_coords, _ = envLayer.powergrid
            L_nodes = [i for i, name in node_names.items() if name.startswith('L')]
            S_nodes = [i for i, name in node_names.items() if name.startswith('S')]
            G_nodes = [i for i, name in node_names.items() if name.startswith('G')]
            node_coords = np.array(node_coords)
            L_coords = node_coords[L_nodes]
            S_coords = node_coords[S_nodes]
            G_coords = node_coords[G_nodes]
            edges = list(powergrid.edges())
            plt.scatter(L_coords[:,0], L_coords[:,1], color='black', s=5, label='Load')
            plt.plot(S_coords[:,0], S_coords[:,1], 'bs', markersize=10, label='Substation')
            plt.plot(G_coords[:,0], G_coords[:,1], 'r*', markersize=15, label='Generator')
            for i,j in edges:
                x = [node_coords[i,0], node_coords[j,0]]
                y = [node_coords[i,1], node_coords[j,1]]
                plt.plot(x, y, color='black', linewidth=0.5)
            if attr == 'powergrid_wID':
                for i, (x, y) in enumerate(node_coords):
                    plt.text(x + 1, y + 1, node_names[i], fontsize=4, zorder=3)
            plt.legend(loc='upper right')
        elif attr == 'powerflows_day' and envLayer.load_ID is not None:
            powergrid, _, node_coords, _ = envLayer.powergrid
            edges = list(powergrid.edges())
            flow_vals = np.array([envLayer.flows_day[(i, j)] for i, j in edges])
            max_flow = np.max(np.abs(flow_vals)) + 1e-6
            for (ii, jj), f in zip(edges, flow_vals):
                x1, y1 = node_coords[ii]
                x2, y2 = node_coords[jj]
                if f < 0:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                    f = -f
                lw = .5 + 4 * abs(f) / max_flow
                plt.arrow(x1, y1, x2 - x1, y2 - y1, head_width = .8, length_includes_head = True, linewidth = lw, color = 'red', alpha = .7)
        elif attr == 'powerflows_night' and envLayer.load_ID is not None:
            powergrid, _, node_coords, _ = envLayer.powergrid
            edges = list(powergrid.edges())
            flow_vals = np.array([envLayer.flows_night[(i, j)] for i, j in edges])
            max_flow = np.max(np.abs(flow_vals)) + 1e-6
            for (ii, jj), f in zip(edges, flow_vals):
                x1, y1 = node_coords[ii]
                x2, y2 = node_coords[jj]
                if f < 0:
                    x1, y1, x2, y2 = x2, y2, x1, y1
                    f = -f
                lw = .5 + 4 * abs(f) / max_flow
                plt.arrow(x1, y1, x2 - x1, y2 - y1, head_width = .8, length_includes_head = True, linewidth = lw, color = 'red', alpha = .7)
        else:
            return print('No match found for attribute identifier in energy infrastructure layer.')
        
    ## SOCIO-ECONOMIC LAYER ##
    if envLayer.ID == 'socioeco':
        if attr == 'O':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.O*1e-6, cmap = 'Reds', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Economic output (M. EUR/block/yr)')
        elif attr == 'wealth_index':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.wealth_index, cmap = 'seismic', vmin = 0, vmax = 1, alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Wealth index')
        elif attr == 'bldg_blockValue_modif':
            img = plt.pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.bldg_blockValue_modif, cmap = 'inferno_r', alpha = alpha)
            fig.colorbar(img, ax = ax, fraction = .04, pad = .04, label = 'Value (EUR)')
        elif attr == 'socialsafFacilities':
            plt.scatter(envLayer.hosp_coords[:,0], envLayer.hosp_coords[:,1], color = 'blue', marker = 's', label = 'hospital')
            plt.scatter(envLayer.pol_coords[:,0], envLayer.pol_coords[:,1], color = 'black', marker = '.', label = 'police')
            plt.scatter(envLayer.fire_coords[:,0], envLayer.fire_coords[:,1], color = 'red', marker = '+', label = 'fire sta.')
            plt.legend()
        else:
            return print('No match found for attribute identifier in socio-economic layer.')

    plt.xlabel('$x$ (km)')
    plt.ylabel('$y$ (km)')
    plt.xlim(xmin, xmax)
    plt.ylim(ymin, ymax)
    plt.title(f'{envLayer.ID} layer: {attr}', size = 14, pad = 10)
    ax.set_aspect(1)
    if file_ext != '-':
        plt.savefig(f'figs/envLayer_{envLayer.ID}_{attr}.{file_ext}')





def plot_EnvLayers(envLayers, file_ext = '-', topo_bool = False, box = None):
    '''
    Plot multiple environmental layers with up to three attributes per layer.

    This function creates a multi-panel figure where each row corresponds
    to an environmental layer. It supports topography, soil, natural land,
    and urban land layers. The function automatically handles legends, 
    color maps, and optional hillshading for topography.

    Parameters
    ----------
    envLayers : list of objects
        List of environmental layer instances (topo, atmo, soil,
        natLand, urbLand, energy).
    file_ext : str, optional
        File extension to save the figure ('jpg', 'pdf', etc.). Default is '-' 
        which means the figure is not saved.

    Returns
    -------
    None
        Displays the multi-panel plot. Optionally saves the figure if `file_ext`
        is not '-'.

    Notes
    -----
    - For topography layer, the three columns correspond to: altitude `z`, slope, and aspect.
    - For atmospheric layer, the column corresponds to: near-surface air temperature `T`.
    - For soil layer, the three columns correspond to: thickness `h`, factor of safety, and an empty panel.
    - For natural land layer, the first column shows land classes (`S`), the other two columns are empty.
    - For urban land layer, the three columns correspond to: state `S`, road network, and building value.
    - For energy layer, the column corresponds to: power grid graph.
    - For socio-economic layer, the two columns correspond to: public safety facilities, optimised power grid graph.
    - Legends, color maps, and hillshading are applied automatically depending on the layer type.
    '''

    if box is not None:
        xmin, xmax, ymin, ymax = box
    else:
        xmin, xmax, ymin, ymax = envLayers[0].grid.xmin, envLayers[0].grid.xmax, envLayers[0].grid.ymin, envLayers[0].grid.ymax
    if topo_bool:
        alpha = .8
    else:
        alpha = 1.

    nLayers = len(envLayers)
    fig, ax = plt.subplots(nLayers, 3, figsize=(20, 6*nLayers), squeeze = False)
    plt.subplots_adjust(wspace = .25, hspace = .1)
    
    IDs = ''
    for i in range(nLayers):
        envLayer = envLayers[i]
        ## TOPOGRAPHY LAYER ##
        if envLayer.ID == 'topo':
            IDs = IDs + '_topo'
            z_plot = np.copy(envLayer.z)
            z_plot[z_plot < envLayer.par['plt_zmin_m']] = envLayer.par['plt_zmin_m']
            z_plot[z_plot > envLayer.par['plt_zmax_m']] = envLayer.par['plt_zmax_m']
            ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.z, vert_exag=.1), cmap='gray')
            img0 = ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, z_plot, norm = \
                                     GenMR_utils.norm_z(sealevel = 0, vmax = envLayer.par['plt_zmax_m']), \
                                     cmap = GenMR_utils.cmap_z, levels = np.arange(envLayer.par['plt_zmin_m'], \
                                                            envLayer.par['plt_zmax_m']+100, 100), alpha = .8)
            if 'EQ' in envLayer.src.par['perils']:
                for src_i in range(len(envLayer.src.par['EQ']['x'])):
                    ax[i,0].plot(envLayer.src.par['EQ']['x'][src_i], envLayer.src.par['EQ']['y'][src_i], \
                                         color = 'yellow', linestyle = 'dashed')
            if 'FF' in envLayer.src.par['perils']:
                river_xi, river_yi, _, river_id = envLayer.river_coord
                for src_i in range(len(envLayer.src.par['FF']['riv_y0'])):
                            indriv = river_id == src_i
                            ax[i,0].plot(river_xi[indriv], river_yi[indriv], color = 'yellow', linestyle = 'dashed')
            if 'VE' in envLayer.src.par['perils']:
                ax[i,0].scatter(envLayer.src.par['VE']['x'], envLayer.src.par['VE']['y'], \
                                        facecolors = 'none', edgecolors = 'yellow', s=100, marker = '^')
            if envLayer.par['cs']:
                coast_x, coast_y = envLayer.coastline_coord
                ax[i,0].plot(coast_x, coast_y, color = 'yellow', linestyle = 'dashed')
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('TOPOGRAPHY: Altitude $z$', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            fig.colorbar(img0, ax = ax[i,0], fraction = .04, pad = .04, label = 'z (m)')

            if topo_bool:
                ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.z, vert_exag=.1), cmap='gray')
            img1 = ax[i,1].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.slope, cmap = 'inferno', alpha = alpha)
            ax[i,1].set_xlabel('$x$ (km)')
            ax[i,1].set_title('Slope', size = 14, pad = 20)
            ax[i,1].set_xlim(xmin, xmax)
            ax[i,1].set_ylim(ymin, ymax)
            ax[i,1].set_aspect(1)
            fig.colorbar(img1, ax = ax[i,1], fraction = .04, pad = .04, label = 'slope ($^\circ$)')

            if topo_bool:
                ax[i,2].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.z, vert_exag=.1), cmap='gray')
            img2 = ax[i,2].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.aspect, cmap = 'coolwarm', alpha = alpha)
            ax[i,2].set_xlabel('$x$ (km)')
            ax[i,2].set_title('Aspect', size = 14, pad = 20)
            ax[i,2].set_xlim(xmin, xmax)
            ax[i,2].set_ylim(ymin, ymax)
            ax[i,2].set_aspect(1)
            fig.colorbar(img2, ax = ax[i,2], fraction = .04, pad = .04, label = 'aspect ($^\circ$)')

        ## ATMOSPHERE LAYER ##
        if envLayer.ID == 'atmo':
            IDs = IDs + '_atmo'

            month = 1
            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            img1 = ax[i,0].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.T[month-1,:,:], cmap = 'bwr', \
                                         vmin=-10, vmax=20, alpha = alpha)
            month_label = GenMR_utils.month_labels[month-1]
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title(f'ATMOSPHERE: Temperature $T$ ({month_label})', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            fig.colorbar(img1, ax = ax[i,0], fraction = .04, pad = .04, label = 'temperature ($^\circ$C)')

            month = 7
            if topo_bool:
                ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            img1 = ax[i,1].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.T[month-1,:,:], cmap = 'bwr', \
                                         vmin=-10, vmax=20, alpha = alpha)
            month_label = GenMR_utils.month_labels[month-1]
            ax[i,1].set_xlabel('$x$ (km)')
            ax[i,1].set_ylabel('$y$ (km)')
            ax[i,1].set_title(f'Temperature $T$ ({month_label})', size = 14, pad = 20)
            ax[i,1].set_xlim(xmin, xmax)
            ax[i,1].set_ylim(ymin, ymax)
            ax[i,1].set_aspect(1)
            fig.colorbar(img1, ax = ax[i,1], fraction = .04, pad = .04, label = 'temperature ($^\circ$C)')

            ax[i,2].set_axis_off()

        ## SOIL LAYER ##
        if envLayer.ID == 'soil':
            IDs = IDs + '_soil'
            legend_h = [Patch(facecolor=(105/255,105/255,105/255, .5), edgecolor='black', label='h=0 (scarp)'),
                        Patch(facecolor=(216/255,228/255,188/255, .5), edgecolor='black', label='h=$h_0$ (soil)')]
            h_state = GenMR_utils.col_state_h(envLayer.h, envLayer.par['h0_m'])
            legend_FS = [Patch(facecolor=(0, 100/255., 0, .5), edgecolor='black', label='>1.5 (stable)'),
                        Patch(facecolor=(255/255.,215/255.,0/255., .5), edgecolor='black',label='[1,1.5] (critical)'),
                        Patch(facecolor=(178/255.,34/255.,34/255., .5), edgecolor='black', label='<1 (unstable)')]
            
            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            ax[i,0].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, h_state, cmap = GenMR_utils.col_h, vmin=0, vmax=5, alpha = alpha)
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('SOIL: Thickness $h$', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            ax[i,0].legend(handles=legend_h, loc='upper left')
                
            if topo_bool:
                ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            ax[i,1].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.FS_state, cmap = GenMR_utils.col_FS, vmin=0, vmax=2, alpha = alpha)
            ax[i,1].set_xlabel('$x$ (km)')
            ax[i,1].set_ylabel('$y$ (km)')
            ax[i,1].set_title('Factor of safety', size = 14, pad = 20)
            ax[i,1].set_xlim(xmin, xmax)
            ax[i,1].set_ylim(ymin, ymax)
            ax[i,1].set_aspect(1)
            ax[i,1].legend(handles=legend_FS, loc='upper left')
            
            ax[i,2].set_axis_off()

        ## NATURAL LAND LAYER ##
        if envLayer.ID == 'natLand':
            IDs = IDs + '_natLand'
            legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                        Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                        Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest')]
            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            ax[i,0].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.S, cmap = GenMR_utils.col_S, vmin=-1, vmax=7, alpha = alpha)
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('NATURAL LAND: State $S$', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            ax[i,0].legend(handles=legend_S, loc='upper left')
            
            ax[i,1].set_axis_off()
            ax[i,2].set_axis_off()

        ## URBAN LAND LAYER ##
        if envLayer.ID == 'urbLand':
            IDs = IDs + '_urbLand'
            if np.max(np.unique(envLayer.S)) < 5:
                legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                            Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                            Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest'),
                            Patch(facecolor=(131/255.,137/255.,150/255.,.5), edgecolor='black', label='Residential'),
                            Patch(facecolor=(10/255.,10/255.,10/255.,.5), edgecolor='black', label='Industrial'),
                            Patch(facecolor=(230/255.,230/255.,230/255.,.5), edgecolor='black', label='Commercial')]
            else:
                legend_S = [Patch(facecolor=(0/255.,127/255.,191/255.,.5), edgecolor='black', label='Water'),
                            Patch(facecolor=(236/255., 235/255., 189/255.,.5), edgecolor='black', label='Grassland'),
                            Patch(facecolor=(34/255.,139/255.,34/255.,.5), edgecolor='black', label='Forest'),
                            Patch(facecolor=(131/255.,137/255.,150/255.,.5), edgecolor='black', label='Residential'),
                            Patch(facecolor=(10/255.,10/255.,10/255.,.5), edgecolor='black', label='Industrial'),
                            Patch(facecolor=(230/255.,230/255.,230/255.,.5), edgecolor='black', label='Commercial'),
                            Patch(facecolor=(255/255.,215/255.,0/255.,.5), edgecolor='black', label='Wheat'),
                            Patch(facecolor=(255/255.,140/255.,0/255.,.5), edgecolor='black', label='Maize')]
            
            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray')
            ax[i,0].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.S, cmap = GenMR_utils.col_S, vmin=-1, vmax=7, alpha = alpha)
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('URBAN LAND: state $S$', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            ax[i,0].legend(handles=legend_S, loc='upper left')
            
            if topo_bool:
                ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
#            ax[i,1].scatter(envLayer.roadNet_coord[0], envLayer.roadNet_coord[1], color = 'white', edgecolors='black')
#            ax[i,1].plot(envLayer.roadNet_coord[2], envLayer.roadNet_coord[3], color='white', lw = 1, \
#                         path_effects=[pe.Stroke(linewidth = 1.5, foreground='black'), pe.Normal()])
            ax[i,1].plot(envLayer.roadNet_coord[2], envLayer.roadNet_coord[3], color='darkred', lw = 1)
            ax[i,1].set_xlim(envLayer.grid.xmin, envLayer.grid.xmax)
            ax[i,1].set_ylim(envLayer.grid.ymin, envLayer.grid.ymax)
            ax[i,1].set_xlabel('$x$ (km)')
            ax[i,1].set_ylabel('$y$ (km)')
            ax[i,1].set_xlim(xmin, xmax)
            ax[i,1].set_ylim(ymin, ymax)
            ax[i,1].set_title('Road network', size = 14, pad = 20)
            ax[i,1].set_aspect(1)

            if topo_bool:
                ax[i,2].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
            ax[i,2].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.pop_day, cmap='Reds', alpha = alpha)
            ax[i,2].set_xlim(envLayer.grid.xmin, envLayer.grid.xmax)
            ax[i,2].set_ylim(envLayer.grid.ymin, envLayer.grid.ymax)
            ax[i,2].set_xlabel('$x$ (km)')
            ax[i,2].set_ylabel('$y$ (km)')
            ax[i,2].set_title('Day population', size = 14, pad = 20)
            ax[i,2].set_xlim(xmin, xmax)
            ax[i,2].set_ylim(ymin, ymax)
            ax[i,2].set_aspect(1)

        ## ENERGY LAYER ##
        if envLayer.ID == 'energy':
            IDs = IDs + '_energy'
            powergrid, node_names, node_coords, _ = envLayer.powergrid
            L_nodes = [i for i, name in node_names.items() if name.startswith('L')]
            S_nodes = [i for i, name in node_names.items() if name.startswith('S')]
            G_nodes = [i for i, name in node_names.items() if name.startswith('G')]
            node_coords = np.array(node_coords)
            L_coords = node_coords[L_nodes]
            S_coords = node_coords[S_nodes]
            G_coords = node_coords[G_nodes]
            edges = list(powergrid.edges())
            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
            ax[i,0].scatter(L_coords[:,0], L_coords[:,1], color='black', s=5, label='Load')
            ax[i,0].plot(S_coords[:,0], S_coords[:,1], 'bs', markersize=10, label='Substation')
            ax[i,0].plot(G_coords[:,0], G_coords[:,1], 'r*', markersize=15, label='Generator')
            for ii,jj in edges:
                x = [node_coords[ii,0], node_coords[jj,0]]
                y = [node_coords[ii,1], node_coords[jj,1]]
                ax[i,0].plot(x, y, color='black', linewidth=0.5)
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('ENERGY: Power grid', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)
            ax[i,0].legend(loc='upper right')
            
            if envLayer.load_ID is not None:
                if topo_bool:
                    ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
                edges = list(powergrid.edges())
                flow_vals = np.array([envLayer.flows_day[(i, j)] for i, j in edges])
                max_flow = np.max(np.abs(flow_vals)) + 1e-6
                for (ii, jj), f in zip(edges, flow_vals):
                    x1, y1 = node_coords[ii]
                    x2, y2 = node_coords[jj]
                    # Flip arrow if flow is negative
                    if f < 0:
                        x1, y1, x2, y2 = x2, y2, x1, y1
                        f = -f
                    lw = .5 + 4 * abs(f) / max_flow
                    ax[i,1].arrow(x1, y1, x2 - x1, y2 - y1, head_width = .8, length_includes_head = True, linewidth = lw, color = 'red', alpha = .7)
                ax[i,1].set_xlabel('$x$ (km)')
                ax[i,1].set_ylabel('$y$ (km)')
                ax[i,1].set_title('Power grid flows (day)', size = 14, pad = 20)
                ax[i,1].set_xlim(xmin, xmax)
                ax[i,1].set_ylim(ymin, ymax)
                ax[i,1].set_aspect(1)
            else:
                ax[i,1].set_axis_off()

            if envLayer.load_ID is not None:
                if topo_bool:
                    ax[i,2].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
                edges = list(powergrid.edges())
                flow_vals = np.array([envLayer.flows_night[(i, j)] for i, j in edges])
                max_flow = np.max(np.abs(flow_vals)) + 1e-6
                for (ii, jj), f in zip(edges, flow_vals):
                    x1, y1 = node_coords[ii]
                    x2, y2 = node_coords[jj]
                    # Flip arrow if flow is negative
                    if f < 0:
                        x1, y1, x2, y2 = x2, y2, x1, y1
                        f = -f
                    lw = .5 + 4 * abs(f) / max_flow
                    ax[i,2].arrow(x1, y1, x2 - x1, y2 - y1, head_width = .8, length_includes_head = True, linewidth = lw, color = 'red', alpha = .7)
                ax[i,2].set_xlabel('$x$ (km)')
                ax[i,2].set_ylabel('$y$ (km)')
                ax[i,2].set_title('Power grid flows (night)', size = 14, pad = 20)
                ax[i,2].set_xlim(xmin, xmax)
                ax[i,2].set_ylim(ymin, ymax)
                ax[i,2].set_aspect(1)
            else:
                ax[i,2].set_axis_off()

        ## SOCIO-ECONOMIC LAYER ##
        if envLayer.ID == 'socioeco':
            IDs = IDs + '_socioeco'

            if topo_bool:
                ax[i,0].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.urb.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
            ax[i,0].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.O*1e-6, cmap = 'Reds', alpha = alpha)
            ax[i,0].set_xlabel('$x$ (km)')
            ax[i,0].set_ylabel('$y$ (km)')
            ax[i,0].set_title('SOCIOECO: Economic output $O$', size = 14, pad = 20)
            ax[i,0].set_xlim(xmin, xmax)
            ax[i,0].set_ylim(ymin, ymax)
            ax[i,0].set_aspect(1)

            if topo_bool:
                ax[i,1].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.urb.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
            ax[i,1].pcolormesh(envLayer.grid.xx, envLayer.grid.yy, envLayer.wealth_index, cmap = 'seismic', vmin = 0, vmax = 1, alpha = alpha)
            ax[i,1].set_xlabel('$x$ (km)')
            ax[i,1].set_ylabel('$y$ (km)')
            ax[i,1].set_title('Wealth index', size = 14, pad = 20)
            ax[i,1].set_xlim(xmin, xmax)
            ax[i,1].set_ylim(ymin, ymax)
            ax[i,1].set_aspect(1)

            if topo_bool:
                ax[i,2].contourf(envLayer.grid.xx, envLayer.grid.yy, ls.hillshade(envLayer.urb.topo.z, vert_exag=.1), cmap='gray', alpha = .5)
            ax[i,2].scatter(envLayer.hosp_coords[:,0], envLayer.hosp_coords[:,1], color = 'blue', marker = 's', label = 'hospital')
            ax[i,2].scatter(envLayer.pol_coords[:,0], envLayer.pol_coords[:,1], color = 'black', marker = '.', label = 'police')
            ax[i,2].scatter(envLayer.fire_coords[:,0], envLayer.fire_coords[:,1], color = 'red', marker = '+', label = 'fire sta.')
            ax[i,2].set_xlabel('$x$ (km)')
            ax[i,2].set_ylabel('$y$ (km)')
            ax[i,2].set_title('Public safety facilities', size = 14, pad = 20)
            ax[i,2].set_xlim(xmin, xmax)
            ax[i,2].set_ylim(ymin, ymax)
            ax[i,2].set_aspect(1)
            ax[i,2].legend(loc='upper right')


    fig.tight_layout()
    if file_ext != '-':
        plt.savefig('figs/envLayers' + IDs + '.' + file_ext)