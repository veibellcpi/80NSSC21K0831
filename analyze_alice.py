import logging
import os
from glob import glob

import numpy as np
import scipy as sp
from os import path
import spiceypy as spice
import xarray as xr

from astropy.io import fits
from scipy.signal import savgol_filter
from scipy.optimize import curve_fit
from scipy import interpolate
# from astropy.coordinates import cartesian_to_spherical

# from spectres import spectres
from spectrust import spectres_py as spectres

import matplotlib.pyplot as plt

from alice_config import get_conf_val
from pyslbh import get_lbh_for_fit

from pyauric import readview, readsyn, readstd, mapfilenames
from vmlr import MLR, convol_mat, expand_range, plot_fit_comp
# from pyALICE.external_helpers import fullprint
# from pyALICE.plot import *
from alice_simulator import alice_psf
from helperscripts import normalize


def load_alice_spice():
    """
    Load the latest version of each SPICE kernel relevant to ALICE.
    """

    count = spice.ktotal('ALL')
    if count < 5:
        spice_base = get_conf_val('spice_base')

        files = glob(f'{spice_base}*/*.*')
        get_files = ['merged_nhpc_2016_v003.bc', 'merged_nhpc_2015_v001.bc', 'merged_nhpc_2014_v001.bc',
                     'nh_lorri_wcs_v001.bc', 'heliospheric_v004u.tf', 'nh_soc_misc_v002.tf', 'nh_v220.tf',
                     'nh_alice_v200.ti', 'nh_lorri_v201.ti', 'naif0012.tls', 'nh_stars_kbo_centaur_v002.tpc',
                     'pck00010.tpc', 'new_horizons_1454.tsc', 'de418.bsp', 'nh_extras.bsp', 'nh_plu017.bsp',
                     'nh_recon_pluto_od122_v01.bsp']

        for file in files:
            if any(filename in file for filename in get_files):
                spice.furnsh(file)


def recenter_spectra(wavelength, spectra, center, width=10):
    centerloc = np.argmin(np.abs(wavelength - center))

    peakat = np.argmax(spectra[centerloc - width:centerloc + width])
    # bestpeakloc = np.argmin(np.abs(wavelength[peaks] - center))

    # shiftby = centerloc - peaks[bestpeakloc]
    shiftby = width - peakat

    return np.roll(spectra, shiftby)


def rescale_spectra(wavelength, spectra, center, width=10):
    centerloc = np.argmin(np.abs(wavelength - center))

    peakat = np.argmax(spectra[centerloc - width:centerloc + width])

    shiftby = (width - peakat)

    lyalphaloc = np.argmin(np.abs(wavelength - 1216))

    liney = [wavelength[centerloc - shiftby], wavelength[lyalphaloc]]
    linex = [centerloc, lyalphaloc]

    p = np.polyfit(linex, liney, 1)

    grid = np.arange(len(wavelength))
    newwave = grid * p[0] + p[1]

    return spectres(newwave, wavelength, spectra, verbose=False)


def adaptive_cross_correlation(spectra, template=None, wavelength=None, center=None):
    nwave, nspect = np.shape(spectra)
    lags = np.zeros(nspect)
    baserun = os.path.join(get_conf_val('auric_run_path'), 'provided','')

    if 0 in np.shape(spectra):
        return

    if wavelength is not None:
        if center is None:
            if spectra.ndim == 2:
                center = wavelength[np.nanargmax(spectra[:, 0])]
            else:
                center = wavelength[np.nanargmax(spectra[:])]
        icenter = np.argmin(abs(wavelength - center))
        width = 5

    if template is None:
        # template = spectra[:, 0]
        [zobs, _, _] = readview(baserun + 'view.inp')
        [zobs, _, _, wavesyn, _, _, tanalt, spect] = readsyn(baserun + 'merge.syn', radius=1188.0, zobs=zobs)
        template = spectres(wavelength, wavesyn, spect[:,0], verbose=False)
        psf = alice_psf(wavelength, disk=False)
        template = convol_mat(template, psf)

    for _ in range(2):
        x1 = template
        x1[np.isnan(x1)] = 0.
        for i in range(nspect):
            x2 = spectra[:, i]
            x2[np.isnan(x2)] = 0.

            if center is not None:
                x1back = x1
                x1 = normalize(x1[icenter - width:icenter + width])
                x2 = normalize(x2[icenter - width:icenter + width])

            corrs = sp.signal.correlate(x1, x2, mode='same')
            if center is not None:
                lags[i] = np.argmax(corrs) - width
                x1 = x1back
            else:
                lags[i] = np.argmax(corrs) - nwave / 2

            amount = nspect
            c = [float(i) / float(amount), 0.0, float(amount - i) / float(amount)]
            # plt.plot(wavelength, spectra[:, i], color=c)
            spectra[:, i] = np.roll(spectra[:, i], int(lags[i]))
        #     plt.plot(wavelength, spectra[:, i]+1., color=c)
        # plt.xlim([center-40, center+40])
        # plt.ylim([-0.1, 1.75])
        # plt.show()

        # print(lags)
        template = np.nanmean(spectra, axis=1)
        template = template / np.max(template)

    return (spectra, lags)


def find_center(x, et):
    # [ptarg, _] = spice.spkpos('PLUTO', et, 'IAU_PLUTO', 'CN+S', 'NEW_HORIZONS')
    [tanpt, tanalt, tandist, srfpnt, epoch, srfpnt_vec] = spice.tangpt('ELLIPSOID', 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                                       'TANGENT POINT', 'NEW_HORIZONS', 'NH_ALICE_AIRGLOW', x)
    # tandist = spice.vrel(ptarg, srfpnt_vec)
    tandist = spice.vnorm(srfpnt_vec)
    if tandist == 0:
        tandist = 1e13
    return tandist

def get_lya_ipm():
    """
    Just loads the LyA IPM data into variables and returns
    :return: wavelength, radiance, counts
    """
    lya_ipm = np.load(path.join(get_conf_val('combined_data_path'), 'lya_ipm.npz'))
    lya_ipm_wavelength = lya_ipm['wavelength']
    lya_ipm_counts = lya_ipm['counts']
    lya_ipm_rad = lya_ipm['radiance']

    return lya_ipm_wavelength, lya_ipm_rad, lya_ipm_counts


def get_abund_profile():
    abund_file = os.path.join(get_conf_val('misc_data_path'), 'nhpedp_0003', 'nh-p_psa-lorri_alice_rex-5-atmos-v1.0', 'data', 'atmoscomp', 'pocc-abund-pds.csv')
    tanalt, n2, n2err, n2qf, haze, hazeerr, hazeqf = np.genfromtxt(abund_file, unpack=1,
        skip_header=1, delimiter=',', usecols=(0, 1, 2, 3, 16, 17, 18))
    w = np.where((n2qf < 3) & (tanalt > 0))

    plt.plot(n2[w], tanalt[w])

    plt.xlim([0, 1e17])
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'Provided_N2_Profile.png'))
    plt.show()

    ignore = 1


def plot_alice_fov(eti, zoom=None):
    """
    Plot the ALICE field of view with planet highlighted based on time
    :param eti: time stamp for observation
    :param zoom: optional flag to zoom FOV plot
    """

    logging.debug(f'Plotting FOV at et {eti}')

    load_alice_spice()

    plutoid = spice.bodn2c('Pluto')
    nhid = spice.bodn2c('New Horizons')
    aliceid = -98101  # NH_ALICE_AIRGLOW

    et = spice.str2et(eti)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(aliceid, NCORNR)

    [ptarg, _] = spice.spkpos('PLUTO', et, 'NH_ALICE_AIRGLOW', 'CN+S', 'NEW_HORIZONS')
    [distance, ra, dec] = spice.recrad(ptarg)

    radpluto = 1188.300  # Radius of pluto for figuring out relative scale in km
    fovpluto = np.arctan(radpluto / distance)

    plt.plot(bounds[:, 1], bounds[:, 2])
    plt.xlim(expand_range(bounds[:, 1]))
    plt.ylim(expand_range(bounds[:, 2]))

    slits = np.linspace(min(bounds[:, 2]), max(bounds[:, 2]), 33)
    fov = [np.max(abs(bounds[:, 1])), np.min(abs(bounds[:, 1]))]

    for i in range(33):
        dvec = [-1., 0, slits[i]]
        [tanpt, tanalt, tandist, srfpnt, epoch, srfpnt_vec] = spice.tangpt('ELLIPSOID', 'PLUTO', et, 'IAU_PLUTO', 'CN+S', 'TANGENT POINT',
                                                                           'NEW_HORIZONS', frame, dvec)

        plt.text(0, slits[i], int(tanalt), fontsize='xx-small', clip_on=True)

        if i < 11:
            plt.plot([-1. * fov[0], fov[0]], [slits[i], slits[i]], color='orange')
        else:
            plt.plot([-1. * fov[1], fov[1]], [slits[i], slits[i]], color='orange')

    if ra > np.pi / 2:
        ra = np.pi - ra
    center = [ra, dec]

    if np.abs(ra) < 0.022 and np.abs(dec) < 0.06:
        diskinframe = 1

    pluto = plt.Circle(center, fovpluto, color='green')
    plt.gca().add_patch(pluto)

    newbounds = np.zeros((32, 3))
    newbounds[:, 0] = -1.0
    newbounds[:, 2] = np.linspace(np.min(bounds[:, 2]), np.max(bounds[:, 2]), 32)

    bounds = np.vstack((bounds, bounds[0, :]))
    plt.plot(bounds[:, 1], bounds[:, 2])

    plt.gca().set_aspect('equal')

    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)

    x = 1 * np.outer(np.cos(u), np.sin(v))
    y = 1 * np.outer(np.sin(u), np.sin(v))
    z = 1 * np.outer(np.ones(np.size(u)), np.cos(v))

    lat = 30. * np.pi / 180.
    lon = 30. * np.pi / 180.

    xp = np.cos(lat) * np.cos(lon) * x + np.sin(lat) * y + np.cos(lat) * np.sin(lon) * z
    yp = -1. * np.cos(lon) * np.sin(lat) * x + np.cos(lat) * y - np.sin(lat) * np.sin(lon) * z
    zp = -1. * np.sin(lon) * x + np.cos(lon) * z

    zoomlevel = 0.015
    zoomlevel = fovpluto
    if zoom is not None:
        if center is not None:
            plt.xlim([np.min((center[0] - zoomlevel, -0.02)), np.max((center[0] + zoomlevel, 0.02))])
            plt.ylim([np.min((center[1] - zoomlevel, -0.06)), np.max((center[1] + zoomlevel, 0.06))])
        else:
            plt.xlim([-zoomlevel, zoomlevel])
            plt.ylim([-zoomlevel, zoomlevel])

    plt.draw()


def plot_alice_fov_3d(eti):
    """
    Plot the ALICE field of view with planet highlighted based on time
    :param eti: time stamp for observation
    """

    load_alice_spice()

    plutoid = spice.bodn2c('Pluto')
    nhid = spice.bodn2c('New Horizons')
    aliceid = -98101  # NH_ALICE_AIRGLOW

    et = spice.str2et(eti)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(aliceid, NCORNR)

    [ptarg, _] = spice.spkpos('PLUTO', et, 'IAU_PLUTO', 'CN+S', 'NEW_HORIZONS')
    [distance, ra, dec] = spice.recrad(ptarg)

    radpluto = 1188.300  # Radius of pluto for figuring out relative scale in km
    fovpluto = np.arctan(radpluto / distance)

    plt.plot(bounds[:, 1], bounds[:, 2])
    plt.xlim(expand_range(bounds[:, 1]))
    plt.ylim(expand_range(bounds[:, 2]))

    # Do it brute force for now
    nx = 200
    ny = 200
    foundgrid = np.zeros((nx, ny))
    xgrid = np.linspace(min(bounds[:, 1]), max(bounds[:, 1]), nx)
    ygrid = np.linspace(min(bounds[:, 2]), max(bounds[:, 2]), ny)

    for i in range(xgrid.size):
        for j in range(ygrid.size):
            dvec = [-1., xgrid[i], ygrid[j]]
            with spice.no_found_check():
                [spoint, trgepc, srfvec, found] = spice.sincpt("Ellipsoid", 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                               'NEW_HORIZONS', frame, dvec)
                if found:
                    foundgrid[j, i] = found  # j, i because contour expects grid to be x columns and y rows

    plt.contour(xgrid, ygrid, foundgrid, 2)

    newbounds = np.zeros((32, 3))
    newbounds[:, 0] = -1.0
    newbounds[:, 2] = np.linspace(np.min(bounds[:, 2]), np.max(bounds[:, 2]), 32)

    bounds = np.vstack((bounds, bounds[0, :]))
    plt.plot(bounds[:, 1], bounds[:, 2])

    plt.draw()

    [spnt, _, srfvec] = spice.subpnt('Near point/ellipsoid', 'PLUTO', et, 'IAU_PLUTO', 'CN+S', 'NEW_HORIZONS')

    # p = path.Path(bounds[:, 1:2])
    # flags = p.contains(newbounds[:, 1:2])
    #
    # return flags


def planet_in_frame(eti):
    load_alice_spice()

    plutoid = spice.bodn2c('Pluto')
    nhid = spice.bodn2c('New Horizons')
    aliceid = -98101  # NH_ALICE_AIRGLOW

    et = spice.str2et(eti)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(aliceid, NCORNR)

    [ptarg, _] = spice.spkpos('PLUTO', et, 'IAU_PLUTO', 'CN+S', 'NEW_HORIZONS')

    # Need to transform from NEW_HORIZONS to NH_ALICE_AIRGLOW somehow, then check for boundary overlap

    plt.plot(bounds[:, 1], bounds[:, 2])

    # Do it brute force for now
    nx = 20
    ny = 32
    foundgrid = np.zeros((nx, ny))

    xgrid = np.linspace(min(bounds[:, 1]), max(bounds[:, 1]), nx)
    ygrid = np.linspace(min(bounds[:, 2]), max(bounds[:, 2]), ny)

    for i in range(xgrid.size):
        for j in range(ygrid.size):
            dvec = [-1., xgrid[i], ygrid[j]]
            with spice.no_found_check():
                [spoint, trgepc, srfvec, found] = spice.sincpt("Ellipsoid", 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                               'NEW_HORIZONS', frame, dvec)
                if found:
                    foundgrid[i, j] = found

    foundgrid = np.sum(foundgrid, axis=0)

    return foundgrid


def fov_geom(eti):
    load_alice_spice()

    plutoid = spice.bodn2c('Pluto')
    aliceid = -98101  # NH_ALICE_AIRGLOW

    et = spice.str2et(eti)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(aliceid, NCORNR)
    newbounds = np.zeros((32, 3))
    newbounds[:, 0] = -1.0
    newbounds[:, 2] = np.linspace(np.min(bounds[:, 2]), np.max(bounds[:, 2]), 32)

    targ = "PLUTO_BARYCENTER"  # body_center
    obs = "NEW_HORIZONS"  # sc_id
    ref = "IAU_PLUTO"  # body_frame

    [nradii, radii] = spice.bodvrd("PLUTO", 'RADII', 3)

    frame1 = "IAU_PLUTO"
    rotate = spice.pxform("NH_ALICE_AIRGLOW", frame1, et)

    FOV_GEOM = {'PHA': np.zeros(NCORNR),
                'SZA': np.zeros(NCORNR),
                'EMI': np.zeros(NCORNR),
                'ALT': np.zeros(NCORNR),
                'LAT': np.zeros(NCORNR),
                'LON': np.zeros(NCORNR),
                'LT': np.zeros(NCORNR),
                'LOOK': np.zeros(NCORNR)
                }

    FOV_TG = np.zeros((3, NCORNR))

    [spnt, _, srfvec] = spice.subpnt('Near point/ellipsoid', 'PLUTO', et, 'IAU_PLUTO', 'CN+S', 'NEW_HORIZONS')
    distance = spice.vnorm(srfvec)
    [sclon, sclat, scalt] = spice.recpgr('PLUTO', spnt, radii[0], (radii[0] - radii[2]) / radii[0])

    FOV_GEOM['SCDIST'] = distance
    FOV_GEOM['SCLAT'] = np.degrees(sclat)
    FOV_GEOM['SCLON'] = np.degrees(sclon)
    FOV_GEOM['SCALT'] = scalt


    # Boundary points of detector are all -1, left to right (fluctuating about 0), and vectors along the detector slit dimension
    # Easiest to just make a set of vectors for each detector row for determining view
    ny = 32
    ygrid = np.linspace(min(bounds[:, 2]), max(bounds[:, 2]), ny)

    for j in range(NCORNR):
        dvec = [-1., 0., ygrid[j]]
        with spice.no_found_check():
            [spoint, trgepc, srfvec, found] = spice.sincpt("Ellipsoid", 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                           'NEW_HORIZONS', frame, dvec)
            tanalt = 0.


        if not found:
            [tanpt, tanalt, sc_tanptdist, spoint, epoch, srfpnt_vec] = spice.tangpt('ELLIPSOID', 'PLUTO', et,
                                                                                    'IAU_PLUTO', 'CN+S',
                                                                                    'TANGENT POINT', 'NEW_HORIZONS',
                                                                                    frame, newbounds[j, :])

        [phase, solar, emissn] = spice.illum('PLUTO', et, 'CN+S', "NEW_HORIZONS", spoint)
        FOV_GEOM['PHA'][j] = phase * spice.dpr()
        FOV_GEOM['SZA'][j] = solar * spice.dpr()
        FOV_GEOM['EMI'][j] = emissn * spice.dpr()

        [radius, lon, lat] = spice.reclat(spoint)
        FOV_GEOM['LAT'][j] = lat * spice.dpr()
        FOV_GEOM['LON'][j] = lon * spice.dpr()

        [hour, minute, second, _, _] = spice.et2lst(et, plutoid, lon, 'PLANETOCENTRIC')
        FOV_GEOM['LT'][j] = hour + minute / 60. + second / 3600.

        FOV_GEOM['ALT'][j] = tanalt
        FOV_GEOM['LOOK'][j] = newbounds[j, 2]


        # if found:
        #     [phase, solar, emissn] = spice.illum('PLUTO', et, 'CN+S', "NEW_HORIZONS", spoint)
        #     FOV_GEOM['PHA'][j] = phase * spice.dpr()
        #     FOV_GEOM['SZA'][j] = solar * spice.dpr()
        #     FOV_GEOM['EMI'][j] = emissn * spice.dpr()
        #
        #     [radius, lon, lat] = spice.reclat(spoint)
        #     FOV_GEOM['LAT'][j] = lat * spice.dpr()
        #     FOV_GEOM['LON'][j] = lon * spice.dpr()
        #
        #     [hour, minute, second, _, _] = spice.et2lst(et, plutoid, lon, 'PLANETOCENTRIC')
        #     FOV_GEOM['LT'][j] = hour + minute / 60. + second / 3600.
        #
        #     FOV_GEOM['ALT'][j] = 0.
        #
        # else:
        #     [starg, ltime] = spice.spkezr(targ, et, ref, 'CN+S', obs)
        #     PLUTO_to_SC_TG = -starg
        #     linept = PLUTO_to_SC_TG[0:3]
        #
        #     [starg, ltime] = spice.spkezr("SUN", et, ref, 'CN+S', obs)
        #     PLUTO_to_SUN_TG = -starg
        #
        #     fov_vecs_r = spice.mxv(rotate, newbounds[j, :])
        #     FOV_TG[:, j] = fov_vecs_r
        #     linedr = FOV_TG[:, j].copy()
        #     [pnear, dist1] = spice.npedln(radii[0], radii[1], radii[2], linept, linedr)
        #
        #     [tanpt, tanalt, sc_tanptdist, srfpnt, epoch, srfpnt_vec] = spice.tangpt('ELLIPSOID', 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
        #                                                                             'TANGENT POINT', 'NEW_HORIZONS', frame, newbounds[j, :])
        #
        #     FOV_GEOM['PHA'][j] = spice.vsep(-linedr, PLUTO_to_SUN_TG[0:3]) * spice.dpr()
        #     FOV_GEOM['SZA'][j] = spice.vsep(pnear, PLUTO_to_SUN_TG[0:3]) * spice.dpr()
        #     FOV_GEOM['ALT'][j] = tanalt  # dist1
        #     FOV_GEOM['EMI'][j] = 90.
        #
        #     # Old method
        #     #[radius, lon, lat] = spice.reclat(pnear)
        #     # New method, basically made for this
        #     [radius, lon, lat] = spice.reclat(srfpnt)
        #     FOV_GEOM['LAT'][j] = lat * spice.dpr()
        #     FOV_GEOM['LON'][j] = lon * spice.dpr()
        #
        #
        #     [hour, minute, second, _, _] = spice.et2lst(et, plutoid, lon, 'PLANETOCENTRIC')
        #     FOV_GEOM['LT'][j] = hour + minute / 60. + second / 3600.

    # Create variable stating whether disk was centered in frame for pixel.
    FOV_GEOM['DISK'] = np.array([int(FOV_GEOM['ALT'][i] == 0) for i in range(FOV_GEOM['ALT'].size)])
    FOV_GEOM['LIMB'] = np.array([int(FOV_GEOM['ALT'][i] <= 2000) & int(FOV_GEOM['ALT'][i] > 0) for i in range(FOV_GEOM['ALT'].size)])

    return FOV_GEOM


def read_alice(filenames, rowselect=None, mean=None, uniform=None):
    ''' Read ALICE file '''
    # So single element list doesn't iterate characters instead
    filenames = filenames if isinstance(filenames, list) else [filenames]

    nfile = len(filenames)

    spectra = np.squeeze(np.zeros((nfile, 32, 1024)))
    counts = np.squeeze(np.zeros((nfile, 32, 1024)))
    error = np.squeeze(np.zeros((nfile, 32, 1024)))
    wavelength = np.squeeze(np.full((nfile, 32, 1024), np.nan))

    for i in range(nfile):
        file = filenames[i]
        countfile = file.replace('alice-3', 'alice-2').replace('_sci', '_eng')
        if not path.exists(file):
            print(f'File {file} does not exist')
            return

        logging.debug(f'Reading file {file}')
        f = fits.open(file)
        fc = fits.open(countfile)
        if nfile < 2:
            spectra[:, :] = f[0].data
            counts[:, :] = fc[0].data
            error[:, :] = f[1].data
            wavelength[:, :] = f[2].data
        else:
            spectra[i, :, :] = f[0].data
            counts[i, :, :] = fc[0].data
            error[i, :, :] = f[1].data
            wavelength[i, :, :] = f[2].data
        time = f[0].header['SPCUTCAL']
        obstype = f[0].header['SAPNAME']

        f.close()

    if uniform:
        new_wavelength = np.linspace(230, 2094, 1024)
        for row in range(32):
            spectra[row, :] = spectres(new_wavelength, wavelength[0,:], spectra[row, :], verbose=False)
            counts[row, :] = spectres(new_wavelength, wavelength[0,:], counts[row, :], verbose=False)
            error[row, :] = spectres(new_wavelength, wavelength[0,:], error[row, :], verbose=False)

        wavelength = new_wavelength

    return [wavelength, spectra, counts, error, time, obstype]


def average_alice(wavelength, spectra, counts, error, rowselect=None, ispectra=None, center=None):
    # So that len(rowselect) still succeeds
    if not isinstance(rowselect, list):
        rowselect = [rowselect]

    # If combining different rows from different files. Assumes ispectra is a 2D output of np.where()
    if ispectra is not None:
        nfile, nrow, nspect = wavelength.shape
        wavelength_ave = np.nanmean(np.nanmean(wavelength, axis=0), axis=0)
        interp_spect = np.zeros((len(wavelength_ave), len(ispectra[0])))
        interp_count = np.zeros((len(wavelength_ave), len(ispectra[0])))
        interp_error = np.zeros((len(wavelength_ave), len(ispectra[0])))
        for i in range(len(ispectra[0])):
            interp_spect[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   spectra[ispectra[0][i], ispectra[1][i], :], verbose=False)
            interp_count[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   counts[ispectra[0][i], ispectra[1][i], :], verbose=False)
            interp_error[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   error[ispectra[0][i], ispectra[1][i], :], verbose=False)

        # interp_spect = sp.signal.savgol_filter(interp_spect, 5, 1, axis=0)
        # (_, lags) = adaptive_cross_correlation(interp_spect, wavelength=wavelength_ave, center=center) # Doesn't need a return, is destructive

        # print(np.c_[ispectra[1][:], lags])

        # if center is not None:
        #     interp_spect[:, i] = rescale_spectra(wavelength_ave, interp_spect[:, i], center)
        #     interp_count[:, i] = rescale_spectra(wavelength_ave, interp_count[:, i], center)
        #     interp_error[:, i] = rescale_spectra(wavelength_ave, interp_error[:, i], center)

        spectra = np.nanmedian(interp_spect, axis=1)
        counts = np.nansum(interp_count, axis=1)
        # error = np.nanmedian(interp_error, axis=1)
        error = np.linalg.norm(interp_error, axis=1) / (len(interp_spect[0, :]))

    # If combining the same rows from different files
    elif wavelength.ndim == 3:
        nfiles, nrow, nspect = wavelength.shape
        wavelength_ave = np.nanmean(np.nanmean(wavelength, axis=0), axis=0)
        interp_spect = np.zeros((nfiles, len(wavelength_ave), len(ispectra[0])))
        interp_count = np.zeros((nfiles, len(wavelength_ave), len(ispectra[0])))
        interp_error = np.zeros((nfiles, len(wavelength_ave), len(ispectra[0])))
        for j in range(nfiles):
            for k in range(len([rowselect])):
                interp_spect[j, :, k] = spectres(wavelength_ave, wavelength[j, rowselect[k], :],
                                                          spectra[j, rowselect[k], :], verbose=False)
                interp_count[j, :, k] = spectres(wavelength_ave, wavelength[j, rowselect[k], :],
                                                          counts[j, rowselect[k], :], verbose=False)
                interp_error[j, :, k] = spectres(wavelength_ave, wavelength[j, rowselect[k], :],
                                                          error[j, rowselect[k], :], verbose=False)
        # spectra = np.nanmedian(np.nanmedian(interp_spect, axis=2), axis=0)
        spectra = np.nanmean(np.nanmean(interp_spect, axis=2), axis=0)
        counts = np.nansum(np.nansum(interp_count, axis=2), axis=0)
        error = np.linalg.norm(np.linalg.norm(interp_error, axis=2), axis=0) / np.sqrt(len(interp_spect[:, 0, :]))
        # error = np.nanmedian(np.nanmedian(interp_error, axis=2), axis=0)

    # If just averaging rows across a single file
    elif wavelength.ndim < 3:
        wavelength_ave = np.mean(wavelength, axis=0)
        interp_spect = wavelength_ave * 0.
        interp_count = wavelength_ave * 0.
        interp_error = wavelength_ave * 0.
        for k in range(len(rowselect)):
            interp_spect += spectres(wavelength_ave, wavelength[rowselect[k], :],
                                              spectra[rowselect[k], :], verbose=False)
            interp_count += spectres(wavelength_ave, wavelength[rowselect[k], :],
                                              counts[rowselect[k], :], verbose=False)
            interp_error += spectres(wavelength_ave, wavelength[rowselect[k], :],
                                              error[rowselect[k], :], verbose=False)
        spectra = interp_spect / len(rowselect)
        counts = interp_count / len(rowselect)
        error = interp_error / len(rowselect)

    return [wavelength_ave, spectra, counts, error]

def combine_spectra(slice_data, dimension, smooth=False, wavelet=None, roll=False):
    """
    Coadds spectra with proper uncertainty propogation
    :param slice_data: Xarray input with wavelength (in A), spectra (in R), and errors (in R)
    :param dimension: Dimension along which to coadd.
    :return:
    """
    from astropy.nddata import StdDevUncertainty
    from astropy.units import Unit
    from specutils import Spectrum1D

    spectra_list = []
    counts_list = []
    wavelength = slice_data.wavelength.values
    # dim_index = slice_data.dims.index(dimension)

    # Get mergesyn template to correlate things against
    baserun = os.path.join(get_conf_val('auric_run_path'), 'provided', '')
    [zobs, _, _] = readview(baserun + 'view.inp')
    [zobs, _, _, wavesyn, _, _, tanalt, spect] = readsyn(baserun + 'merge.syn', radius=1188.0, zobs=zobs)
    template = spectres(wavelength, wavesyn, spect[:, 0], verbose=False)
    center = 1490
    width = 3
    icenter = np.argmin(abs(wavelength - center))

    iback = np.argmin(abs(wavelength - 1458))


    for index in range(slice_data.spectra.sizes[dimension]):
        flux = np.squeeze(slice_data.spectra.isel({dimension: index}).values)
        counts = np.squeeze(slice_data.counts.isel({dimension: index}).values)
        error = np.squeeze(slice_data.errors.isel({dimension: index}).values)



        if np.sum(np.isfinite(flux)) == 0:
            continue

        if smooth:
            if wavelet == 'savgol' or wavelet is None:
                flux = sp.signal.savgol_filter(flux, 8, 1)
                counts = sp.signal.savgol_filter(counts, 8, 1)
            else:
                from test import wavelet_denoising
                flux = (flux + wavelet_denoising(flux, wavelet=wavelet)) / 2
                counts = (counts + wavelet_denoising(counts, wavelet=wavelet)) / 2
            #
        if roll:
            x1 = normalize(flux[icenter - width:icenter + width])
            x2 = normalize(template[icenter - width:icenter + width])
            corrs = sp.signal.correlate(x1, x2, mode='same')
            peak = np.argmax(x1) + icenter - width

            lags = -1*(peak - icenter)
            print(f'Rolling by {lags}')

            flux = np.roll(flux, int(lags))
            counts = np.roll(counts, int(lags))

        flux[np.where(np.isnan(flux))] = 0
        counts[np.where(np.isnan(counts))] = 0


        spectrumx = Spectrum1D(flux=flux * Unit('rayleigh'),
                               spectral_axis=wavelength * Unit('AA'),
                               uncertainty=StdDevUncertainty(error))
        spectra_list.append(spectrumx)
        counts_list.append(counts)

    coadded = sum(spectra_list)
    coadded_counts = np.nansum(counts_list, axis=0)

    coadded_wave = coadded.spectral_axis.value
    coadded_error = coadded.uncertainty.array.flatten()
    coadded = coadded.flux.value.flatten()

    # Remove background
    coadded = coadded - coadded[iback]*0.9
    coadded_counts = coadded_counts - coadded_counts[iback]*0.9

    # Ensure non-negative counts
    wback = np.where((coadded_wave < 1500) & (coadded_wave > 1350))[0]
    coadded = coadded - np.nanmin(coadded[wback])
    coadded_counts = coadded_counts - np.nanmin(coadded_counts[wback])

    return coadded_wave, coadded, coadded_error, coadded_counts


def comprehensive_absorber_correction(wavelength, spectrum):
    """Apply double Gaussian fitting to the inverted spectrum for absorber correction"""
    from scipy.optimize import curve_fit

    baseline = np.max(spectrum)
    inverted_spectrum = baseline - spectrum  # Now absorption dips become peaks

    def double_gaussian(x, amp1, center1, width1, amp2, center2, width2, offset):
        gaussian1 = amp1 * np.exp(-((x - center1) ** 2) / (2 * width1 ** 2))
        gaussian2 = amp2 * np.exp(-((x - center2) ** 2) / (2 * width2 ** 2))
        return gaussian1 + gaussian2 + offset

    def single_gaussian(x, amp1, center1, width1, offset):
        gaussian1 = amp1 * np.exp(-((x - center1) ** 2) / (2 * width1 ** 2))
        return gaussian1 + offset

    # First Gaussian around index 7 with width ~12
    center1_guess = np.argmin(np.abs(wavelength - 152)) #7
    width1_guess = 12
    amp1_guess = (np.max(inverted_spectrum) - np.min(inverted_spectrum)) * 0.5

    # Second Gaussian around index 30 with width ~20
    center2_guess = np.argmin(np.abs(wavelength - 154))
    # center2_guess = 30
    width2_guess = 20
    amp2_guess = (np.max(inverted_spectrum) - np.min(inverted_spectrum)) * 1

    offset_guess = np.min(inverted_spectrum)

    initial_params = [amp1_guess, center1_guess, width1_guess, amp2_guess, center2_guess, width2_guess, offset_guess]

    try:
        x_indices = np.arange(len(wavelength))
        fitted_params, _ = curve_fit(double_gaussian, x_indices, inverted_spectrum, p0=initial_params)
        # fitted_params[4] = 35
        # fitted_params[5] = 8

        fitted_double_gaussian = double_gaussian(x_indices, *fitted_params)

        # Convert Gaussian back to absorption profile (subtract from baseline)
        absorption_profile = baseline - fitted_double_gaussian

        # Apply correction by adding back the fitted absorption
        corrected_spectrum = spectrum + fitted_double_gaussian

        # Adjust sharp edge of co-added absorption
        initial_single_params = [amp1_guess, np.argmin(np.abs(wavelength - 157)), 4, offset_guess]
        fitted_single_params, _ = curve_fit(single_gaussian, x_indices, corrected_spectrum-np.nanmedian(corrected_spectrum), p0=initial_single_params)
        fitted_single_gaussian = single_gaussian(x_indices, *fitted_single_params)
        corrected_spectrum = corrected_spectrum - fitted_single_gaussian

        try:
            import pandas as pd
            from scipy.interpolate import interp1d
            ch4_data = pd.read_csv('CH4absorption.csv', header=None, names=['wavelength', 'transmission'])

            transmission_interp = interp1d(ch4_data['wavelength'], ch4_data['transmission'],
                                           bounds_error=False, fill_value=1.0, kind='linear')

            transmission_values = transmission_interp(wavelength)

            # Apply transmission correction: divide by transmission to recover absorbed intensity
            # Where transmission < 1, we're recovering lost intensity
            corrected_spectrum = corrected_spectrum / transmission_values
        except Exception as e:
            print(f"Warning: Error applying CH4 correction: {e}")

        # Correct back to left side
        # corrected_spectrum -= (corrected_spectrum[0] - spectrum[0])
        corrected_spectrum -= np.nanmin(corrected_spectrum)*0.9

        print(f"First Gaussian - Center: {fitted_params[1]:.1f} (index), Width: {fitted_params[2]:.1f} (indices), Amplitude: {fitted_params[0]:.3f}")
        print(f"Second Gaussian - Center: {fitted_params[4]:.1f} (index), Width: {fitted_params[5]:.1f} (indices), Amplitude: {fitted_params[3]:.3f}")
        print(f"Third Gaussian - Center: {fitted_single_params[1]:.1f} (index), Width: {fitted_single_params[2]:.1f} (indices), Amplitude: {fitted_single_params[0]:.3f}")
        print(f"Baseline value: {baseline:.3f}")

        return corrected_spectrum, {
            'fitted_params': fitted_params,
            'absorption_profile': absorption_profile,
            'inverted_spectrum': inverted_spectrum,
            'fitted_double_gaussian': fitted_double_gaussian,
            'baseline': baseline,
            'gaussian1_params': fitted_params[0:3],  # amp1, center1, width1
            'gaussian2_params': fitted_params[3:6],  # amp2, center2, width2
            'offset': fitted_params[6]
        }

    except Exception as e:
        print(f"Double Gaussian fitting failed: {e}")
        return spectrum, {'error': str(e)}


def fit_alice(wavein, wavefit, spectfit, mask_in, basedir=None, properror=None, disk=False, params=None, plot=False):
    ''' Do MLR fit of ALICE spectrum '''
    logging.debug('Running ALICE MLR fit')
    if basedir is None:
        basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    psf = alice_psf(wavefit, disk=disk)

    if params is not None:
        dispersion = params[0]
        linear_slope = params[1]
        linear_intercept = params[2]
    else:
        dispersion = None
        linear_slope = None
        linear_intercept = None

    background = np.nanmin(spectfit[np.where((wavefit < 1500) & (wavefit > 1350))])*0.9
    spectfit -= background

    region_mask = (wavefit >= 1460) & (wavefit <= 1620)
    wave_region = wavefit[region_mask]
    spect_region = spectfit[region_mask]

    corrected_spectrum, diagnostics = comprehensive_absorber_correction(wave_region, spect_region)



    # Update original spectrum
    spectfit_corrected = spectfit.copy()
    spectfit_corrected[region_mask] = corrected_spectrum
    if 1:
        see_spec = np.genfromtxt(f'{get_conf_val("misc_data_path")}see_steffl_digitized.csv', delimiter=',', skip_header=1)
        see_spec_interp = spectres(wavefit, see_spec[:,0], see_spec[:,1])
        plt.plot(wavefit/10, spectfit + [i*20 for i in see_spec_interp], label='Observation')
        # plt.plot(wavefit, spectfit, linestyle='dashed', label='Solar correction')
        plt.plot(wavefit/10, spectfit_corrected, label='Correction (solar and absorption)')
        plt.xlim([137, 161])
        plt.ylim([0, 6])
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Intensity')
        plt.legend()
        plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'SEE_adjustment.png'))

    spectfit = spectfit_corrected


#mask_out=[1520, 1590]
    mymlr = MLR(wavein, wavefit, spectfit, psf, mask_in=mask_in, properror=properror, dispersion=dispersion, scale_slope=linear_slope, scale_intercept=linear_intercept)
    namevec = []

    files = (
        glob(f'{basedir}co_4pg.syn')
        # + glob(f'{basedir}n2_vk.syn')
    )
    for file in files:
        [wavesyn, spectsyn, _, _] = readstd(file)
        mymlr.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn))
        namevec.append(mapfilenames(file))

    buildint, lbhnamevec = get_lbh_for_fit(293, wavein, population_in=None, per_level=False)
    mymlr.add_X_rows_offgrid(wavein, buildint)
    namevec.extend(lbhnamevec)

    # lines = {"O I 1304": [[1304.0, 100], [1305.0, 200]], "C I 1931": 1931.0, "UK 1293.5": 1293.5}
    lines = {"N I 149.3": [[1492.6, 700], [1492.8, 490], [1494.7, 640]],
             'C I 115.8': [[1157.91, 1158.03, 1158.11], [13, 19, 11]],
             'C I 143.2': [[1431.6, 1432.11, 1432.53], [36, 44, 34]],
             'C I 119.5': [[1194.68, 1197.87, 1198.24], [70, 26, 17]],
             'C I 156.1': [[1561.44, 1560.68, 1560.31, 1561.34, 1560.71, 1561.37], [40, 40, 15, 10, 40, 3]],
             'C II 133.5': [[1335.7, 1334.5, 1335.6], [300, 150, 30]],
             'C I 165.7': [[1657.0, 1657.4, 1658.1, 1657.9, 1656.3, 1656.9], [30, 12, 15, 12, 15, 12]],
             'C 126.1': 1261.,
             'C 127.8': 1278.,
             'C 132.9': 1329.,
             'C I 146.3': 1463.,
             'C I 154.3': 1543.,
             'C I 119.3': 1193.,
             'C I 145.9': 1459.,
             'C I 148.0': 1480.,
             'C I 151.1': 1511.,
             'C I 159.1': 1591.,
             'C I 160.2': 1602.,
             'H I 102.6': 1025.73,
             'CH4': [[1025.73, 1215.67, 1657.9], [6.837, 56.73, 5.47]]  # From AURIC run column emission rates
             }

    lines = {"N I 149.3": [[1492.6, 700], [1492.8, 490], [1494.7, 640]], # Steffl
             'N I 120.0': 120.0, # Steffl
             'H I 102.6': 1025.73, # Steffl
             'C I 156.1': [[1561.44, 1560.68, 1560.31, 1561.34, 1560.71, 1561.37], [40, 40, 15, 10, 40, 3]],
             'CH4': [[1025.73, 1215.67, 1657.9], [6.837, 56.73, 5.47]]  # From AURIC run column emission rates

    }
    mymlr.add_sources(lines)
    namevec.extend(list(lines.keys()))

    # df = 23
    # x = wavein - mask_in[0]
    # lya_chi = chi2.pdf(x, df)
    # mymlr.add_X_rows_offgrid(wavein, lya_chi)
    # namevec.append('Lya Wing Chi2')

    # lya = np.loadtxt('lya_template.csv', delimiter=',')
    # mymlr.add_X_rows_offgrid(lya[:,0], lya[:,1])
    # namevec.append('Lyman Alpha')
    #
    # lya[np.where((lya[:,0] > 1178) & (lya[:,0] < 1252)),1] = 0.
    # lya[np.where((lya[:, 0] > 1178) & (lya[:, 0] < 1265)), 1] = 0.
    # mymlr.add_X_rows_offgrid(lya[:, 0], lya[:, 1])
    # namevec.append('Lyman Alpha Wings')
    #
    # calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    # wave, cal = np.genfromtxt(calfile, unpack=1)
    # mymlr.add_X_rows_offgrid(wave, cal)
    # namevec.append('Cal Wings')

    # gcalfile = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
    # wave_gc, gc = np.genfromtxt(gcalfile, unpack=1, delimiter=',')
    # cal_gc = spectres(wave_gc, wave, cal, verbose=False)
    # gc *= cal_gc
    # gc[np.where(cal < 0.0)] = 0.0
    # gc[np.where((wave_gc > 1178) & (wave_gc < 1260))] = 0.
    # mymlr.add_X_rows_offgrid(wave_gc, gc)
    # namevec.append('LyA GC Wings')

    # supporting_path = get_conf_val("combined_data_path")
    # lya_ipm = np.load(os.path.join(supporting_path, 'lya_ipm.npz'))
    # lya_ipm_wavelength = lya_ipm['wavelength']
    # lya_ipm_counts = lya_ipm['counts']
    # mymlr.add_X_rows_offgrid(lya_ipm_wavelength[15, :], lya_ipm_counts[15, :])
    # namevec.append('LyA IPM')

    # see_spec = xr.open_mfdataset(f'{get_conf_val("misc_data_path")}see__L3_2015195_012_01.ncdf',
    #                              data_vars=['line', 'sp'])
    # mymlr.add_X_rows_offgrid(see_spec['SP.WAVE'].values[0] * 10., see_spec['SP.FLUX'].values[0])
    # namevec.append('SEE')

    # see_spec = np.genfromtxt(f'{get_conf_val("misc_data_path")}see_steffl_digitized.csv', delimiter=',', skip_header=1)
    # mymlr.add_X_rows_offgrid(see_spec[:,0], see_spec[:,1]) #-5?
    # # Deconvolve with richardson lucy?
    # namevec.append('SEE')


    # mymlr.add_constant_term()
    # namevec.extend(['Constant'])

    # mymlr.add_poly_term()
    # namevec.extend(['Poly Background'])

    mymlr.mlr_fit()

    [coef, corr, sigma, X, fit, _] = mymlr.get_results()

    if plot:
        plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec,
                      labels=['Observed', 'Fit'],
                      legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'},
                      title='Coadded Spectra',
                      xrange=mask_in, dataerror=properror, plotdir=os.path.join(get_conf_val("plot_path"), 'Misc'), addresiduals=True)

    return [coef, corr, sigma, X, fit, namevec]




