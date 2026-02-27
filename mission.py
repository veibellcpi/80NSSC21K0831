import logging
from glob import glob
import numpy as np
import scipy as sp
from os import path, remove, pathsep, sep
import shelve
from astropy.io import fits
import re

from sklearn.linear_model import LinearRegression

# from spectrust import spectres_py as spectres
from spectres import spectres
from tqdm import tqdm
import spiceypy as spice
import xarray as xr

from external_helpers import *
import analyze_alice
from alice_config import get_conf_val, InputError

logger = logging.getLogger(__name__)


def get_mission_params(obstype=None):
    """
    Get arrays of mission parameters, optionally filtering by observation type
    :param obstype: Observation type
    :return: obstypes, ALTs, SZAs, rows
    """
    alice_data = load_full_mission(obstype)
    obstypes = alice_data['obstypes']
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']

    # If it's a single file
    if ALTs.ndim == 1:
        ALTs = ALTs[np.newaxis, :]
        SZAs = SZAs[np.newaxis, :]

    if isinstance(obstype, str):
        ispectra = np.where(obstypes == obstype)
        rows = ispectra[1]
    else:
        rows = []

    return obstypes, ALTs, SZAs, rows


def make_mission_variables(regen=None):
    """
    Make full shelf file for whole mission. Obsoleted by xarray variant
    :param regen: Flag to regenerate shelf file if cached version exists
    """
    filebase = get_conf_val('observation_path')

    files = glob(f'{filebase}*2015*{pathsep}*.fit')
    nfile = len(files)
    if nfile < 1:
        logger.error('Did not find files to ingest')
        raise InputError

    logging.info(f"Making full mission shelf file using {nfile} files")

    wavelengths = np.zeros((nfile, 32, 1024))
    spectras = np.zeros((nfile, 32, 1024))
    counts = np.zeros((nfile, 32, 1024))
    errors = np.zeros((nfile, 32, 1024))
    times = []
    obstypes = []
    FOV_GEOMs = [dict() for j in range(nfile)]

    i = 0
    for i in tqdm(range(len(files))):
        [wavelength, spectra, count, error, time, obstype] = analyze_alice.read_alice(files[i])
        FOV_GEOMs[i] = analyze_alice.fov_geom(time)

        wavelengths[i, :, :] = wavelength
        spectras[i, :, :] = spectra
        counts[i, :, :] = count
        errors[i, :, :] = error
        times.append(time)
        obstypes.append(obstype)

    nbin = np.shape(spectra)[0]
    shelf_file = f'{get_conf_val("combined_data_path")}alice_data.shelf'
    if regen:
        if path.exists(shelf_file + '.dat'):
            remove(shelf_file + '.dat')
        if path.exists(shelf_file + '.bak'):
            remove(shelf_file + '.bak')
        if path.exists(shelf_file + '.dir'):
            remove(shelf_file + '.dir')
        if path.exists(shelf_file):
            remove(shelf_file)

    with shelve.open(shelf_file) as alice_data:
        alice_data['wavelength'] = wavelengths
        alice_data['spectra'] = spectras
        alice_data['counts'] = counts
        alice_data['error'] = errors
        alice_data['time'] = np.transpose(np.tile(times, (nbin, 1)))
        alice_data['time_et'] = np.transpose(np.tile(spice.str2et(times), (nbin, 1)))
        alice_data['obstypes'] = np.transpose(np.tile(obstypes, (nbin, 1)))
        for key, val in FOV_GEOMs[0].items():
            for i in range(len(FOV_GEOMs)):
                if key in alice_data.keys():
                    alice_data[key] = np.vstack((alice_data[key], FOV_GEOMs[i][key]))
                else:
                    alice_data[key] = [FOV_GEOMs[i][key]]


def load_full_mission(obstype=None):
    """
    Load full mission shelf file. Obsoleted by xarray variant
    :param obstype: Observation type
    :return: Dictionary of observational data
    """
    if obstype is not None and isinstance(obstype, str):
        shelf_file = f'{get_conf_val("combined_data_path")}obstype_shelf{pathsep}{obstype}.shelf'

        # Fall back to general file
        if not path.exists(shelf_file + '.dat') and not path.exists(shelf_file):
            logging.debug(f'File {shelf_file} does not exist, falling back to general file.')
            shelf_file = f'{get_conf_val("combined_data_path")}alice_data.shelf'
    else:
        shelf_file = f'{get_conf_val("combined_data_path")}alice_data.shelf'

    if not path.exists(shelf_file + '.dat') and not path.exists(shelf_file):
        logging.error(f'File {shelf_file} does not exist')
        return

    alice_data = flatten(shelve.open(shelf_file, flag='r'))
    return alice_data

def load_full_mission_xarray(obstype=None):
    """
    Load full mission shelf as an xarray
    :param obstype: Observation type
    :return: xarray object of observation data
    """
    if obstype is not None and isinstance(obstype, str):
        shelf_file = f'{get_conf_val("combined_data_path")}obstype_shelf{pathsep}{obstype}.nc'

        # Fall back to general file
        if not path.exists(shelf_file):
            logging.debug(f'File {shelf_file} does not exist, falling back to general file.')
            shelf_file = f'{get_conf_val("combined_data_path")}full_mission.nc'
    else:
        shelf_file = f'{get_conf_val("combined_data_path")}full_mission.nc'

    if not path.exists(shelf_file + '.dat') and not path.exists(shelf_file):
        logging.error(f'File {shelf_file} does not exist')
        return

    alice_data = xr.open_mfdataset(shelf_file)
    return alice_data

def derive_lyman_alpha():
    """
    Derives the lyman alpha template for each detector row by co-adding all observations
    for the row from PC_AIRGLOW_140 to _169, as described in Steffl 2020
    :return: wavelength, radiance
    """
    alice_data = load_full_mission()

    obstypes = alice_data['obstypes']
    w = list(map(lambda x: bool(re.match(r'PC_AIRGLOW_1[4-6].*', str(x[0]))), obstypes))
    wt = np.where(w)[0]
    radiance = None
    counts = None

    for i in tqdm(wt):
        if radiance is None:
            wavelengthbase = alice_data['wavelength'][i, :, :]
            radiance = alice_data['spectra'][i, :, :] ** 2
            counts = alice_data['counts'][i, :, :]
        else:
            for j in range(len(alice_data['wavelength'][0, :, 0])):
                wavelengthi = alice_data['wavelength'][i, j, :]
                counts[j, :] += spectres(wavelengthbase[j, :], wavelengthi, alice_data['counts'][i, j, :], verbose=False)
                radiance[j, :] += spectres(wavelengthbase[j, :], wavelengthi, alice_data['spectra'][i, j, :], verbose=False) ** 2

                # plt.plot(wavelengthi, alice_data['spectra'][i, j, :])
            ignore = 1
            # radiance += alice_data['spectra'][i, 16, :]

    radiance = np.sqrt(radiance)
    np.savez(path.join(get_conf_val('combined_data_path'), 'lya_ipm.npz'), wavelength=wavelengthbase, radiance=radiance, counts=counts)

    return [wavelengthbase, radiance, counts]

def get_dark_frames():
    """
    Gets dark frames from calibration data
    :return: wavelength, dark spectra in counts
    """
    file = f'{get_conf_val("calibration_path")}pa_dark_002.fit'
    f = fits.open(file)
    dark = f[0].data
    file = f'{get_conf_val("calibration_path")}pa_wave_002.fit'
    f = fits.open(file)
    wave = f[0].data

    return wave, dark


def preprocess_spectra(wavelength, spectra, count, fov_geom, see_spec_interp):

    whigh = np.argmin(np.abs(wavelength - 1700))
    wlow = np.argmin(np.abs(wavelength - 1540))
    nrow = np.shape(spectra)[0]

    # dark_wave_orig, dark_counts_orig = get_dark_frames()
    lya_wave_orig, lya_spectra_orig, lya_counts_orig = analyze_alice.get_lya_ipm()

    spectra[np.where(np.isnan(spectra))] = 0


    for row in range(nrow):
        # Remove dark frame counts after calibrating to radiance
        # dark_counts = spectres(wavelength, dark_wave_orig, dark_counts_orig[row, :], verbose=False)
        # spectra[row, :] -= dark_counts * (spectra[row, :] / count[row, :])

        # Remove LyA
        lya_spec_interp = np.array(spectres(wavelength, lya_wave_orig[row, :], lya_spectra_orig[row, :], verbose=False))
        w = np.where((wavelength > 1200) & (wavelength < 1220))
        currad = sp.signal.savgol_filter(spectra[row, :], 5, 1)
        regress_model = LinearRegression().fit(lya_spec_interp[w].reshape(-1, 1), currad[w])
        fit_lya = lya_spec_interp * regress_model.coef_  # regress_model.predict(see_spec_interp.reshape(-1,1))
        spectra[row, :] -= fit_lya

        # Steffl section 3, bleedover from row 15 beyond 1570 A
        if row == 16:
            w = np.where(wavelength > 1570)
            spectra[row, w] += spectra[15, w]
            count[row, w] += count[15, w]

        # Remove SEE spectra scaled as a fit by 1400-1700 nm to alleviate some of the spectral smile caused by reflected solar radiance
        # Note SEE spectra is measured at 1AU so some scaling is necessary regardless, but this will skip manually finding the appropriate surface reflectance value.
        # This keeps the scaling relevant to the part of the detector we're looking at, rather than, say, LyA with a unique detector coating
        # if fov_geom['DISK'][row]:
        #     currad = sp.signal.savgol_filter(spectra[row, :], 5, 1)
        #     w = np.where((wavelength > 1400) & (wavelength < 1700))
        #     see_spec_interp = np.array(spectres(wavelength, see_spec['SP.WAVE'].values[0] * 10., see_spec['SP.FLUX'].values[0],
        #                            verbose=False))
        #
        #     regress_model = LinearRegression().fit(see_spec_interp[w].reshape(-1, 1), currad[w])
        #     fit_see = see_spec_interp * regress_model.coef_  # regress_model.predict(see_spec_interp.reshape(-1,1))
        #     spectra[row, :] -= fit_see

        currad = sp.signal.savgol_filter(spectra[row, :], 5, 1)


        regress_model = LinearRegression().fit(see_spec_interp[w].reshape(-1, 1), currad[w])
        fit_see = see_spec_interp * regress_model.coef_  # regress_model.predict(see_spec_interp.reshape(-1,1))
        print(f'Scaling SEE spectra by {regress_model.coef_}')
        spectra[row, :] -= fit_see

        # Make sure radiance hasn't gone negative in region of interest (LyA wings can go negative with this method)
        w = np.where((wavelength > 1400) & (wavelength < 1700))
        if np.nanmin(spectra[row, w]) < 0:
            logger.debug(f'Radiance in row {row} has gone negative')
            spectra[row, :] += np.abs(np.nanmin(spectra[row, w]))
    return spectra, count

def make_mission_variables_per_obstype_xarray():
    filebase = get_conf_val("observation_path")
    files = glob(f'{filebase}*20150714_02991*{sep}*.fit') #20150714_029915 for just Appr4
    nfile = len(files)
    if nfile < 1:
        logger.error('Did not find files to ingest')
        raise InputError

    # ds = xr.Dataset()
    ds_list = []

    # Load here for speedup
    see_spec = xr.open_mfdataset(f'{get_conf_val("misc_data_path")}see__L3_2015195_012_01.ncdf',
                                 data_vars=['line', 'sp'])
    see_spec = np.genfromtxt(f'{get_conf_val("misc_data_path")}see_steffl_digitized.csv', delimiter=',',
                             skip_header=1)


    for file in tqdm(files):
        wavelength, spectra, count, error, time, obstype = analyze_alice.read_alice(file, uniform=True)
        fov_geom = analyze_alice.fov_geom(time)
        w = np.where((wavelength > 1400) & (wavelength < 1700))
        see_spec_interp = np.array(spectres(wavelength, see_spec[:, 0]-5,  see_spec[:, 1],
                                            verbose=False))

        if obstype == 'PC_Airglow_Appr_4':
            ignore=1

        spectra, count = preprocess_spectra(wavelength, spectra, count, fov_geom, see_spec_interp)


        ds_file = xr.Dataset({
            'wavelength': (['wavelength'], wavelength), # Wavelength is row independent
            'spectra': (['detector_row', 'wavelength'], spectra),
            'counts': (['detector_row', 'wavelength'], count),
            'errors': (['detector_row', 'wavelength'], error),
            'time': np.array([time]),
            'obstype': (('time'), np.array([obstype])),
            'detector_row': np.arange(32),
        })

        for key, val in fov_geom.items():
            if np.size(val) > 1:
                ds_file[key] = (('detector_row'), val)
            else:
                ds_file[key] = val

        ds_list.append(ds_file)

    ds = xr.concat(ds_list, dim='time')

    ds.to_netcdf(f'{get_conf_val("combined_data_path")}full_mission.nc')
    ds_grouped = ds.groupby('obstype')
    print('Done with main file. Writing grouped obs files')

    for obs, ds_obs in ds_grouped:
        output_file = f'{get_conf_val("combined_data_path")}obstype_shelf{pathsep}{obs}.nc'
        ds_obs.to_netcdf(output_file)

    return ds


if __name__ == '__main__':
    xarray = make_mission_variables_per_obstype_xarray()

