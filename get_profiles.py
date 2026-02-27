import os

import numpy as np
import logging
import spectres

from alice_config import get_conf_val
from analyze_alice import fit_alice
from get_observations import get_obs_by_type
from pyauric import readstd


def get_profile_spectra_by_obstype(obstype=None, rowselect=None, alt_centers=None, alt_width=None, debug_plot=None):
    """
    Gets observations at a range of altitudes and combines into a profile of full spectra
    :param obstype: string corresponding to observation type
    :param rowselect: which detector rows to include
    :param alt_centers: altitude bin centers for profile
    :param alt_width: width of altitude bins
    :param debug_plot: Flag for plotting debug information
    :return: [wavelengths, spectras, counts, errors, alt_centers, nspectras]
    """

    if alt_centers is None:
        alt_centers = range(100, 2100, 200)

    nalts = len(alt_centers)

    wavelengths = None

    for i in range(0, nalts):
        [wavelength, spectra, count, error, ispectra] = get_obs_by_type(obstype=obstype, alt=alt_centers[i], alt_width=alt_width, mean=True,
                                                                        rowselect=rowselect, debug_plot=debug_plot)

        if wavelength is None:
            continue

        if wavelengths is None:
            wavelengths = np.full((nalts, len(wavelength)), np.nan)
            spectras = np.full((nalts, len(wavelength)), np.nan)
            counts = np.full((nalts, len(wavelength)), np.nan)
            errors = np.full((nalts, len(wavelength)), np.nan)
            nspectras = np.full((nalts), np.nan)

        wavelengths[i, :] = wavelength
        spectras[i, :] = spectra
        counts[i, :] = count
        errors[i, :] = error
        nspectras[i] = len(ispectra[0])

    return [wavelengths, spectras, counts, errors, alt_centers, nspectras]


def get_profile_fits_by_obstype(obstype='PC_Airglow_Appr_4', rowselect=range(1, 17), alt_range=[0, 2000], alt_step=100,
                                mask_in=[1350, 1600]):
    """
    Takes spectra across altitude range and makes fits for each one
    :param obstype: string corresponding to observation type
    :param rowselect: which detector rows to include
    :param alt_range: altitude bin centers for profile, or two element [start, top]
    :param alt_step: bin width, or step size for range
    :param mask_in: wavelength limits for fit
    :return: [fits, obs, Xs, coefs, corrs, sigmas, namevec]
    """

    if len(alt_range) == 2:
        alt_range = range(alt_range[0], alt_range[1], alt_step)

    nalts = len(alt_range)

    fits = None

    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, _, _, _] = readstd(basedir + 'co_4pg.syn')
    wavein = wave4PG

    for i in range(0, nalts):
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, rowselect=rowselect, alt=alt_range[i],
                                                                         alt_width=alt_step)
        ob = counts

        [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavelength, ob, mask_in, properror=error)

        print(alt_range[i], ' - ', coef)

        if fits is None:
            fits = np.full((nalts, len(wavelength)), np.nan)
            obs = np.full((nalts, len(wavelength)), np.nan)
            Xs = np.full((nalts, len(wavelength), len(namevec)), np.nan)
            coefs = np.full((nalts, len(namevec)), np.nan)
            corrs = np.full((nalts), np.nan)
            sigmas = np.full((nalts, len(namevec)), np.nan)

        fits[i, :] = fit
        obs[i, :] = ob
        Xs[i, :, :] = X
        coefs[i, :] = coef
        corrs[i] = corr
        sigmas[i, :] = sigma

    return [fits, obs, Xs, coefs, corrs, sigmas, namevec]


def get_profile_bandpass(wavelengths, spectra, error, bandpass=None):
    """
    Takes profile of spectra and integrates over a given bandpass
    :param wavelengths: wavelength array [nalt x nspec]
    :param spectra: spectral array [nalt x nspec]
    :param error: error array [nalt x nspec]
    :param bandpass: Wavelength limits to integrate between (inclusive)
    :return: [wavelength_base, profile, profile_error]
    """

    if bandpass is None:
        bandpass = [0, 10000]
    assert len(bandpass) == 2, 'Bandpass needs min and max'

    [nalt, nbin] = np.shape(wavelengths)

    profile = np.zeros((nalt))
    profile_error = np.zeros((nalt))
    wavelength_base = wavelengths[0, :]

    w = np.where((wavelength_base >= bandpass[0]) & (wavelength_base <= bandpass[1]))
    for i in range(0, nalt):
        interp_spect = spectres.spectres(wavelength_base, wavelengths[i, :], spectra[i, :], verbose=False)
        interp_err = spectres.spectres(wavelength_base, wavelengths[i, :], error[i, :], verbose=False)
        profile[i] = np.trapz(interp_spect[w], wavelength_base[w])
        profile_error[i] = np.trapz(interp_err[w], wavelength_base[w])

    return [wavelength_base, profile, profile_error]