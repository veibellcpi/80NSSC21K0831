from analyze_alice import *
from alice_simulator import *
from get_observations import get_obs_by_type
from pyauric import *
from vmlr import MLR
from vmlr.plot_spectra import *

import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
from glob import glob
from scipy.stats import chi2


def fit_airglow(mask_in=[1250, 1500], debug=None, center=None, obstype='PC_Airglow_Appr_4', xrange=None, alt=1500, alt_width=1000, rowselect=range(10,16)):
    logging.debug('Fitting general airglow of type {} across {} at alt {}'.format(obstype, mask_in, alt))


    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, rowselect=rowselect, alt=alt,
                                                                     alt_width=alt_width, center=center)

    wavein = np.arange(400, 2000)  # wave4PG

    wavefit = wavelength
    usecounts = 0
    if usecounts:
        spectfit = counts
        error = error / spectra * counts
    else:
        spectfit = spectra

    errorfit = error

    # Rebin to double resolution
    wavenew = np.arange(wavefit[0], wavefit[-1], (wavefit[1]-wavefit[0])*1.0)
    spectfit = spectres.spectres(wavenew, wavefit, spectfit, verbose=False)
    errorfit = spectres.spectres(wavenew, wavefit, errorfit, verbose=False)
    wavefit = wavenew

    w = np.where((wavefit < mask_in[1]) & (wavefit > mask_in[0]))
    errorfit *= (1. - np.nanmin(spectfit[w]) / np.nanmax(spectfit[w]))
    spectfit -= np.min(spectfit[w])

    [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavefit, spectfit, mask_in, properror=errorfit)
    logging.info(f'Correlation of {obstype} fit from {mask_in[0]}-{mask_in[1]} at alt {alt}: {corr}')

    # plot_fit(wavefit, spectfit, wavefit, fit)
    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'}, title='{} - {} obs'.format(obstype, len(ispectra[0])),
                  dataerror=errorfit, xrange=xrange)

def fit_limb_airglow(mask_in=[1250, 1500], debug=None, center=None, obstype='PC_Airglow_Appr_4', xrange=None):
    logging.debug('Fitting limb airglow of type {} across {}'.format(obstype, mask_in))

    if obstype == 'PC_Airglow_Appr_4':
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, rowselect=range(6, 16), alt=450,
                                                                         alt_width=1000, center=1493)

    elif obstype == 'P_Alice_Airglow_Held_1Dump':
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, alt=1500,
                                                                         alt_width=400, rowselect=range(10, 17), debug_plot=True, center=center)

    elif obstype == 'P_LEISA_Alice_1a_AH':
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, alt=1500,
                                                                         alt_width=400, rowselect=range(10, 17), debug_plot=True, center=center)

    elif obstype == 'P_LEISA_Alice_2b_AH':
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, alt=1500,
                                                                         alt_width=400, rowselect=range(10, 17), debug_plot=True, center=center)

    elif obstype == 'P_LEISA_HiResDump':
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, alt=800,
                                                                         alt_width=1600, rowselect=range(5, 17), debug_plot=True,
                                                                         center=center)
    else:
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=1, alt=1500,
                                                                         alt_width=800, rowselect=range(10, 17), debug_plot=True,
                                                                         center=center)


    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, CO4PG, _, _] = readstd(basedir + 'co_4pg.syn')

    wavein = np.arange(400, 2000)  # wave4PG

    wavefit = wavelength
    usecounts = 0
    if usecounts:
        spectfit = counts
        error = error / spectra * counts
    else:
        spectfit = spectra

    errorfit = error

    # Rebin to double resolution
    wavenew = np.arange(wavefit[0], wavefit[-1], (wavefit[1]-wavefit[0])*1.0)
    spectfit = spectres.spectres(wavenew, wavefit, spectfit)
    errorfit = spectres.spectres(wavenew, wavefit, errorfit)
    wavefit = wavenew

    w = np.where((wavefit < mask_in[1]) & (wavefit > mask_in[0]))
    errorfit *= (1. - np.nanmin(spectfit[w]) / np.nanmax(spectfit[w]))
    spectfit -= np.min(spectfit[w])

    [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavefit, spectfit, mask_in, properror=errorfit)

    # plot_fit(wavefit, spectfit, wavefit, fit)
    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'}, title='{} - {} obs'.format(obstype, len(ispectra[0])),
                  dataerror=errorfit, xrange=xrange)


def opt_limb_airglow(optpar, wavelength, spectra):
    # [wavelength, spectra, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', mean=None, alt=200)

    # [wavelength, spectra] = get_best_limb_obs()

    psf = alice_psf(wavelength)

    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, CO4PG, _, _] = readstd(basedir + 'co_4pg.syn')

    wavein = wave4PG

    wavefit = wavelength
    spectfit = spectra
    mask_in = [1250, 1500]

    mymlr = MLR(wavein, wavefit, spectfit, psf, mask_in=mask_in)
    namevec = []

    files = glob(basedir + 'co*.syn') + glob(basedir + 'n*.syn')
    for file in files:
        [wavesyn, spectsyn, _, _] = readstd(file)
        mymlr.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn))
        namevec.append(path.basename(file))

    lines = {"O I 1304": [[1304.0, 100], [1305.0, 200]], "C I 1931": 1931.0, "UK 1293.5": 1293.5}
    mymlr.add_sources(lines)
    namevec.extend(list(lines.keys()))

    df = optpar
    x = wavein - mask_in[0]
    lya_chi = chi2.pdf(x, df)
    mymlr.add_X_rows_offgrid(wavein, lya_chi)

    # lya = np.loadtxt('lya_template.csv', delimiter=',')
    # mymlr.add_X_rows_offgrid(lya[:,0], lya[:,1])
    # namevec.append('Lyman Alpha')
    #
    # lya[np.where((lya[:,0] > 1178) & (lya[:,0] < 1252)),1] = 0.
    # lya[np.where((lya[:, 0] > 1178) & (lya[:, 0] < 1265)), 1] = 0.
    # mymlr.add_X_rows_offgrid(lya[:, 0], lya[:, 1])
    # namevec.append('Lyman Alpha Wings')
    #

    wave, cal = np.genfromtxt(os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv'), unpack=1, delimiter=',')
    cal[np.where(cal < 0.0)] = 0.0
    mymlr.add_X_rows_offgrid(wave, cal)
    namevec.append('LyA GC Wings')

    # mymlr.add_constant_term()
    # namevec.extend(['Constant'])

    mymlr.mlr_fit()

    [coef, corr, sigma, X, fit, _] = mymlr.get_results()

    return 1.0 - corr
