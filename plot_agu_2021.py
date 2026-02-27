""" For maintaining plots made for AGU 2021 poster """
import os

import matplotlib.pyplot as plt
import numpy as np
from glob import glob

from pythonMLR.auric import *
from pythonMLR.mlr import *
from pythonMLR.plot_spectra import *
from pyALICE.analyze_alice import *
from pyALICE.alice_simulator import *
from pyALICE.get_observations import get_obs_by_type
from pyALICE.get_profiles import get_profile_spectra_by_type, get_profile_bandpass

from alice_config import get_conf_val


def plot_AGU_2021():
    """
    Make set of plots corresponding to AGU 2021 poster
    """

    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(obstype='PC_Airglow_Appr_4', rowselect=range(19 ,31))
    # [wavelength, spectra, alt_range, nspectras] = get_profile_spectra_by_type(obstype='P_Alice_Airglow_Held_1Dump', alt_range=range(800,1600,100), rowselect=range(4,18))
    [wavelength_mean, profile_lbh_soc, profile_lbh_soc_error] = get_profile_bandpass(wavelength, spectra, error, bandpass=[1400, 1600])
    # [wavelength_mean, profile_lbh] = get_profile_bandpass(wavelength, spectra, bandpass=[1600, 2000])

    plt.plot(profile_lbh_soc[0:9], alt_range[0:9], label='N$_2$ LBH', marker='+')
    # plt.plot(profile_4pg[0:9], alt_range[0:9], label='CO 4PG')
    plt.xlabel('Total Intensity (R)')
    plt.ylabel('Tangent Altitude (km)')
    plt.ylim([0 ,2250])
    plt.legend()

    os.path.join(get_conf_val("plot_path"), 'Misc', 'Airglow_SOC_Profile_LBH.png')
    filename = os.path.join(get_conf_val("plot_path"), 'Misc', 'Airglow_SOC_Profile_LBH.png')
    print('Saving ' + filename)
    plt.savefig(filename, dpi=240)
    plt.close()
    plt.clf()

    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(obstype='PC_Airglow_Appr_4',
                                                                                     rowselect=range(1, 18))
    # [wavelength, spectra, alt_range, nspectras] = get_profile_spectra_by_type(obstype='P_Alice_Airglow_Held_1Dump', alt_range=range(800,1600,100), rowselect=range(4,18))
    [wavelength_mean, profile_lbh, profile_lbh_error] = get_profile_bandpass(wavelength, spectra, error, bandpass=[1400, 1600])

    w = np.where(np.isfinite(profile_lbh))
    alt_range = np.array(alt_range)
    plt.plot(profile_lbh[w[0][0:-1]], alt_range[w[0][0:-1]], label='N$_2$ LBH', marker='+')
    # plt.plot(profile_4pg[0:9], alt_range[0:9], label='CO 4PG')
    plt.xlabel('Total Intensity (R)')
    plt.ylabel('Tangent Altitude (km)')
    plt.ylim([0, 2250])
    plt.legend()
    # plt.show()
    filename = os.path.join(get_conf_val("plot_path"), 'Misc', 'Airglow_AS_Profile_LBH.png')
    print('Saving ' + filename)
    plt.savefig(filename, dpi=240)
    plt.close()
    plt.clf()


    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(obstype='PC_AIRGLOW_APPR_3', rowselect=range(18 ,31))
    [wavelength_mean, profile_lbh_3_soc, profile_lbh_3_soc_error] = get_profile_bandpass(wavelength, spectra, error, bandpass=[1400, 1600])
    w = np.where(np.isfinite(profile_lbh))
    alt_range = np.array(alt_range)
    # plt.plot(profile_lbh[w[0][0:-1]], alt_range[w[0][0:-1]], marker='+', linestyle='dashed')
    # plt.plot(profile_lbh[0:9], alt_range[0:9], label='N$_2$ LBH Airglow Appr4', marker='+')
    plt.errorbar(profile_lbh[0:9], alt_range[0:9], xerr=profile_lbh_error[0:9], label='N$_2$ LBH Airglow Appr4', marker='+', elinewidth=0.5, capsize=1)

    plt.errorbar(profile_lbh_3_soc[0:9] - 27.5, alt_range[0:9], xerr=profile_lbh_3_soc_error[0:9 ] *(1. -27.5 /np.nanmax(profile_lbh_3_soc[0:9])), label='N$_2$ LBH Airglow Appr3 (Scaled)', marker='+', elinewidth=0.5, capsize=1)

    # plt.plot(profile_lbh_soc[0:9]-150., alt_range[0:9], label='N$_2$ LBH SOC (Scaled)', marker='+')
    plt.errorbar(profile_lbh_soc[0:9] - 150., alt_range[0:9], xerr=profile_lbh_soc_error[0:9 ] *(1. -150. /np.nanmax(profile_lbh_soc[0:9])), label='N$_2$ LBH SOC (Scaled)', marker='+', elinewidth=0.5, capsize=1)

    # plt.plot(profile_4pg[0:9], alt_range[0:9], label='CO 4PG')
    plt.xlabel('Total Intensity (R)')
    plt.ylabel('Tangent Altitude (km)')
    plt.ylim([0, 2250])
    plt.xlim([0, 60])
    plt.legend()
    # plt.show()
    filename = os.path.join(get_conf_val("plot_path"), 'Misc', 'Airglow_Combined_Profile_LBH.png')
    print('Saving ' + filename)
    plt.savefig(filename, dpi=240)
    plt.close()
    plt.clf()



    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='P_Alice_Airglow_Held_1Dump', mean=1, alt=1500,
                                                             alt_width=200, rowselect=range(10, 17))

    mask_in = [1300, 1800]

    psf = alice_psf(wavelength)

    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, CO4PG, _, _] = readstd(basedir + 'co_4pg.syn')

    wavein = wave4PG

    wavefit = wavelength
    spectfit = spectra

    # Rebin to double resolution
    spectfit = spectres.spectres(wavefit[::2], wavefit, spectfit)
    errorfit = spectres.spectres(wavefit[::2], wavefit, error)
    wavefit = wavefit[::2]

    w = np.where((wavefit < mask_in[1]) & (wavefit > mask_in[0]))
    errorfit *= (1. - np.nanmin(spectfit[w]) / np.nanmax(spectfit[w]))
    spectfit -= np.min(spectfit[w])

    mymlr = MLR(wavein, wavefit, spectfit, psf, mask_in=mask_in)
    namevec = []

    files = glob(basedir + 'co_4pg.syn') + glob(basedir + 'n2_vk.syn') + glob(basedir + 'n2_lbh.syn')
    for file in files:
        [wavesyn, spectsyn, _, _] = readstd(file)
        mymlr.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn))
        namevec.append(path.basename(file))

    # lines = {"O I 1304": [[1304.0, 100], [1305.0, 200]], "C I 1931": 1931.0, "UK 1293.5": 1293.5}
    lines = {"N I 1493": [[1492.6, 700], [1492.8, 490], [1494.7, 640]]}
    mymlr.add_sources(lines)
    namevec.extend(list(lines.keys()))

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    wave, cal = np.genfromtxt(calfile, unpack=True)

    gccalfile = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
    wave_gc, gc = np.genfromtxt(gccalfile, unpack=True, delimiter=',')
    cal_gc = spectres.spectres(wave_gc, wave, cal)
    gc *= cal_gc
    gc[np.where(cal < 0.0)] = 0.0
    gc[np.where((wave_gc > 1178) & (wave_gc < 1260))] = 0.

    mymlr.mlr_fit()

    [coef, corr, sigma, X, fit, _] = mymlr.get_results()

    # plot_fit(wavefit, spectfit, wavefit, fit)
    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'}, dataerror=errorfit)



    plot_auric_run_profile(os.path.join(get_conf_val('auric_run_path'), 'testalice_limb'))