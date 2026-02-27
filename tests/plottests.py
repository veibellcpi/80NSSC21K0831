""" File primarily for archiving old tests """
from alice_config import get_conf_val
from get_profiles import get_profile_fits_by_obstype
from plot_quicklook import plot_quicklook, plot_all_quicklook, plot_mission_figures
from analyze_alice import fov_geom, read_alice, plot_alice_fov, recenter_spectra, rescale_spectra
from mission import make_mission_variables, load_full_mission
from helperscripts import sinc_interp, mapsourcecolor
from pyauric import *
import os

import matplotlib.pyplot as plt
import numpy as np
import scipy as sp
# import hyperspy.api as hs
from astropy.io import fits
import spectres
import logging
import tqdm


def runAllTestPlots():
    TestPlotFOV()
    TestPlotLimb()
    TestPlotQuicklook()
    TestPlotFullMission()
    TestPlotComp4PGTemps()
    TestPlotCompCounts()


def TestPlotQuicklook():
    file = os.path.join(get_conf_val("observation_path"), '20150714_029914', 'ali_0299149705_0x4b2_sci.fit')
    plot_quicklook(file)
    file = os.path.join(get_conf_val("observation_path"), '20150715_029922', 'ali_0299225340_0x4b2_sci.fit')
    plot_quicklook(file)


def TestPlotFOV():
    plot_alice_fov('2015 July 14 03:11:26')
    # plot_alice_fov('2015 July 14 05:28:02')
    plot_alice_fov('2015 July 14 16:43:00')

    FOV = fov_geom('2015 July 14 16:43:00')
    [lats, lons, lts, alts, inframe] = [FOV[i] for i in ('LAT', 'LON', 'LT', 'ALT', 'DISK')]

    ignore = 1


def TestPlotFullMission():
    print("(re)Making full mission database")
    make_mission_variables()

    print("Plotting full mission plots")
    alice_data = load_full_mission()
    plot_mission_figures()
    plt.plot(alice_data['time'], alice_data['spectra'][:, 1, 100])
    plt.show()
    alice_data.close()

    print("Plotting all quicklook files")
    plot_all_quicklook()


def TestPlotLimb(rowselect=None):
    rowselect = 16 if rowselect is None else rowselect

    filebase = get_conf_val('observation_path')

    files = ['20150714_029914/ali_0299149705_0x4b2_sci.fit',
             '20150714_029915/ali_0299151805_0x4b2_sci.fit',
             '20150714_029915/ali_0299150605_0x4b2_sci.fit',
             '20150714_029915/ali_0299150905_0x4b2_sci.fit',
             '20150714_029915/ali_0299151505_0x4b2_sci.fit',
             '20150714_029915/ali_0299152405_0x4b2_sci.fit',
             '20150714_029915/ali_0299150305_0x4b2_sci.fit',
             '20150714_029915/ali_0299151205_0x4b2_sci.fit',
             '20150714_029915/ali_0299150005_0x4b2_sci.fit',
             '20150714_029915/ali_0299152105_0x4b2_sci.fit',
             '20150714_029915/ali_0299158200_0x4b2_sci.fit',
             '20150714_029915/ali_0299157750_0x4b2_sci.fit',
             '20150714_029915/ali_0299158050_0x4b2_sci.fit',
             '20150714_029915/ali_0299156400_0x4b2_sci.fit',
             '20150714_029915/ali_0299156850_0x4b2_sci.fit',
             '20150714_029915/ali_0299156700_0x4b2_sci.fit',
             '20150714_029915/ali_0299157900_0x4b2_sci.fit',
             '20150714_029915/ali_0299156550_0x4b2_sci.fit',
             '20150714_029915/ali_0299158350_0x4b2_sci.fit',
             '20150714_029915/ali_0299157450_0x4b2_sci.fit',
             '20150714_029915/ali_0299157600_0x4b2_sci.fit',
             '20150714_029915/ali_0299157000_0x4b2_sci.fit',
             '20150714_029915/ali_0299156250_0x4b2_sci.fit',
             '20150714_029915/ali_0299158800_0x4b2_sci.fit',
             '20150714_029915/ali_0299158500_0x4b2_sci.fit',
             '20150714_029915/ali_0299157300_0x4b2_sci.fit',
             '20150714_029915/ali_0299158650_0x4b2_sci.fit',
             '20150714_029915/ali_0299157150_0x4b2_sci.fit']

    [wavelength, spectra, _, _, _, _] = read_alice([filebase + i for i in files])

    if type(rowselect) is int:  # Else return full grid
        wavelength = wavelength[rowselect, :]
        spectra = spectra[rowselect, :]

    vals = spectra[:, np.argmin(np.abs(wavelength[0, :] - 1216))]

    # s = hs.signals.Signals1D(spectra)
    # s.plot()


def TestPlotComp4PGTemps():
    basedir = get_conf_val('auric_run_path')
    top_directories = ['provided', 'providedverify', 'providedverify_new4pg', os.path.join('LUT','co_0_5_sza_40'), 'testalice_disk_C2H2', 'testalice_limb_CH4']

    fig = plt.figure(0)
    for directory in top_directories:
        file_path = os.path.join(basedir, directory, 'co_4pg.syn')
        wave, CO4PG, _, _ = readstd(file_path)
        if CO4PG.shape[1] > 1:
            plt.plot(wave, CO4PG[:, -1]/np.max(CO4PG[:, -1]), label=directory)
        else:
            plt.plot(wave, CO4PG/np.max(CO4PG), label=directory)
    plt.xlim([1400, 1620])

    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'4PG_comparison.png'), dpi=200)
    plt.show()


def TestPlotCompCounts():
    file = os.path.join(get_conf_val('observation_path'), '20150714_029914', 'ali_0299149705_0x4b2_sci.fit')
    countfile = file.replace('alice-3', 'alice-2').replace('_sci', '_eng')

    nfile = 1
    spectra = np.squeeze(np.zeros((nfile, 32, 1024)))
    counts = np.squeeze(np.zeros((nfile, 32, 1024)))
    error = np.squeeze(np.zeros((nfile, 32, 1024)))
    wavelength = np.squeeze(np.full((nfile, 32, 1024), np.nan))

    f = fits.open(file)
    fc = fits.open(countfile)
    spectra[:, :] = f[0].data
    counts[:, :] = fc[0].data
    error[:, :] = f[1].data
    wavelength[:, :] = f[2].data

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    wave, cal = np.genfromtxt(calfile, unpack=True)

    wave_plot = wavelength[15, :]  # A
    spect_plot = spectra[15, :]  # photons / cm^2 / s
    count_plot = counts[15, :]  # counts

    # Calibration file is just effective area; cm^2
    cal_plot = spectres.spectres(wave_plot, wave, cal)

    # Integration time per observation
    int_time = 300.

    fig = plt.figure(0)
    plt.plot(wave_plot, spect_plot * cal_plot * int_time, label='De-calibrated', marker='+')
    plt.plot(wave_plot, count_plot, label='Uncalibrated', marker='+', color='red')

    plt.ylabel('Counts')
    plt.xlabel('Wavelength (A)')

    plt.legend()
    plt.show()

    ignore = 1


def findLyAGhost():
    alice_data = load_full_mission()
    spectra = alice_data['spectra']
    # spectra = sp.ndimage.filters.gaussian_filter(alice_data['spectra'], [1, 1, 4])
    wavelength = alice_data['wavelength']

    lookingfor = 893.0

    ghostloc = np.argmin(np.abs(wavelength[0, 0, :] - lookingfor))
    ghostrange = np.arange(ghostloc - 4, ghostloc + 5)
    comprange = np.arange(ghostloc + 5, ghostloc + 24)
    possiblepeak = np.max(spectra[:, :, ghostrange], axis=2) - np.min(spectra[:, :, ghostrange], axis=2)
    comppeak = np.max(spectra[:, :, comprange], axis=2) - np.min(spectra[:, :, comprange], axis=2)
    ispectra = np.where((possiblepeak > (comppeak * 3.0)) & (comppeak != 0.0) & (np.max(spectra[:, :, comprange], axis=2) > 0.0))

    totalspec = np.sum(spectra[:, :, ghostrange], axis=2)
    grads = np.mean(np.abs(np.gradient(spectra[:, :, :], axis=2)), axis=2)

    bestpeaks = np.zeros((len(ispectra[0])))
    for i in range(len(ispectra[0])):
        peaks, props = sp.signal.find_peaks(spectra[ispectra[0][i], ispectra[1][i], :], prominence=2.0, width=3)
        if len(peaks) > 1:
            if np.min(np.abs(peaks - lookingfor)) < 10:
                bestpeakloc = np.argmin(np.abs(peaks - lookingfor))
                bestpeaks[i] = props['prominences'][bestpeakloc]

    sorti = np.flipud(np.argsort(totalspec[ispectra]))
    # sorti = np.flipud(np.argsort(bestpeaks))

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    wave, cal = np.genfromtxt(calfile, unpack=1)

    fig, axs = plt.subplots(3, 1, sharex=True)
    for i in range(0, 10):
        ix = ispectra[0][sorti[i]]
        iy = ispectra[1][sorti[i]]
        spectra[ix, iy, :] /= cal
        axs[0].plot(wavelength[ix, iy, :], spectra[ix, iy, :] / np.max(spectra[ix, iy, ghostrange]))
        axs[1].plot(wavelength[0, 0, :], spectra[ix, iy, :] / np.max(spectra[ix, iy, ghostrange]))
        recentered = rescale_spectra(wavelength[ix, iy, :], spectra[ix, iy, :], lookingfor)

        axs[2].plot(wavelength[ix, iy, :], recentered / np.max(recentered[ghostrange]))

    # plt.xlim([840, 920])
    plt.xlim([lookingfor - 40, lookingfor + 40])
    axs[0].set_ylim([0, 1.1])
    axs[1].set_ylim([0, 1.1])
    axs[2].set_ylim([0, 1.1])
    axs[2].set_xlabel('Wavelength (A)')
    axs[0].set_title('Top 10 LyA Ghost Prospects')
    axs[0].set_ylabel('Provided grid')
    axs[1].set_ylabel('Fixed grid')
    axs[2].set_ylabel('Dispersion Adjusted')
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'LyAGhost_GridComp.png'))
    plt.show()

    ignore = 1


def TestMLRProfile():
    """ Test various profiles of ~1400 from different observations and combinations of observations """
    logging.debug('Running TestMLRProfile')
    alt_range = [0, 2000]
    alt_width = 150

    # [fits, Xs, coefs, corrs, sigmas, namevec] = get_profile_fits_by_obstype(obstype=['PC_Airglow_Appr_4','PC_AIRGLOW_APPR_3'], rowselect=range(1, 18), alt_range=alt_range, alt_step=alt_width,
    #                             mask_in=[1350, 1600])
    # [fits, Xs, coefs, corrs, sigmas, namevec] = get_profile_fits_by_obstype(obstype='PC_Airglow_Appr_4', rowselect=range(1, 18),
    #                                                                         alt_range=alt_range, alt_step=alt_width,
    #                                                                         mask_in=[1350, 1600])
    # [fits, Xs, coefs, corrs, sigmas, namevec] = get_profile_fits_by_obstype(obstype='P_Alice_Airglow_Held_1Dump', rowselect=range(1, 17),
    #                                                                         alt_range=[0, 2000], alt_step=100,
    #                                                                         mask_in=[1350, 1600])

    [fits, obs, Xs, coefs, corrs, sigmas, namevec] = get_profile_fits_by_obstype(obstype=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3',
                                                                                     'P_LEISA_Alice_1a_AH', 'P_LEISA_Alice_1b_AH',
                                                                                     'P_LEISA_Alice_2a_AH', 'P_LEISA_Alice_2b_AH'],
                                                                            rowselect=range(1, 17), alt_range=alt_range,
                                                                            alt_step=alt_width, mask_in=[1250, 1600])

    alt_range = np.arange(alt_range[0], alt_range[1], alt_width)

    plt.figure()

    for i in range(len(namevec)):
        prof = np.nansum(Xs[:, :, i] * coefs[:, np.newaxis, i], axis=1)
        prof[np.where(prof == 0)] = np.nan
        prof[-1] = np.nan
        prof_err = np.nansum(Xs[:, :, i] * sigmas[:, np.newaxis, i], axis=1)
        # w = np.where(np.isfinite(prof))
        # plt.plot(prof[w], alt_range[w], marker='+', label=mapfilenames(namevec[i]))
        plt.plot(prof, alt_range, marker='o', label=mapfilenames(namevec[i]), color=mapsourcecolor(mapfilenames(namevec[i])))
        # plt.errorbar(prof, alt_range, xerr=prof_err, ls='none', capsize=1.0, linewidth=0.5)
        # plt.errorbar(prof[w], alt_range[w], xerr=prof_err[w], ls='none', capsize=1.0, linewidth=0.5)
    plt.legend()
    plt.xlabel('Total Fit Intensity (R)')
    plt.ylabel('Tangent Altitude (km)')
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'Limb_Profile_Fits.png'))
    plt.show()


def TestResample():
    """ Test various forms of resampling """
    logging.debug('Running TestResample')
    alice_data = load_full_mission()

    obstypes = alice_data['obstypes']
    w = list(map(lambda x: bool(re.match(r'PC_AIRGLOW_1[4-6].*', str(x[0]))), obstypes))
    wt = np.where(w)[0]
    radiance = None
    counts = None
    countsinc = None
    for i in tqdm(wt):
        if radiance is None:
            wavelengthbase = alice_data['wavelength'][i, :, :]
            radiance = alice_data['spectra'][i, :, :] ** 2
            counts = alice_data['counts'][i, :, :]
            countsinc = alice_data['counts'][i, :, :]
        else:
            for j in range(0, len(alice_data['wavelength'][0, :, 0])):
                wavelengthi = alice_data['wavelength'][i, j, :]
                counts[j, :] += spectres.spectres(wavelengthbase[j, :], wavelengthi, alice_data['counts'][i, j, :], verbose=False)
                countsinc[j, :] += sinc_interp(alice_data['counts'][i, j, :], wavelengthi, wavelengthbase[j, :])
                radiance[j, :] += spectres.spectres(wavelengthbase[j, :], wavelengthi, alice_data['spectra'][i, j, :],
                                                    verbose=False) ** 2
            # radiance += alice_data['spectra'][i, 16, :]
            ignore = 1

    radiance = np.sqrt(radiance)


def TestCompLyAs():
    """ Compare lyman alpha shape from data, from flight calibration file, and from ground calibration """
    logging.debug('Running TestCompLyAs')
    lya_ipm = np.load(os.path.join(get_conf_val('calibration_path'), 'lya_ipm.npz'))
    lya_ipm_wavelength = lya_ipm['wavelength']
    lya_ipm_counts = lya_ipm['counts']
    plt.plot(lya_ipm_wavelength[16, :], lya_ipm_counts[16, :], label='LyA IPM')

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    gcalfile = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
    wave, cal = np.genfromtxt(calfile, unpack=1)
    wave_gc, gc = np.genfromtxt(gcalfile, unpack=1, delimiter=',')
    cal_gc = spectres.spectres(wave_gc, wave, cal)
    gc *= cal_gc
    # gc[np.where(cal < 0.0)] = 0.0
    # gc[np.where((wave_gc > 1178) & (wave_gc < 1260))] = 0.
    plt.plot(wave_gc, gc * 2000, label='Ground')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'CompLyAs.png'))
    plt.show()


def PrintCH4Erates():
    """ For getting CH4 erates data from Pang 1987 """
    pang_file = os.path.join(get_conf_val('misc_data_path'), 'Pang1987-Table1.csv')
    energy, QLyA, QLyB, Q1657, Q1931, C2H2LyA18, C2H2LyB19, C2H2165719 = np.genfromtxt(pang_file, unpack=1, delimiter=',', skip_header=1)
    QLyA *= 1e-18
    QLyB *= 1e-19
    Q1657 *= 1e-19
    Q1931 *= 1e-19

    sourcenames = ['QLyA', 'QLyB', 'Q1657', 'Q1931']
    sources = np.stack([QLyA, QLyB, Q1657, Q1931])

    for sourcei in range(4):
        print(sourcenames[sourcei])
        for i in range(len(energy)):
            print('{:12.4f}'.format(energy[i]), end='' if (i + 1) % 6 else '\n')
        print('')
        for i in range(len(energy)):
            print('{:12.4e}'.format(sources[sourcei][i]), end='' if (i + 1) % 6 else '\n')
        print('')

    [alt, profiles, names, _] = readstd(os.path.join(get_conf_val('auric_run_path'), 'testalice_limb_CH4', 'dayglo.ver'))
    sourcei = names.index('CH4 1216 A')
    plt.plot(profiles[:, sourcei], alt, label='CH4 LyA')
    plt.plot(profiles[:, sourcei + 1], alt, label='CH4 LyB')
    plt.plot(profiles[:, names.index('CH4 1657 A')], alt, label='CH4 165.7')
    plt.xlabel('Volume Emission Rate (cm$^{-3}$ s $^{-1}$)')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'CH4_profile_ver.png'))

    plt.figure(2)
    [alt, profiles, names, _] = readstd(os.path.join(get_conf_val('auric_run_path'), 'testalice_limb_CH4', 'dayglo.int'))

    radius = 1188.3
    [zobs, nlook, look] = readview(os.path.join(get_conf_val('auric_run_path'), 'testalice_limb_CH4', 'view.inp'))
    tanalt = (radius + zobs) * np.sin(np.radians(look)) - radius

    sourcei = names.index('CH4 1216 A')
    plt.plot(profiles[:, sourcei], tanalt, label='CH4 LyA')
    plt.plot(profiles[:, sourcei + 1], tanalt, label='CH4 LyB')
    plt.plot(profiles[:, names.index('CH4 1657 A')], tanalt, label='CH4 165.7')
    plt.xlabel('Column Emission Rate (R)')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'CH4_profile_int.png'))

    return


def TestGetLyAGhostPSF():
    logging.debug('Running TestGetLyAGhostPSF')
    lyacalfile = os.path.join(get_conf_val('calibration_path'), 'lya_ipm.npz')
    lya_ipm = np.load(lyacalfile)
    lya_ipm_wavelength = lya_ipm['wavelength']  # [15,:]
    lya_ipm_counts = lya_ipm['radiance']  # [15,:]

    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='P_Alice_Airglow_Held_1Dump', mean=1, alt=1500,
    #                                                                  alt_width=400, rowselect=range(10, 17))

    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', mean=1, rowselect=range(1, 17), alt=1350,
    #                                                                  alt_width=300)

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    cal_wave, cal_spectra = np.genfromtxt(calfile, unpack=1)
    cal_spectra = spectres.spectres(lya_ipm_wavelength[14, :], cal_wave, cal_spectra)

    wlim = [870, 920]
    w = np.where((lya_ipm_wavelength[14, :] < wlim[1]) & (lya_ipm_wavelength[14, :] > wlim[0]))
    fig = plt.figure()
    plty = lya_ipm_counts[14, :] / cal_spectra
    plt.plot(lya_ipm_wavelength[14, :], plty / np.nanmax(plty[w]), label='IPM 14')
    plty = lya_ipm_counts[15, :] / cal_spectra
    plt.plot(lya_ipm_wavelength[15, :], plty / np.nanmax(plty[w]), label='IPM 15')
    plty = lya_ipm_counts[15, :]
    plt.plot(lya_ipm_wavelength[15, :], plty / np.nanmax(plty[w]), label='IPM 15 nocal')
    # plt.plot(wavelength, spectra, label='Airglow 1 Held')
    plt.legend()
    plt.ylim([0, 1.0])
    plt.xlim([870, 920])
    plt.xlabel('Wavelength (A)')
    plt.ylabel('Normalized Radiance')
    plt.show()
    ignore = 1


def TestLyAIPM():
    """ Plot LyA of multiple rows for comparison """
    logging.debug('Running TestLyAIPM')

    alice_data = load_full_mission()

    obstypes = alice_data['obstypes']
    w = list(map(lambda x: bool(re.match(r'PC_AIRGLOW_1[4-6].*', str(x[0]))), obstypes))
    # w = list(map(lambda x: bool(re.match(r'PC_AIRGLOW_14.*', str(x[0]))), obstypes))
    wt = np.where(w)[0]
    waves = alice_data['wavelength'][wt, :, :]
    rads = alice_data['spectra'][wt, :, :]

    fig, axs = plt.subplots(6, 1, sharex=True)
    fig.subplots_adjust(hspace=0)
    radiance = None
    counts = None
    for i in range(len(wt)):
        if radiance is None:
            wavelengthbase = waves[i, :, :]
            radiance = rads[i, :, :] ** 2
            # counts = alice_data['counts'][i, :, :]
        else:
            for j in range(12, 18):  # range(0, len(alice_data['wavelength'][0, :, 0])):
                wavelengthi = waves[i, j, :]
                # counts[j, :] += spectres.spectres(wavelengthbase[j, :], wavelengthi, alice_data['counts'][i, j, :], verbose=False)
                radiance[j, :] += spectres.spectres(wavelengthbase[j, :], wavelengthi, rads[i, j, :], verbose=False) ** 2

                axs[j - 12].plot(wavelengthi, rads[i, j, :])
                axs[j - 12].set_ylim([0, 0.5])
                axs[j - 12].set_xlim([1220, 1550])

    for j in range(12, 18):
        axs[j - 12].plot(wavelengthbase[j, :], np.sqrt(radiance[j, :] / len(wt)), linestyle='dashed', color='black')
    plt.show()
    ignore = 1



def Test_LUT():
    rows = np.arange(15, 17)
    alice_data = load_full_mission()
    obstypes = alice_data['obstypes']
    ispectra = (obstypes != 'Null') # Just to fill a truth array
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']
    ispectra = ispectra & (ALTs <= 500)
    ispectra = ispectra & (SZAs <= 90)

    # Convert from truth to index
    ispectra = np.where(ispectra)
    w = np.where(np.isin(ispectra[1], rows))
    ispectra = (ispectra[0][w], ispectra[1][w])



    wavelength = alice_data['wavelength']
    spectra = alice_data['spectra']
    counts = alice_data['counts']
    time = alice_data['time']

    top = [1555, 1570]  # C 1561
    top = [1590, 1605] # CO 4PG (0, 1) Steffl Table 4
    # top = [1650, 1660] # CO 4PG (2,0)
    bottom = [1480, 1500]
    n_obs = len(ispectra[0])
    int_top = np.zeros(n_obs)
    int_bottom = np.zeros(n_obs)
    int_total = np.zeros(n_obs)
    ave_good = wavelength[ispectra[0][0], ispectra[1][0], :] * 0.
    ave_bad = wavelength[ispectra[0][0], ispectra[1][0], :] * 0.
    ave_drop = wavelength[ispectra[0][0], ispectra[1][0], :] * 0.
    rows_dropped = [0 for i in range(33)]

    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=rows[0], vmax=rows[-1])
    fig, axs = plt.subplots(3, 1, figsize=(10, 8))
    fig.subplots_adjust(hspace=0.5)
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # fig.colorbar(sm, ax=axs[0])

    import xarray as xr
    from sklearn.linear_model import LinearRegression
    see_spec = xr.open_mfdataset(os.path.join(get_conf_val("misc_data_path"), 'see__L3_2015195_012_01.ncdf'),
                          data_vars=['line', 'sp'])


    used_obstypes = {}

    for i in np.arange(n_obs):
        curwave = wavelength[ispectra[0][i], ispectra[1][i], :]
        whigh = np.argmin(np.abs(curwave - 1700))
        wlow = np.argmin(np.abs(curwave - 1540))
        currad = sp.signal.savgol_filter(counts[ispectra[0][i], ispectra[1][i], :], 5, 1)
        if currad[whigh] > 2 * currad[wlow]:
            w = np.where((curwave > 1400) & (curwave < 1700))
            see_spec_interp = spectres.spectres(curwave, see_spec['SP.WAVE'].values[0]*10., see_spec['SP.FLUX'].values[0], fill=0.)

            regress_model = LinearRegression().fit(see_spec_interp[w].reshape(-1,1), currad[w] )
            fit_see = see_spec_interp * regress_model.coef_ #regress_model.predict(see_spec_interp.reshape(-1,1))
            currad -= fit_see

        wt = np.where((curwave > top[0]) & (curwave < top[1]))[0]
        wb = np.where((curwave > bottom[0]) & (curwave < bottom[1]))[0]
        int_top[i] = np.trapz(currad[wt], curwave[wt])  # /np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wt+len(wt)] , curwave[wt+len(wt)])
        int_bottom[i] = np.trapz(currad[wb],
                                 curwave[wb])  # /np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wb+len(wb)] , curwave[wb+len(wb)])
        whigh = np.argmin(np.abs(curwave - 1700))
        wlow = np.argmin(np.abs(curwave - 1540))
        if currad[whigh] > 2 * currad[wlow] or int_bottom[i] == 0 or int_top[i] / int_bottom[i] > 1.1:
            int_top[i] = np.nan
            int_bottom[i] = np.nan
            ave_drop += currad
            rows_dropped[ispectra[1][i]] += 1
            continue
        if int_top[i] / int_bottom[i] > 0.8:
            # axs[0].plot(curwave, currad, '-.', color='orange')
            ave_bad += currad
        else:
            # axs[0].plot(curwave, currad, '-.', color='blue')
            ave_good += currad
        int_total[i] = np.trapz(currad, curwave)
        used_obstypes[alice_data['obstypes'][ispectra[0][i], ispectra[1][i]]] = used_obstypes.get(alice_data['obstypes'][ispectra[0][i], ispectra[1][i]], 0) + 1

    values = np.array(list(used_obstypes.keys()))
    counts = np.array([int(x) for x in used_obstypes.values()])
    order = np.argsort(-counts, kind='stable')
    print('Obstypes:')
    for orderedindex in order:
        print(f'|{values[orderedindex]:30}|{counts[orderedindex]:4}|')

    axs[0].hist(int_top, bins=20, label='CO', alpha=0.7, edgecolor='cyan')
    axs[0].hist(int_bottom, bins=20, label='N2', alpha=0.7, edgecolor='red')
    axs[0].set_xlabel('Intensity (R)')
    axs[0].set_ylabel('Count')
    axs[0].legend()

    print(np.c_[np.arange(33), rows_dropped])
    axs[1].plot(curwave, ave_good / len(np.where(int_top / int_bottom < 0.8)[0]), color='blue', label='<0.8 int ratio')
    axs[1].plot(curwave, ave_bad / len(np.where(int_top / int_bottom > 0.8)[0]), color='orange', label='>0.8 int ratio')
    # axs[1].plot(curwave, ave_drop / len(np.where(int_top / int_bottom > 0.8)[0]), color='red', label='Dropped')
    axs[1].set_xlabel('Wavelength (A)')
    axs[1].set_ylabel('Intensity average')
    axs[1].legend()
    # axs[0].set_xlim([1400, 1700])
    axs[1].set_xlim([1450, 1600])
    # axs[0].set_ylim([0.5, 3])
    axs[1].set_ylim([0, 2.25])
    for row in rows:
        w = np.where(ispectra[1] == row)
        currad = sp.signal.savgol_filter(np.nanmedian(counts[ispectra[0][w], ispectra[1][w], :], axis=0), 5, 1)

        axs[2].plot(curwave, currad, label=f'Row {row}')

    axs[2].set_xlim([1450, 1600])
    axs[2].set_ylim([0, 1.3])
    axs[2].set_xlabel('Wavelength (A)')
    axs[2].set_ylabel('Intensity average')
    axs[2].legend()

    # axs[2].hist(alice_data['INC'][ispectra[0][np.where(int_top/int_bottom < 0.8)[0]], ispectra[1][np.where(int_top/int_bottom < 0.8)[0]]])
    # axs[2].hist(
    #     alice_data['INC'][ispectra[0][np.where(int_top / int_bottom > 0.8)[0]], ispectra[1][np.where(int_top / int_bottom > 0.8)[0]]])
    # axs[2].set_xlabel('SZA')
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_quality.png'), dpi=120)
    plt.show()

    fig, axs = plt.subplots(3, 1)
    fig.subplots_adjust(hspace=0.5)

    # axs[0].scatter(int_top, int_bottom, color=cmap(norm(ispectra[0][:])))
    # axs[0].scatter(alice_data['ALT'][ispectra[0][:], ispectra[1][:]], int_top/int_bottom, color=cmap(norm(ispectra[0][:])))
    # axs[0].plot(alice_data['ALT'][ispectra[0][:], ispectra[1][:]],alice_data['ALT'][ispectra[0][:], ispectra[1][:]]*0.+1., linestyle='dashed')
    wherevalid = np.where(np.isfinite(int_top) & np.isfinite(int_bottom))
    axs[0].hist(int_top[wherevalid] / int_bottom[wherevalid])
    # axs[0].hist(int_top)
    # axs[0].hist(int_bottom)
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # fig.colorbar(sm, ax=axs[0])

    from scipy.stats import linregress
    a, b, r_value, p_value, _ = linregress(int_bottom, int_top)
    # axs[0].plot(int_bottom, int_bottom*a+b, linestyle='dashed', color='black')
    axs[0].set_xlabel(f'{bottom[0]} - {bottom[1]} A')
    axs[0].set_ylabel(f'{top[0]} - {top[1]} A')
    # axs[0].text(0.9, 0.95, f'Ratio {a:0.2f} - r^2 {r_value ** 2:0.2f}', horizontalalignment='right', verticalalignment='top',
    #             transform=axs[0].transAxes, fontsize=7)

    axs[1].scatter(alice_data['LAT'][ispectra[0][wherevalid], ispectra[1][wherevalid]], alice_data['LON'][ispectra[0][wherevalid], ispectra[1][wherevalid]])
    axs[1].set_xlabel('Latitude')
    axs[1].set_ylabel('Longitude')

    axs[2].scatter(alice_data['ALT'][ispectra[0][wherevalid], ispectra[1][wherevalid]], alice_data['SZA'][ispectra[0][wherevalid], ispectra[1][wherevalid]])
    axs[2].set_xlabel('Altitude')
    axs[2].set_ylabel('SZA')

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_coverage.png'), dpi=120)
    plt.show()


    sigmacon2 = lookup_values((int_top/int_bottom)[wherevalid], SZAs[ispectra[0][wherevalid], ispectra[1][wherevalid]])


    fig, axs = plt.subplots(3, 1, figsize=(8, 7), dpi=60)
    fig.subplots_adjust(hspace=0.5)
    axs[0].hist(sigmacon2, bins=20)
    axs[0].set_xlabel('$\Sigma$CO/N$_2$')
    axs[0].set_ylabel('Count')

    # cmap = plt.cm.plasma
    # norm = plt.Normalize(vmin=np.nanmin(sigmacon2), vmax=np.nanmax(sigmacon2))
    # axs[0].scatter(alice_data['PHA'][ispectra[0][wherevalid], ispectra[1][wherevalid]], alice_data['INC'][ispectra[0][wherevalid], ispectra[1][wherevalid]], color=cmap(norm(sigmacon2)))
    # axs[0].set_xlabel('Longitude (deg)')
    # axs[0].set_ylabel('Latitude (deg)')
    # sm = ScalarMappable(norm=norm, cmap=cmap)
    # sm.set_array([])
    # cbar = fig.colorbar(sm, ax=axs[0]).set_label(label='$\Sigma$CO/N$_2$', size=10)

    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=30, vmax=90)
    axs[1].scatter((int_top/int_bottom)[wherevalid], sigmacon2, color=cmap(norm(SZAs[ispectra[0][wherevalid], ispectra[1][wherevalid]])))
    axs[1].set_xlabel('Intensity Ratio')
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')

    time_strings =  time[ispectra[0][wherevalid], ispectra[1][wherevalid]]
    time_dts = [datetime.strptime(i, "%Y-%m-%dT%H:%M:%S.%f") for i in time_strings]


    axs[2].scatter(time_dts, sigmacon2, color=cmap(norm(SZAs[ispectra[0][wherevalid], ispectra[1][wherevalid]])))
    import matplotlib.dates as mdates
    axs[2].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H'))
    for label in axs[2].get_xticklabels(which='major'):
        label.set(rotation=30, horizontalalignment='right')

    axs[2].set_xlim(datetime(2015,7,12), datetime(2015,7,14, 12))
    axs[2].set_ylim(-0.001, 0.01)
    axs[2].set_ylabel('$\Sigma$CO/N$_2$')
    axs[2].set_xlabel('Date of 2015 (Month-Day Hour)')



    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[1:3]).set_label(label='SZA',size=10)
    # cbar.ax.

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_LUT.png'), dpi=120)
    plt.show()

def Test_c2h6_diff():
    """ Plot difference in resultant C2H6 intensity between LUTs with density values scaled"""

    LUTs = ['LUT_steffl', 'LUT_C2H6_x500']
    folder = 'co_2_0_sza_40'
    data = pd.DataFrame()


    viewfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'view.inp')
    synfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'merge.syn')
    [zobs, _, _] = readview(viewfile)
    [zobs, res, nlam, wavelengths, nlook, look, tanalt, synspect] = readsyn(synfile, radius=1188.0, zobs=zobs)

    viewfile = os.path.join(get_conf_val("auric_run_path"), LUTs[1], folder, 'view.inp')
    synfile = os.path.join(get_conf_val("auric_run_path"), LUTs[1], folder, 'merge.syn')
    [zobs, _, _] = readview(viewfile)
    [zobs, res, nlam, wavelengths2, nlook, look, tanalt, synspect2] = readsyn(synfile, radius=1188.0, zobs=zobs)

    plt.plot(wavelengths, synspect[:, -1]-synspect2[:, -1], label='Base')
    # plt.plot(wavelengths2, synspect2[:, -1], label='C2H6x500')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_LUT_x500comp.png', dpi=120)
    plt.show()

def plot_alice_fov_brute(eti, zoom=None):
    """
    Plot the ALICE field of view with planet highlighted based on time, kept for example of brute forcing vector tracing
    @param eti: time stamp for observation
    @param zoom: optional flag to zoom FOV plot
    @return:
    """
    logging.debug(f'Brute force plotting FOV at et {eti}')

    load_alice_spice()

    plutoid = spice.bodn2c('Pluto')
    nhid = spice.bodn2c('New Horizons')
    aliceid = -98101  # NH_ALICE_AIRGLOW

    et = spice.str2et(eti)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(aliceid, NCORNR)

    nx = 200
    ny = 200
    foundgrid = np.zeros((nx, ny))
    xgrid = np.linspace(min(bounds[:, 1]), max(bounds[:, 1]), nx)
    ygrid = np.linspace(min(bounds[:, 2]), max(bounds[:, 2]), ny)

    latgrid = np.zeros((nx, ny))
    longrid = np.zeros((nx, ny))

    diskinframe = 0
    mindist = 1e9
    minpnt = [0, 0]

    simplex_width = 0.1
    center_count = 0
    dvec = np.array(bsight)

    for i in range(xgrid.size):
        for j in range(ygrid.size):
            dvec = [-1., xgrid[i], ygrid[j]]
            with spice.no_found_check():
                [spoint, trgepc, srfvec, found] = spice.sincpt("Ellipsoid", 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                               'NEW_HORIZONS', frame, dvec)
                [tanpt, tanalt, tandist, srfpnt, epoch, srfpnt_vec] = spice.tangpt('ELLIPSOID', 'PLUTO', et, 'IAU_PLUTO', 'CN+S',
                                                                                   'TANGENT POINT', 'NEW_HORIZONS', frame, dvec)

                if found:
                    foundgrid[j, i] = found  # j, i because contour expects grid to be x columns and y rows
                    # print(spice.vrel(ptarg, srfpnt_vec))
                    if tanalt < mindist:
                        mindist = tanalt
                        minpt = [xgrid[i], ygrid[j]]

                    diskinframe = 1
                    [rad, lat, lon] = spice.reclat(spoint)
                    latgrid[i, j] = lat
                    longrid[i, j] = lon
                    plt.plot(xgrid[i], ygrid[j], color='blue', marker='+')