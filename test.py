import glob
import sys
import logging
from datetime import datetime
from matplotlib.cm import ScalarMappable
import scipy.integrate
from scipy.stats import linregress, mstats
from scipy.optimize import least_squares
from scipy.interpolate import LinearNDInterpolator
import os
import re
import pandas as pd
import seaborn as sns
from copy import deepcopy
import cProfile
from tqdm import tqdm
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import LogNorm
import xarray as xr
from specutils import Spectrum1D
import astropy.units as u
from pywt import wavedec, dwt, waverec, threshold

import alice_logging
from alice_config import get_conf_val
from analyze_alice import fit_alice, combine_spectra, comprehensive_absorber_correction
from lookup_table import lookup_values, plot_lut, read_lookup_table
from vmlr.plot_spectra import plot_fit_comp
from vmlr import convol_mat
from vmlr import delta_spect
from pyauric import readatm, readview, readstd, readsyn, get_species_number_density, print_source

from fit_disk import fit_disk_airglow
from get_observations import get_obs_by_type
from mission import get_mission_params, make_mission_variables_per_obstype_xarray, load_full_mission_xarray
from fit_limb import fit_limb_airglow, fit_airglow
from tests.plottests import *
from plot import plot_auric_run_profile, plot_all_ispectra_by_row, plot_alts_by_row, plot_all_ispectra_by_var
from alice_mlr import AliceMLR
from alice_simulator import alice_psf

# Set up global logging
logger = logging.getLogger('ALICE')
logger.info('Test')


def currentDebug():
    # Function for whatever is currently being tested, called from main file

    # make_mission_variables(regen=True)
    # make_mission_variables_per_obstype(regen=True)
    # make_mission_variables_per_obstype_xarray()

    if 1:
        logger.info('Running LUT plots and analyses')
        Test_LUT_xarray()
    if 1:
        logger.info('Plotting integrated Profiles')
        Plot_Int_Profile()
    if 1:
        logger.info('Plotting AURIC intensity ratios')
        TestRatioPlot()
    if 0:
        logger.info('Printing updated Strobel atmosphere profiles')
        interp_new_strobel()
    if 1:
        logger.info('MLR Comparison')
        MLR_Comparison()
    if 0:
        logger.info('Sanity plots')
        Sanity_Plots()
    if 0:
        logger.info('Comparing SEE spectrum')
        Get_Solar_Scale()
    if 0:
        logger.info('Finding the atmosphere closest between LUT and observed airglow values')
        Find_Closest_Atmos()
    if 1:
        logger.info('Searching for good spectra and associated conditions')
        Find_Good_Spectra()
    if 0:
        logger.info('Testing brute force source selection')
        Test_Find_Geom_pattern()
    if 0:
        logger.info('Reading lookup tables')
        read_lookup_table(lut_postfix=f'LUT_C2H6_x500', plot=True)
        read_lookup_table(lut_postfix=f'LUT_test_steffl_newdata', plot=True)
    if 1:
        logger.info('Remaking quicklook plots')
        plot_all_quicklook()


    # basepath = os.path.join(get_conf_val("auric_run_path"), 'testalice_disk_C2H2')
    # atmfile = os.path.join(basepath, 'atmos.dat')
    # molemass_file = os.path.join(get_conf_val("auric_base_path"), 'data', 'molemass.dat')
    # mixing_ratios = get_mixing_ratios(atmfile, molemass_file)
    # FOV = fov_geom('2015 July 14 05:09:15')
    logger.info('Testing LUT')
    # OptALICEMLR()

    # from mission import get_dark_frames
    # testwave, testspect = get_dark_frames()



    # myMLR = AliceMLR(sza_filter=[10, 60], row_filter=np.arange(15, 18), mask_in=[1350,1550], type_filter=['PC_Airglow_Appr_4','PC_AIRGLOW_APPR_3','PC_AIRGLOW_APPR_2'])
    # myMLR.plot_comp_results()
    #
    # myMLR = AliceMLR(sza_filter=[10, 80], row_filter=np.arange(14, 18), mask_in=[1550, 1675],
    #                  type_filter=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3', 'PC_AIRGLOW_APPR_2'])
    # myMLR.plot_comp_results()
    #
    # myMLR = AliceMLR(sza_filter=[10, 70], row_filter=np.arange(14, 18), mask_in=[1150, 1220],
    #                  type_filter=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3', 'PC_AIRGLOW_APPR_2'])
    #
    # myMLR = AliceMLR(sza_filter=[10, 90], row_filter=np.arange(13, 18), mask_in=[1350, 1550], alt_filter=[0, 0],
    #                  type_filter=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3', 'PC_AIRGLOW_APPR_2'])
    #
    # myMLR.plot_comp_results()

    # plot_all_quicklook()
    # plot_mission_figures()
    # plot_AGU_2021()
    # TestPlotLimb()

    # PrintCH4Erates()

    # findLyAGhost()

    TestCategorize()
    # TestNormalizers()
    # TestCompLyAs()
    # TestPlotFOV()
    # TestGetLyAGhostPSF()
    # TestResample()

    plot_auric_run_profile(os.path.join(get_conf_val("auric_run_path"), 'testalice_limb_C2H2'), sources=['CH4+e 1216 A', 'CH4+e 1026 A', 'CH4+e 1657 A', 'C2H2+e 1216 A', 'C2H2+e 1026 A', 'C2H2+e 1657 A', 'C2H6+e 1216 A', 'N2+e 1493 A', 'CO+e 1657 A'], plotmerge=False)
    # PlotAURICRegion(region=[1375, 1525])

    # plot_alice_fov('2015 July 14 03:11:26')

    # TestComp4PGTemps()
    # TestCompCounts()
    # TestPoisson()
    # TestMLRProfile()

    # TestLyAIPM()
    # derive_lyman_alpha()
    # plot_lya()

    # get_abund_profile()

    # [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(
    #     obstype='P_Alice_Airglow_Held_1Dump',
    #     rowselect=range(5, 17))

    logging.info('Disk Fits')
    fit_airglow(mask_in=[1375, 1525], obstype='P_LEISA_HiResDump', xrange=[1375, 1525], alt=0, center=1493)
    fit_airglow(mask_in=[1375, 1525], obstype='PC_Airglow_Appr_4', xrange=[1375, 1525], alt=0, center=1493)
    fit_airglow(mask_in=[1375, 1525], obstype='P_LEISA_Alice_1a_AH', xrange=[1375, 1525], alt=0, center=1493)

    logging.info('Full spectrum fits')
    fit_airglow(mask_in=[1275, 1625], obstype='PC_Airglow_Appr_4', xrange=[1275, 1625], alt=0, center=1493)

    logging.info('Fitting 1657')
    fit_airglow(mask_in=[1575, 1695], obstype='PC_Airglow_Appr_4', xrange=[1575, 1695], alt=0, center=1657)
    fit_airglow(mask_in=[1575, 1695], obstype='P_LEISA_HiResDump', xrange=[1575, 1695], alt=0, center=1657)
    fit_airglow(mask_in=[1550, 1750], obstype='PC_Airglow_Appr_4', xrange=[1575, 1695], alt=1000, center=1657)
    fit_airglow(mask_in=[1575, 1695], obstype='P_Alice_Airglow_Held_1Dump', xrange=[1575, 1695], alt=1500, center=1657)

    logging.info('Limb Fits')
    logging.info('Plotting P_COLOR')
    fit_limb_airglow(mask_in=[1375, 1525], obstype='P_LEISA_HiResDump', xrange=[1375, 1525])

    logging.info('Plotting fits to capture 1561 and 1657')
    fit_limb_airglow(mask_in=[1550, 1700], center=1493, obstype='PC_Airglow_Appr_4', xrange=[1550, 1700])

    logging.info('Plotting fits around 1400')

    fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='PC_Airglow_Appr_4', xrange=[1375, 1525])
    fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_Alice_Airglow_Held_1Dump', xrange=[1375, 1525])

    logging.info('Plotting fits below LyA')
    fit_limb_airglow(mask_in=[875, 1120], obstype='PC_Airglow_Appr_4', xrange=[875, 1120])
    fit_limb_airglow(mask_in=[875, 1120], obstype='P_Alice_Airglow_Held_1Dump', xrange=[875, 1120])

    # Make LEISA plots
    if 0:
        logging.info('Plotting LEISA fits')
        fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_LEISA_Alice_1a_AH', xrange=[1375, 1525])
        fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_LEISA_Alice_1b_AH', xrange=[1375, 1525])
        fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_LEISA_Alice_2a_AH', xrange=[1375, 1525])
        fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_LEISA_Alice_2b_AH', xrange=[1375, 1525])
        fit_limb_airglow(mask_in=[1375, 1525], center=1493, obstype='P_LEISA_HiResDump', xrange=[1375, 1525])
        [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='P_LEISA_Alice_1a_AH', alt=1450, alt_width=400,
                                                                         rowselect=range(1, 17))
        plot_all_ispectra(wavelength, spectra, ispectra, info='P_LEISA_Alice_1a_AH - 1450+-400 km')

        [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(
            obstype='P_LEISA_Alice_1a_AH', rowselect=range(5, 17), debug=True)

    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', alt=1350, alt_width=200)

    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='P_Alice_Airglow_Held_1Dump', alt=1450, alt_width=400)
    plot_all_ispectra(wavelength, spectra, ispectra, info='P_Alice_Airglow_Held_1Dump - 14550+-400')

    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(obstype='PC_Airglow_Appr_4',
                                                                              rowselect=range(1, 18))



    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_type(
        obstype='PC_Airglow_Appr_4', rowselect=range(5, 17), debug=True)

    # plot_profile_bandpass(alt_range, spectra, wavelength, [1370, 1500], labels=['1370-1500'])
    plot_profile_bandpass(alt_range, spectra, wavelength, [1450, 1480], labels=['1450-1480'])
    plot_profile_bandpass(alt_range, spectra, wavelength, [1020, 1030], labels=['1020-1030'])
    plot_profile_bandpass(alt_range, spectra, wavelength, [1210, 1220], labels=['1210-1220'], debug=None)

    nalt = len(alt_range)
    fig, axs = plt.subplots(nalt, 1, sharex=True)
    plt.xlim([800, 1800])
    fig.subplots_adjust(hspace=0)
    for i in range(nalt):
        axs[i].plot(wavelength[i, :], spectra[i, :])
        axs[i].errorbar(wavelength[i, :], spectra[i, :], xerr=error[i, :], fmt='.')
        axs[i].text(0.9, 0.9, f'{alt_range[i]}km - {int(nspectras[i])} obs', horizontalalignment='right', verticalalignment='top', transform=axs[i].transAxes)
        axs[i].set_ylim([0, 3])
        axs[i].axes.yaxis.set_visible(False)
    plt.show()


    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', rowselect=16)
    # s = hs.signals.Signal1D(spectra[ispectra[0],ispectra[1], :])
    # s.plot()
    # plt.show()

    ignore = 1



def PlotAURICRegion(region=None):
    """
    Quick plot of AURIC spectrum for a given wavelength range
    :param region: Wavelength range to limit plot to
    """
    if region is None:
        region = [1375, 1525]
    auric_run = os.path.join(get_conf_val('auric_run_path'), 'provided')
    [zobs, nlook, look] = readview(os.path.join(auric_run, 'view.inp'))
    [zobs, res, nlam, wavesyn, nlook, look, tanalt, spect] = readsyn(os.path.join(auric_run, 'merge.syn'), radius=1188.0,
                                                                     zobs=zobs)

    fig, axs = plt.subplots()

    axs.plot(wavesyn, spect[:,0])
    axs.set_xlim(region)
    axs.set_xlabel('Wavelength (A)')
    axs.set_ylabel('Intensity (R)')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}AURIC_Region_{str(region[0])}-{str(region[1])}.png', dpi=120)



def TestNormalizers():
    """ For testing what factors influence the intensity of a spectra, as measured by Ly A total intensity """
    logging.debug('Running TestNormalizers')
    alice_data = load_full_mission('PC_Airglow_Appr_4')

    obstypes = alice_data['obstypes']
    # w = list(map(lambda x: bool(re.match(r'PC_AIRGLOW_1[4-6].*', str(x[0]))), obstypes))
    # wt = np.where(w)[0]
    waves = alice_data['wavelength']
    rads = alice_data['spectra']

    SZAs = alice_data['SZA']
    ALTs = alice_data['ALT']

    peaklya = deepcopy(SZAs)
    rownum = deepcopy(SZAs)
    centerdist = deepcopy(SZAs)
    airglow = deepcopy(SZAs)
    nint, nrow, nwave = np.shape(rads)

    for i in range(nint):
        for j in range(nrow):
            wlya = np.where((waves[i, j, :] > 1210) & (waves[i, j, :] < 1220))
            peaklya[i, j] = np.nansum(rads[i, j, wlya])
            rownum[i, j] = j
            centerdist[i, j] = np.abs(16-j)
            airglow[i, j] = 1 if j <= 17 else 0

    logging.debug('Found ')
    SZAs = SZAs.flatten()
    ALTs = ALTs.flatten()
    peaklya = peaklya.flatten()
    rownum = rownum.flatten()
    centerdist = centerdist.flatten()
    airglow = airglow.flatten()

    import pandas as pd
    import statsmodels.api as sm

    data = {'szas': SZAs, 'alts': ALTs, 'peaklya': peaklya, 'rownum': rownum, 'airglow': airglow, 'centerdist':centerdist}
    df = pd.DataFrame(data)
    y = df['peaklya']
    x = df[['szas','alts','rownum']]
    x = sm.add_constant(x)
    model = sm.OLS(y, x).fit()
    predictions = model.predict(x)
    print(model.summary())

    print(np.shape(peaklya), np.shape(SZAs), np.shape(ALTs), np.shape(rownum), np.shape(airglow))
    from statsmodels.formula.api import ols
    model = ols('peaklya ~ szas + alts + C(rownum)', data=df).fit()
    print(sm.stats.anova_lm(model, typ=2))
    model2 = ols('peaklya ~ szas + alts + C(airglow)', data=df).fit()
    print(sm.stats.anova_lm(model2, typ=2))
    model3 = ols('peaklya ~ szas + alts + centerdist + C(airglow)', data=df).fit()
    print(sm.stats.anova_lm(model3, typ=2))
    model3 = ols('peaklya ~ szas + alts + rownum + C(airglow)', data=df).fit()
    print(sm.stats.anova_lm(model3, typ=2))


def PrintSelectionDetails(label, ALTs, SZAs, ispectra):
    """ Shorthand for printing details of a selected category """
    sza_range = [np.nanmin(SZAs[ispectra]), np.nanmax(SZAs[ispectra])]
    alt_range = [np.nanmin(ALTs[ispectra]), np.nanmax(ALTs[ispectra])]
    print(f'{label} SZA: {sza_range[0]:0.2f} - {sza_range[1]:0.2f}')
    print(f'{label} ALT: {alt_range[0]:0.2f} - {alt_range[1]:0.2f}')

def TestCategorize():
    """ Printing/Plotting coverage of different observation types """
    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='P_LEISA_HiResDump')
    plot_all_ispectra_by_row(wavelength, spectra, ispectra, info='P_LEISA_HiResDump')
    _, ALTs, SZAs, rows = get_mission_params(obstype='P_LEISA_HiResDump')
    plot_all_ispectra_by_var(wavelength, spectra, ispectra, SZAs, info='P_LEISA_HiResDump')
    plot_alts_by_row(ALTs, SZAs, rows, info='P_LEISA_HiResDump')
    PrintSelectionDetails('P_LEISA_HiResDump', ALTs, SZAs, ispectra)

    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', rowselect=[12, 13, 14,15,16])
    plot_all_ispectra_by_row(wavelength, spectra, ispectra, info='PC_Airglow_Appr_4')
    _, ALTs, SZAs, rows = get_mission_params(obstype='PC_Airglow_Appr_4')
    plot_all_ispectra_by_var(wavelength, spectra, ispectra, SZAs, info='PC_Airglow_Appr_4')
    PrintSelectionDetails('PC_Airglow_Appr_4', ALTs, SZAs, ispectra)

    plot_alts_by_row(ALTs, SZAs, rows, info='PC_Airglow_Appr_4')

    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_AIRGLOW_APPR_3', rowselect=[12, 13, 14, 15, 16])
    _, ALTs, SZAs, rows = get_mission_params(obstype='PC_AIRGLOW_APPR_3')
    plot_alts_by_row(ALTs, SZAs, rows, info='PC_AIRGLOW_APPR_3')
    PrintSelectionDetails('PC_AIRGLOW_APPR_3', ALTs, SZAs, ispectra)

    _, ALTs, SZAs, rows = get_mission_params(obstype='P_LEISA_Alice_1a_AH')
    plot_alts_by_row(ALTs, SZAs, rows, info='P_LEISA_Alice_1a_AH')

    _, ALTs, SZAs, rows = get_mission_params(obstype='P_COLOR_2')
    plot_alts_by_row(ALTs, SZAs, rows, info='P_COLOR_2')


    # Plot all altitude points vs row and vs SZA
    # fig, axs = plt.subplots(1, 2, sharey=True)
    # axs[0].plot(SZAs, ALTs,'.')
    # axs[0].set_xlabel('SZA (deg)')
    # axs[0].set_ylabel('ALT (km)')
    #
    # axs[1].plot(ispectra[1], ALTs.flatten(), '.')
    # axs[1].set_xlabel('Row number')
    # axs[1].set_ylabel('ALT (km)')
    # plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_AllAlts.png', dpi=120)


    ignore=1


def TestRatioPlot():
    """ Plot intensity ratios for a given AURIC run """

    basepath = os.path.join(get_conf_val("auric_run_path"), "testalice_disk_C2H2", '')

    viewfile = f'{basepath}view.inp'
    cofile = f'{basepath}co_4pg.syn'
    lbhfile = f'{basepath}n2_lbh.syn'
    mergefile = f'{basepath}merge.syn'
    verfile = f'{basepath}e_impact.ver'
    photoverfile = f'{basepath}photo.ver'
    intfile = f'{basepath}dayglo.int'
    [zobs, _, _] = readview(viewfile)
    intalts, ints, intlabels, _ = readstd(intfile)
    [zobs, res, nlam, colam, nlook, look, tanalt, cospect] = readsyn(cofile, radius=1188.0 ,zobs=zobs)
    [zobs, res, nlam, lbhlam, nlook, look, tanalt, lbhspect] = readsyn(lbhfile, radius=1188.0, zobs=zobs)
    [zobs, res, nlam, lam, nlook, look, tanalt, mergespect] = readsyn(mergefile, radius=1188.0, zobs=zobs)

    int_1493 = (ints[:, np.where(np.array(intlabels) == 'N2+e 1493 A')[0]]).flatten()
    int_1561 = (ints[:, np.where(np.array(intlabels) == 'CO+e 1561 A')[0]]).flatten()
    int_1561 = (ints[:, np.where(np.array(intlabels) == 'CO+e 4PG')[0]]).flatten()

    spect_1493 = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(1493), convolve=0)
    spect_1561 = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(1561), convolve=0)
    spect_1561 = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(1597), convolve=0)

    spect_1493 = spect_1493/np.max(spect_1493) * int_1493
    spect_1561 = spect_1561/np.max(spect_1561) * int_1561

    psf = alice_psf(lam, disk=False)

    cm = plt.cm.viridis(np.linspace(0, 1, 3))
    fig, axs = plt.subplots(1, 1, figsize=(12,8), dpi= 100)
    # plt.prop_cycle('color', list(cm))
    # plt.plot(colam, cospect[:,-1], label='CO 4PG')
    # plt.plot(lbhlam, lbhspect[:, -1], label='N2 LBH')
    # plt.plot(lam, spect_1493, label='N2+e 1493')
    # plt.plot(lam, spect_1561, label='CO+e 1561')
    # plt.plot(lam, mergespect[:,-1], label='Total')

    for label in np.array(intlabels):
        label_int = re.match(r'.*(\d{4}).*', label)
        if label_int is not None:
            label_int = int(label_int[1])
        else:
            continue
        if label_int < 1480 or label_int > 1600:
            continue

        int_loop = (ints[:, np.where(np.array(intlabels) == label)[0]]).flatten()
        if int_loop < 1e-3:
            continue
        spect_loop = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(label_int), convolve=0)
        spect_loop = spect_loop / np.max(spect_loop) * int_loop
        plt.plot(lam, convol_mat(spect_loop, psf), label=label)

    # for synfile in glob(f'{basepath}*.syn'):
    #     [zobsloop, res, nlam, lamloop, nlook, look, tanaltloop, spectloop] = readsyn(synfile, radius=1188.0, zobs=zobs)
    #     synfile_label=path.basename(synfile)
    #     if spectloop.ndim > 1:
    #         spectloop=spectloop[:, -1]
    #
    #     plt.plot(lamloop, convol_mat(spectloop, psf), label=synfile_label)


    plt.plot(colam, convol_mat(cospect[:, -1], psf), label='CO 4PG')
    plt.plot(lbhlam, convol_mat(lbhspect[:, -1], psf), label='N2 LBH')
    plt.plot(lam, convol_mat(spect_1493, psf), label='N2+e 1493')
    plt.plot(lam, convol_mat(spect_1561, psf), label='CO+e 1561')
    plt.plot(lam, convol_mat(mergespect[:, -1], psf), linestyle='dashed', label='Total')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Intensity')

    plt.xlim([1450, 1600])
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_Appr4_4pgcontrib.png', dpi=120)
    plt.show()



    cm = plt.cm.viridis(np.linspace(0, 1, 3))
    fig, axs = plt.subplots(1, 1, figsize=(12, 8), dpi=100)
    # plt.prop_cycle('color', list(cm))
    plt.plot(np.sum(cospect, axis=0), tanalt, label='CO 4PG')
    plt.plot(np.sum(lbhspect, axis=0), tanalt, label='N2 LBH')
    # plt.plot(lam, mergespect[:, 0], label='Total')
    plt.xlabel('Total Intensity')
    plt.ylabel('Altitude (km)')
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_Appr4_intensities.png', dpi=120)
    plt.show()

    atmfile = f'{basepath}atmos.dat'

    (alt, N2den) = get_species_number_density(atmfile, 'N2')
    (alt, COden) = get_species_number_density(atmfile, 'CO')
    # (alt, Cden) = get_species_number_density(atmfile, 'C')
    (alt, CHden) = get_species_number_density(atmfile, 'CH4')
    (alt, Tden) = get_species_number_density(atmfile, 'Total')

    N2vcolden = np.abs(scipy.integrate.cumulative_trapezoid(N2den, x=alt, initial=0))
    COvcolden = scipy.integrate.cumulative_trapezoid(COden, x=alt, initial=0)
    CHvcolden = scipy.integrate.cumulative_trapezoid(CHden, x=alt, initial=0)
    Tvcolden = np.abs(scipy.integrate.cumulative_trapezoid(Tden, x=alt, initial=0)) + Tden[0]

    cm = plt.cm.viridis(np.linspace(0, 1, 3))
    fig, axs = plt.subplots(2, 1, figsize=(12,8), dpi= 100)
    axs[0].set_prop_cycle('color', list(cm))
    # Mass mixing ratio
    # axs[0].plot(mixing_ratios['N2'], Tden, label='N2')
    # axs[0].plot(mixing_ratios['CO'], Tden, label='CO')
    # Number mixing ratio
    axs[0].plot(N2den / Tden, Tden, label='N2')
    axs[0].plot(COden /Tden, Tden, label='CO')
    axs[0].plot(CHden / Tden, Tden, label='CH4')
    axs[0].set_xlabel('Mixing ratio')
    axs[0].set_ylabel('Total Density (cm$^{-1}$)')



    axs[1].set_prop_cycle('color', list(cm))
    axs[1].plot(N2den, alt, label='N$_2$')
    axs[1].plot(COden, alt, label='CO')
    # axs[1].plot(CHden, alt, label='CH4')
    # axs[1].plot(Cden, alt, label='C')
    axs[1].set_xlabel('Density (cm$^{-1}$)')
    axs[1].set_ylabel('Altitude (km)')

    axs[0].legend()
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[1].set_xscale('log')
    # axs[1].set_yscale('log')
    # axs[2].set_xscale('log')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_Appr4_mixratio.png', dpi=120)
    plt.show()



    veralts, ver, verlabels, _ = readstd(verfile)
    veralts, photover, photoverlabels, _ = readstd(photoverfile)
    N2LBH = (ver[:, np.where(np.array(verlabels) == 'N2+e LBH')[0]]).flatten()
    N21493 = (ver[:, np.where(np.array(verlabels) == 'N2+e 1493 A')[0]]).flatten() + (photover[:, np.where(np.array(photoverlabels) == 'N2+(HP+H)+hv 1493 A')[0]]).flatten()

    CO4PG = (ver[:, np.where(np.array(verlabels) == 'CO+e 4PG')[0]]).flatten()
    fig, axs = plt.subplots(2, 1, figsize=(8, 8), dpi=100)
    plt.subplots_adjust(hspace=0.4)
    axs[0].set_prop_cycle('color', list(cm))
    # axs[0].plot(N2LBH, veralts, label='N$_2$ LBH')
    axs[0].plot(N21493, veralts, color='mediumpurple', label='N$_2$ 149.3 nm')
    axs[0].plot(CO4PG, veralts, label='CO 4PG')

    axs[0].set_xscale('log')

    ax2 = axs[0].twiny()
    ax2.set_prop_cycle('color', list(cm))
    ax2.plot(N2den, alt, label='N$_2$ Den', linestyle='dashed')
    ax2.plot(COden, alt, label='CO Den', linestyle='dashed')
    ax2.set_xscale('log')
    axs[0].legend()
    axs[0].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    ax2.set_xlabel('Density (cm$^{-3}$)')
    axs[0].set_ylabel('Altitude (km)')
    ax2.legend(loc='lower left')

    # axs[1].set_prop_cycle('color', list(cm))
    # axs[1].plot(N2den / Tden, Tvcolden, label='N$_2$')
    # axs[1].plot(COden / Tden, Tvcolden, label='CO')
    # # axs[1].plot(CHden / Tden, Tvcolden, label='CH4')
    # axs[1].set_xlabel('Mixing ratio')
    # axs[1].set_ylabel('Column Density (cm$^{-2}$)')
    # axs[1].invert_yaxis()
    # axs[1].set_yscale('log')
    # axs[1].set_xscale('log')
    # axs[1].legend()


    from alice_auric import get_tau, calc_int_prof
    [alt_profile, wave_profile, synspect, ver, lbh_tau] = get_tau('[N2]', 'N2+e 1493 A', 'n2_ion.sig', normfile='n2_lbh.syn', photovername='N2+(HP+H)+hv 1493 A')
    n2_int_profile = calc_int_prof(ver, wave_profile, synspect, lbh_tau, alt_profile)

    [co_alt_profile, wave_profile, synspect, ver, co_tau] = get_tau('[CO]', 'CO+e 4PG', 'co_ion.sig', normfile='co_4pg.syn')
    co_int_profile = calc_int_prof(ver, wave_profile, synspect, co_tau, co_alt_profile)

    intalts, ints, intlabels, _ = readstd(intfile)
    #N2LBHint = (ints[:, np.where(np.array(intlabels) == 'N$_2$ 1493')[0]]).flatten()
    #CO4PGint = (ints[:, np.where(np.array(intlabels) == 'CO+e 4PG')[0]]).flatten()
    N2LBHintT = np.abs(scipy.integrate.cumulative_trapezoid(n2_int_profile, x=alt_profile, initial=0)) + n2_int_profile[0]
    CO4PGintT = np.abs(scipy.integrate.cumulative_trapezoid(co_int_profile, x=co_alt_profile, initial=0)) + co_int_profile[0]
    ax_left = axs[1]
    ax_right = ax_left.twinx()

    # N2vcolden_int = np.interp(alt_profile, alt, N2vcolden)

    ax_left.set_prop_cycle('color', list(cm))
    ax_left.plot(N2LBHintT/N2LBHintT[-1] , N2vcolden, label='N$_2$ 149.3 nm')
    ax_left.plot(CO4PGintT/CO4PGintT[-1] , N2vcolden, label='CO 4PG')

    print(f'N2 95% at {alt_profile[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))+1]}')
    print(f'N2 density at rollover: {N2vcolden[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))+1]}')
    print(f'CO2 95% at {alt_profile[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))]}')
    ax_left.set_xlabel('Fraction of total intensity')
    ax_left.set_ylabel('N$_2$ Column Density (cm$^{-2}$)')
    ax_left.set_yscale('log')
    ax_left.invert_yaxis()

    ax_right.set_yscale('log')
    ax_right.invert_yaxis()
    ax_right.set_ylim(ax_left.get_ylim())

    left_yticks = ax_left.get_yticks()
    valid_ticks = left_yticks[(left_yticks >= np.min(N2vcolden)) & (left_yticks <= np.max(N2vcolden))]
    # Further reduce number of ticks if too many
    if len(valid_ticks) > 8:
        valid_ticks = valid_ticks[::len(valid_ticks)//8]

    # Interpolate altitude values corresponding to these N2vcolden ticks
    alt_ticks = np.interp(np.log(valid_ticks), np.log(N2vcolden), alt_profile)  # reverse arrays due to inverted axis
    # alt_ticks = [2000, 1500, 1000, 500, 0] # Something off about the interpolation. Making ticks match original altitude plot

    ax_right.set_yticks(valid_ticks)
    ax_right.set_yticklabels([f'{alt:.0f}' for alt in alt_ticks])
    ax_right.set_ylabel('Altitude (km)', color='green')
    ax_right.tick_params(axis='y', labelcolor='green')

    ax_left.legend(loc='best')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_Appr4_ver.png', dpi=120)
    plt.show()

    return

    from scipy.signal import savgol_filter
    obstype = 'PC_Airglow_Appr_4' #PC_AIRGLOW_APPR_3
    obstype = ['PC_Airglow_Appr_4', 'PC_AIRGLOW_FILL_0', 'PC_AIRGLOW_APPR_3', 'PC_AIRGLOW_APPR_2', 'PC_AIRGLOW_FILL_2_AH', 'P_COLOR_2', 'P_Alice_Airglow_Held_1Dump','P_LEISA_HiResDump']  # PC_AIRGLOW_APPR_3
    rows = np.arange(14, 18)
    alice_data = load_full_mission(obstype)
    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=obstype, mean=None, rowselect=rows, alt=0,
                                                                     alt_width=None, center=None)

    top = [1555, 1570] # C 1561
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
    fig, axs = plt.subplots(3, 1, figsize=(10,8))
    fig.subplots_adjust(hspace=0.5)

    import xarray as xr
    from sklearn.linear_model import LinearRegression
    see_file = os.path.join(get_conf_val("misc_data_path"), 'see__L3_2015195_012_01.ncdf')
    see_spec = xr.open_mfdataset(see_file, data_vars=['line', 'sp'])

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
        int_top[i] = np.trapz(currad[wt], curwave[wt])#/np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wt+len(wt)] , curwave[wt+len(wt)])
        int_bottom[i] = np.trapz(currad[wb], curwave[wb])#/np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wb+len(wb)] , curwave[wb+len(wb)])

        if currad[whigh] > 2* currad[wlow]:
            int_top[i] = np.nan
            int_bottom[i] = np.nan
            ave_drop += currad
            rows_dropped[ispectra[1][i]]+=1
            continue
        if int_top[i]/int_bottom[i] > 0.8:
            # axs[0].plot(curwave, currad, '-.', color='orange')
            ave_bad += currad
        else:
            # axs[0].plot(curwave, currad, '-.', color='blue')
            ave_good += currad
        int_total[i] = np.trapz(currad, curwave)

    axs[0].hist(int_top, bins=20, label='CO', alpha=0.7, edgecolor='cyan')
    axs[0].hist(int_bottom, bins=20, label='N2', alpha=0.7, edgecolor='red')
    axs[0].set_xlabel('Intensity (R)')
    axs[0].set_ylabel('Count')
    axs[0].legend()

    print(np.c_[np.arange(33), rows_dropped])
    axs[1].plot(curwave, ave_good/len(np.where(int_top/int_bottom < 0.8)[0]), color='blue', label='<0.8 int ratio')
    axs[1].plot(curwave, ave_bad / len(np.where(int_top / int_bottom > 0.8)[0]), color='orange', label='>0.8 int ratio')
    axs[1].plot(curwave, ave_drop / len(np.where(int_top / int_bottom > 0.8)[0]), color='red', label='Dropped')
    axs[1].set_xlabel('Wavelength (A)')
    axs[1].set_ylabel('Intensity average')
    axs[1].legend()
    # axs[0].set_xlim([1400, 1700])
    axs[1].set_xlim([1400, 1700])
    # axs[0].set_ylim([0, 7])
    axs[1].set_ylim([0.7, 3])
    for row in rows:
        w = np.where(ispectra[1] == row)
        currad = sp.signal.savgol_filter(np.nanmedian(counts[ispectra[0][w], ispectra[1][w], :], axis=0), 5, 1)

        axs[2].plot(curwave, currad, label=f'Row {row}')

    axs[2].set_xlim([1400, 1700])
    axs[2].set_ylim([0.5, 3])
    axs[2].set_xlabel('Wavelength (A)')
    axs[2].set_ylabel('Intensity average')
    axs[2].legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_{obstype}_quality.png', dpi=120)
    plt.show()


    fig, axs = plt.subplots(3, 1)
    fig.subplots_adjust(hspace=0.5)


    axs[0].hist(int_top/int_bottom)
    from scipy.stats import linregress
    a, b, r_value, p_value, _ = linregress(int_bottom, int_top)
    # axs[0].plot(int_bottom, int_bottom*a+b, linestyle='dashed', color='black')
    axs[0].set_xlabel(f'{bottom[0]} - {bottom[1]} A')
    axs[0].set_ylabel(f'{top[0]} - {top[1]} A')
    axs[0].text(0.9, 0.95, f'Ratio {a:0.2f} - r^2 {r_value**2:0.2f}', horizontalalignment='right', verticalalignment='top', transform=axs[0].transAxes, fontsize=7)

    axs[1].scatter(alice_data['LAT'][ispectra[0][:], ispectra[1][:]], alice_data['LON'][ispectra[0][:], ispectra[1][:]])
    axs[1].set_xlabel('Latitude')
    axs[1].set_ylabel('Longitude')

    axs[2].scatter(alice_data['ALT'][ispectra[0][:], ispectra[1][:]], alice_data['SZA'][ispectra[0][:], ispectra[1][:]])
    axs[2].set_xlabel('Altitude')
    axs[2].set_ylabel('SZA')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_{obstype}_coverage.png', dpi=120)
    plt.show()


def Test_Find_Geom_pattern():
    """ Look for patterns between geometric properties of observation and LUT results """

    lut_postfix = 'LUT_Steffl'
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()
    obstypes = alice_data['obstype'].values
    ispectra = (obstypes != 'Null')  # Just to fill a truth array
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 1000).compute(),
                                                                             drop=True).where(
        (alice_data.SZA < 90).compute(), drop=True)

    wavelength = slice_data.wavelength.values
    spectra = alice_data['spectra']
    counts = alice_data['counts']
    time = alice_data['time']

    n_obs = np.prod(slice_data.ALT.shape)

    top = [1555, 1570]  # C 1561
    top = [1590, 1605]  # CO 4PG (0, 1) Steffl Table 4
    # top = [1650, 1660] # CO 4PG (2,0)
    bottom = [1480, 1500]
    import warnings
    warnings.filterwarnings("ignore")

    high_r_squared_vars = []
    best = {}
    variables = ['LAT', 'LON', 'ALT']
    for variable in variables:
        best[variable] = 0

    tops = [1561, 1597, 1653]
    bottoms = [980, 1085, 1134, 1200, 1383, 1415, 1464, 1493, 1689]

    for test_top in tqdm.tqdm(tops):
        for test_bottom in bottoms:
            for top_width in range(5, 75, 10):
                for bottom_width in range(5, 75, 10):
                    top = [test_top - top_width, test_top + top_width]
                    bottom = [test_bottom - bottom_width, test_bottom + bottom_width]
                    if min(top[1], bottom[1]) - max(top[0], bottom[0]) >= 0:
                        continue

                    try:
                        lut, int_top, int_bottom, int_total, ratios, szas = read_lookup_table(lut_postfix=lut_postfix, co_range=top, n2_range=bottom, plot=False)
                    except ValueError:
                        continue
                    int_ratio = Get_Int_Ratio(slice_data, top, bottom)
                    sigmacon2 = lut(int_ratio, slice_data.SZA) #lookup_values(int_ratio, slice_data.SZA, lut_postfix=lut_postfix)

                    for variable in variables:
                        x = slice_data[variable]
                        y = sigmacon2

                        try:
                            mask = ~np.isnan(x) & ~np.isnan(y)
                            if np.sum(mask.values) < 8: # If there's very little valid data, skip it
                                continue
                            slope, intercept, r_value, pvalue, std_err = mstats.linregress(x.values[mask], y[mask])
                        except:
                            continue

                        # Calculate r-squared value
                        r_squared = r_value ** 2
                        if best[variable] < r_squared:
                            best[variable] = r_squared
                        # if np.abs(r_squared) > 0.9:
                            high_r_squared_vars.append((variable, test_top, test_bottom, top_width, bottom_width, r_squared))
                            print(variable, test_top, test_bottom, top_width, bottom_width, r_squared)

    print(high_r_squared_vars)


def Get_Int_Ratio(slice_data, top, bottom):
    """
    Get intensity ratio from sliced xarray, given integration ranges
    :param slice_data: xarray with obsrevation data
    :param top: wavelength range of CO
    :param bottom: wavelength range of N2
    :return: Intensity ratio from sliced xarray
    """
    int_top = slice_data.counts.sel(wavelength=slice(top[0], top[1])).integrate("wavelength")
    int_bottom = slice_data.counts.sel(wavelength=slice(bottom[0], bottom[1])).integrate("wavelength")
    return int_top / int_bottom


def Get_Solar_Scale():
    """ Plot SEE spectrum along with observed data """
    see_spec = xr.open_mfdataset(f'{get_conf_val("misc_data_path")}see__L3_2015195_012_01.ncdf',
                                 data_vars=['line', 'sp'])
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()
    obstypes = alice_data['obstype'].values
    import warnings
    warnings.filterwarnings("ignore")

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 1000).compute(),
                                                                             drop=True).where(
        (alice_data.SZA < 90).compute(), drop=True)

    slice_data['time'] = [datetime.strptime(i, '%Y-%m-%dT%H:%M:%S.%f') for i in slice_data.time.values]

    obstype = 'PC_Airglow_Appr_4'
    int_top_obs = slice_data.sel(wavelength=slice(1500, 1800)).where(slice_data.obstype == obstype).spectra.integrate("time")

    fig, axs = plt.subplots(figsize=(10, 12))
    plt.plot(slice_data.wavelength.sel(wavelength=slice(1500, 1800)).values, int_top_obs.values)
    plt.plot(see_spec['SP.WAVE'].values[0] * 10., see_spec['SP.FLUX'].values[0], label='SEE')
    # axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    # axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    # axs[0].set_xlabel('Time (H:M of 2015-07-15)')
    fig.autofmt_xdate()
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'SEE_comparison.png'), dpi=200)
    plt.show()


def wavelet_denoising(x, wavelet=None, level=1):
    """ Approximate wavelet denoising"""
    if wavelet is None:
        wavelet = 'sym20'
    finite_mask = np.isfinite(x)
    xtemp = x[finite_mask]
    coeff = wavedec(xtemp, wavelet, mode="per")
    approx = coeff[0]
    details_n = coeff[1:]
    details_nb = _neigh_block(details_n, len(xtemp), 0.8)
    result = waverec([approx] + details_nb, wavelet, mode='per')

    xfinal = np.copy(x)
    xfinal[finite_mask] = result
    return xfinal

# https://github.com/CSchoel/learn-wavelets/blob/main/wavelet-denoising.ipynb
def _neigh_block(details, n, sigma):
    res = []
    L0 = int(np.log2(n) // 2)
    L1 = max(1, L0 // 2)
    L = L0 + 2 * L1
    def nb_beta(sigma, L, detail):
        S2 = np.sum(detail ** 2)
        lmbd = 4.50524 # solution of lmbd - log(lmbd) = 3
        beta = (1 - lmbd * L * sigma**2 / S2)
        return max(0, beta)
    for d in details:
        d2 = d.copy()
        for start_b in range(0, len(d2), L0):
            end_b = min(len(d2), start_b + L0)
            start_B = start_b - L1
            end_B = start_B + L
            if start_B < 0:
                end_B -= start_B
                start_B = 0
            elif end_B > len(d2):
                start_B -= end_B - len(d2)
                end_B = len(d2)
            assert end_B - start_B == L
            d2[start_b:end_b] *= nb_beta(sigma, L, d2[start_B:end_B])
        res.append(d2)
    return res



def test_wavelets():
    """ Test wavelet denoising on ALICE observation data """
    basepath = os.path.join(get_conf_val("auric_run_path"), "providedverify", '')

    [wave4PG, CO4PG, _, _] = readstd(basepath + 'co_4pg.syn')

    wavein = wave4PG
    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3'],
    #                                                                  mean=1, rowselect=range(16, 17), alt=None)

    mask_in = [1350, 1630]

    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()

    conditions = (
            (alice_data.ALT < 2000) &
            (alice_data.SZA < 100) &
            (

                    (alice_data.obstype == 'PC_AIRGLOW_APPR_3') |
                    (alice_data.obstype == 'PC_AIRGLOW_APPR_2') |
                    (alice_data.obstype == 'PC_AIRGLOW_APPR_1b')
            )
    ).compute()
    slice_data = alice_data.where(conditions, drop=True).sel(detector_row=slice(rows[0], rows[-1]))
    wavelength = slice_data.wavelength.values
    w = np.where((wavelength > 1400) & (wavelength < 1470))

    cowavelength, cospectra, coerror, cocounts = combine_spectra(slice_data, 'time', smooth=False)
    plt.plot(cowavelength, cospectra, label='Unsmoothed')

    for wavelet in ['coif12', 'sym12', 'sym20', 'db22', 'db32', 'savgol']:
        try:
            cowavelength, cospectra, coerror, cocounts = combine_spectra(slice_data, 'time', smooth=True, wavelet = wavelet)
            plt.plot(cowavelength, cospectra, label=wavelet)
        except Exception as e:
            print(e)
            pass
    plt.xlim(1300,1700)
    plt.ylim(0, 30)
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'coadding_methods.png'), dpi=200)
    plt.show()



def interp_new_strobel():
    """ Take Strobel digitized spectra and interpolate to an AURIC atmosphere grid """
    atmosfile = os.path.join(get_conf_val("auric_run_path"), "LUT_test_steffl_newdata", "co_1_0_sza_30", "atmos.dat")
    new_n2 = os.path.join(get_conf_val("misc_data_path"), "Strobel2017N2.csv")
    new_ch4 = os.path.join(get_conf_val("misc_data_path"), "Strobel2017CH4.csv")
    alt, den_interp = interp_den_to_auric_atmos(atmosfile, new_n2, interp_log=True, shift_alt=-1188.3)
    print('[N2]')
    print_source(den_interp)

    alt, den_interp = interp_den_to_auric_atmos(atmosfile, new_ch4, interp_log=True, shift_alt=-1188.3)
    print('[CH4]')
    print_source(den_interp)

def comp_see():
    see_spec = xr.open_mfdataset(f'{get_conf_val("misc_data_path")}see__L3_2015195_012_01.ncdf', data_vars=['line', 'sp'])
    plt.plot(see_spec['SP.WAVE'].values[0] * 10., see_spec['SP.FLUX'].values[0])


    see_spec2 = np.genfromtxt(f'{get_conf_val("misc_data_path")}see_steffl_digitized.csv', delimiter=',', skip_header=1)
    plt.plot(see_spec2[:,0], see_spec2[:,1]/np.nanmax(see_spec2[:,1])*np.nanmax(see_spec['SP.FLUX'].values[0])) #-5?
    plt.xlim([1500, 1600])
    plt.ylim([0, 0.002])
    plt.show()
    ignore=1

def MLR_Comparison():
    # test_wavelets()
    # opt_mlr()

    basepath = os.path.join(get_conf_val("auric_run_path"), "providedverify", '')

    [wave4PG, CO4PG, _, _] = readstd(basepath + 'co_4pg.syn')

    wavein = wave4PG
    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3'],
    #                                                                  mean=1, rowselect=range(16, 17), alt=None)

    mask_in = [1370, 1610] #1630


    lut_postfix = 'LUT_Steffl'
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()

    obs_conditions = (
            (
                    # (alice_data.obstype == 'PC_AIRGLOW_APPR_3') |
                    (alice_data.obstype == 'PC_Airglow_Appr_4')
                    # (alice_data.obstype == 'PC_AIRGLOW_APPR_2') |
                    # (alice_data.obstype == 'PC_AIRGLOW_APPR_1b') |
                    # (alice_data.obstype == 'P_Alice_Airglow_Held_1Dump')
            )
    ).compute()
    alice_obsslice = alice_data.where(obs_conditions, drop=True)
    alice_rowslice = alice_obsslice.sel(detector_row=rows)
    alt_condition = (alice_rowslice.ALT < 500).compute()
    slice_data = alice_rowslice.where(alt_condition, drop=True)

    wavelength = slice_data.wavelength.values
    spectra = slice_data.spectra.values
    error = slice_data.errors.values

    wavelength += 3.0

    target_wavelength = 1493
    index_1493 = np.argmin(np.abs(wavelength - target_wavelength))

    # Define a threshold for strong signal detection
    threshold_factor = 1.1

    # Initialize the plot

    latitudes = []
    longitudes = []
    altitudes = []
    szas = []
    emas = []
    obstypes = []
    rows = []
    peak_intensities = []
    spectras = []
    fits = []
    components = {}

    coadd=0

    # Loop through each spectrum
    for i in range(spectra.shape[0]-coadd):

        cowavelength, cospectra, coerror, cocounts = combine_spectra(slice_data.isel(time=slice(i, i + coadd + 1)), 'time', smooth=True)

        # Remove background
        w = np.where((wavelength > 1400) & (wavelength < 1470))
        spectrum = spectra[i, 0, :] #- np.nanmin(spectra[i, 0, w])
        error_i = coerror #[i, 0, :]
        spectrum = sp.signal.savgol_filter(spectrum, 5, 1, mode='nearest')
        error_si = sp.signal.savgol_filter(error_i, 5, 1, mode='nearest')
        background = np.nanmin(spectrum[w])
        # spectrum -= background*0.9

        [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavelength, spectrum, mask_in, properror=error_si,
                                                         disk=True, basedir=basepath)



        if 1:
            logger.info('Testing fit of coadded spectra via astropy and specutils')
            cowavelength, cospectra, coerror, cocounts = combine_spectra(slice_data, 'time', smooth=True)
            plt.show()
            plt.plot(cowavelength,cospectra/coerror)
            plt.ylabel('SNR')
            plt.xlabel('Wavelength (A)')
            plt.xlim([1300, 1700])
            plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'coadded_snr.png'), dpi=200)
            plt.show()

            cowavelength += 3.0
            background = np.nanmin(cospectra[w])
            cospectra -= background*0.9



            [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, cowavelength, cospectra, mask_in, properror=coerror,
                                                             disk=True, basedir=basepath, plot=True)


            if type(slice_data.time.values[0]) != np.datetime64:
                slice_data['time'] = [datetime.strptime(i, '%Y-%m-%dT%H:%M:%S.%f') for i in slice_data.time.values]
            spectrumsum = np.sqrt(slice_data.spectra.sum('time')[0, :]**2)
            error_i = np.sqrt(slice_data.errors.sum('time')[0, :]**2)
            spectrumsum = sp.signal.savgol_filter(spectrumsum, 5, 1, mode='nearest')
            error_si = sp.signal.savgol_filter(error_i, 5, 1, mode='nearest')

            w = np.where((wavelength > 1350) & (wavelength < 1470))
            background = np.nanmin(spectrumsum[w])
            spectrumsum -= background*0.9

            [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavelength, spectrumsum, mask_in, properror=error_si,
                                                             disk=True, basedir=basepath)

            print(corr, spectrumsum[index_1493] / error_si[index_1493])
            plot_fit_comp(wavelength, spectrumsum, wavelength, fit, X, coef, namevec,
                          labels=['Data', 'Fit'],
                          legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'},
                          title='Sum PC_Airglow_Appr_4',
                          xrange=mask_in, dataerror=error_i, plotdir=os.path.join(get_conf_val("plot_path"), 'Misc'), addresiduals=True)

        spectras.append(spectrum)
        fits.append(fit)
        latitudes.append(slice_data.LAT.values[i])
        longitudes.append(slice_data.LON.values[i])
        altitudes.append(slice_data.ALT.values[i])
        szas.append(slice_data.SZA.values[i])
        emas.append(slice_data.EMI.values[i])
        obstypes.append(slice_data.obstype.values[i])
        peak_intensities.append(spectrum[index_1493])
        for iname, name in enumerate(namevec):
            if name in components:
                components[name].append(X[:, iname]*coef[iname])
            else:
                components[name] = [X[:, iname] * coef[iname]]
            if name == 'N I 149.3':
                wi = namevec.index('LBH')
                combined = (X[:, iname] * coef[iname]) + (X[:, wi] * coef[wi])
                if 'Ncombined' not in components:
                    components['Ncombined'] = [combined]
                else:
                    components['Ncombined'].append(combined)

    fig, axs = plt.subplots(4, 1, figsize=(10, 12))

    mask_spectra = (wavelength >= wavelength[index_1493 - 40]) & (wavelength <= wavelength[index_1493 + 40])
    for axi in range(len(axs)):
        axs[axi].set_xlabel('Wavelength (A)')
        axs[axi].set_xlim([wavelength[index_1493 - 40], wavelength[index_1493 + 20]])
        axs[axi].set_ylabel(f'Radiance (R/A)')

    from matplotlib import colors, cm
    unique_obstypes = sorted(list(set([i[0] for i in obstypes])))
    # colors = plt.get_cmap('tab10', len(unique_obstypes))
    norm = colors.Normalize(vmin=0, vmax=len(unique_obstypes), clip=True)
    mapper = cm.ScalarMappable(norm=norm, cmap=cm.rainbow)

    # cowavelength, cospectra, coerror, cocounts = combine_spectra(slice_data, 'time')
    # axs[0].plot(cowavelength[mask_spectra], cospectra[mask_spectra]/(spectra.shape[0]+1), color='black', linewidth=1, linestyle='dashed')
    plotted_labels = {}
    for iobs, obstype in enumerate(unique_obstypes):
        indices = [i for i, x in enumerate(obstypes) if x == obstype]
        for i in indices:
            if 1 or spectras[i][index_1493] > threshold_factor * np.mean(
                    spectras[i][max(0, index_1493 - 10):min(len(spectras[i]), index_1493 + 10)]):

                axs[0].plot(wavelength[mask_spectra], spectras[i][mask_spectra], color=mapper.to_rgba(unique_obstypes.index(obstype)), linewidth=0.7)

                axs[1].plot(wavelength[mask_spectra], fits[i][mask_spectra], color=mapper.to_rgba(unique_obstypes.index(obstype)))

                axs[2].plot(wavelength[mask_spectra], components['N I 149.3'][i][mask_spectra], color=mapper.to_rgba(unique_obstypes.index(obstype)))
                if obstype not in plotted_labels:
                    axs[3].plot(wavelength[mask_spectra], components['CO 4PG'][i][mask_spectra],
                                color=mapper.to_rgba(unique_obstypes.index(obstype)), label=obstype)
                    plotted_labels[obstype] = True
                else:
                    axs[3].plot(wavelength[mask_spectra], components['CO 4PG'][i][mask_spectra],
                                color=mapper.to_rgba(unique_obstypes.index(obstype)))
                # axs[3].plot(wavelength[mask_spectra], components['CO 4PG'][i][mask_spectra], color=mapper.to_rgba(unique_obstypes.index(obstype)),  label=obstype)

    axs[1].set_ylabel('Total Fit Radiance (R)')
    axs[2].set_ylabel('N I 1493 Fit Radiance (R)')
    axs[3].set_ylabel('CO 4PG Fit Radiance (R)')
    axs[3].legend(title='ObsType', bbox_to_anchor=(0.95, 0), loc="lower right", bbox_transform=fig.transFigure, ncol=4)

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'AirglowAppr4_mlr_sample.png'), dpi=200)
    plt.show()



    top = [1590, 1605]  # CO 4PG (0, 1) Steffl Table 4
    bottom = [1485, 1500]

    slice_data = slice_data.assign(fit_co=(("time", "detector_row", "wavelength"), np.expand_dims(components['CO 4PG'], axis=1)))
    slice_data = slice_data.assign(fit_n2=(("time", "detector_row", "wavelength"), np.expand_dims(components['Ncombined'], axis=1)))
    slice_data = slice_data.assign(fit_total=(("time", "detector_row", "wavelength"), np.expand_dims(fits, axis=1)))

    if 'SEE' in components:
        int_without_see = slice_data.spectra - np.expand_dims(components['SEE'], axis=1)
    else:
        int_without_see = slice_data.spectra
    int_top = int_without_see.sel(wavelength=slice(top[0], top[1])).fillna(0).integrate("wavelength")
    int_bottom = int_without_see.sel(wavelength=slice(bottom[0], bottom[1])).fillna(0).integrate("wavelength")
    int_top_fit = slice_data.fit_co.sel(wavelength=slice(top[0], top[1])).fillna(0).integrate("wavelength")
    int_bottom_fit = slice_data.fit_n2.sel(wavelength=slice(bottom[0], bottom[1])).fillna(0).integrate("wavelength")
    int_total = slice_data.spectra.sel(wavelength=slice(bottom[0], top[1])).fillna(0).integrate("wavelength")
    int_total_fit = slice_data.fit_total.sel(wavelength=slice(bottom[0], top[1])).fillna(0).integrate("wavelength")
    int_total_n2_fit = slice_data.fit_n2.sel(wavelength=slice(bottom[0], top[1])).fillna(0).integrate("wavelength")
    int_total_co_fit = slice_data.fit_co.sel(wavelength=slice(bottom[0], top[1])).fillna(0).integrate("wavelength")

    int_lya = slice_data.spectra.sel(wavelength=slice(1200, 1220)).fillna(0).integrate("wavelength")
    int_ratio = int_top/int_bottom
    int_ratio_fit = int_top_fit/int_bottom_fit
    int_ratio_whole_fit = int_total_co_fit/int_total_n2_fit

    sigmacon2 = lookup_values(int_ratio, slice_data.SZA, top=top, bottom=bottom, lut_postfix=lut_postfix)
    sigmacon2_fit = lookup_values(int_ratio_fit, slice_data.SZA, top=top, bottom=bottom, lut_postfix=lut_postfix)
    sigmacon2_fit_whole = lookup_values(int_ratio_whole_fit, slice_data.SZA, top=top, bottom=bottom, lut_postfix=lut_postfix)

    if 0:
        fig, axs = plt.subplots(5, 1, figsize=(10, 12))

        mask_spectra = (wavelength >= wavelength[index_1493 - 40]) & (wavelength <= wavelength[index_1493 + 40])
        axs[0].set_xlabel('Wavelength')
        axs[0].set_xlim([wavelength[index_1493 - 40], wavelength[index_1493 + 40]])
        axs[0].set_ylabel(f'Radiance (R/A)')

        axs[1].set_xlabel('Latitude')
        axs[1].set_ylabel(f'Radiance (R/A)')

        axs[2].set_xlabel('Longitude')
        axs[2].set_ylabel(f'Radiance (R/A)')

        axs[3].set_xlabel('Altitude')
        axs[3].set_ylabel(f'Radiance (R/A)')

        from matplotlib import colors, cm
        unique_obstypes = sorted(list(set([i[0] for i in obstypes])))
        norm = colors.Normalize(vmin=0, vmax=len(unique_obstypes), clip=True)
        mapper = cm.ScalarMappable(norm=norm, cmap=cm.rainbow)

        for iobs, obstype in enumerate(unique_obstypes):
            indices = [i for i, x in enumerate(obstypes) if x == obstype]
            for i in indices:
                axs[0].plot(wavelength[mask_spectra], spectras[i][mask_spectra],
                            color=mapper.to_rgba(unique_obstypes.index(obstype)), linewidth=0.7)

            axs[1].scatter([latitudes[i] for i in indices], [int_top[i] for i in indices],color='red')
            axs[1].scatter([latitudes[i] for i in indices], [int_top_fit[i] for i in indices], color='pink')
            axs[1].scatter([latitudes[i] for i in indices], [int_bottom[i] for i in indices], color='blue')
            axs[1].scatter([latitudes[i] for i in indices], [int_bottom_fit[i] for i in indices], color='purple')

            axs[2].scatter([longitudes[i] for i in indices], [int_top[i] for i in indices], color='red')
            axs[2].scatter([longitudes[i] for i in indices], [int_top_fit[i] for i in indices], color='pink')
            axs[2].scatter([longitudes[i] for i in indices], [int_bottom[i] for i in indices], color='blue')
            axs[2].scatter([longitudes[i] for i in indices], [int_bottom_fit[i] for i in indices], color='purple')

            axs[3].scatter([altitudes[i] for i in indices], [int_top[i] for i in indices], color='red')
            axs[3].scatter([altitudes[i] for i in indices], [int_top_fit[i] for i in indices], color='pink')
            axs[3].scatter([altitudes[i] for i in indices], [int_bottom[i] for i in indices], color='blue')
            axs[3].scatter([altitudes[i] for i in indices], [int_bottom_fit[i] for i in indices], color='purple')


            axs[4].scatter([int_top[i] for i in indices], [int_bottom[i] for i in indices], color='red', label='Integrated')
            axs[4].scatter([int_top_fit[i] for i in indices], [int_bottom_fit[i] for i in indices], color='purple', label='MLR')
            axs[4].plot([0.1, 100], [0.1, 100], color='grey', linestyle='dashed')

        axs[4].set_xscale('log')
        axs[4].set_yscale('log')
        axs[4].set_xlabel('Integrated CO 4PG')
        axs[4].set_ylabel('Integrated N2')
        axs[4].legend(loc="upper left")

        plt.tight_layout()
        plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_obs_geom.png'), dpi=200)
        plt.show()

    #####
    # Same plot but with just the MLR
    fig, axs = plt.subplots(4, 1, figsize=(8, 11))

    mask_spectra = (wavelength >= wavelength[index_1493 - 40]) & (wavelength <= wavelength[index_1493 + 40])

    axs[0].set_xlabel('Latitude')
    axs[0].set_ylabel(f'Radiance (R/nm)')

    axs[1].set_xlabel('Longitude')
    axs[1].set_ylabel(f'Radiance (R/nm)')



    from matplotlib import colors, cm
    unique_obstypes = sorted(list(set([i[0] for i in obstypes])))
    norm = colors.Normalize(vmin=0, vmax=len(unique_obstypes), clip=True)
    mapper = cm.ScalarMappable(norm=norm, cmap=cm.rainbow)

    axs[0].scatter(latitudes, int_top_fit*10, color='red', label=f'CO 4PG: {np.nanmean(int_top_fit*10):3.1f}+-{np.nanstd(int_top_fit*10):3.1f} R/nm')
    axs[0].scatter(latitudes, int_bottom_fit*10, color='blue', label=f'N I 149.3 nm: {np.nanmean(int_bottom_fit*10):3.1f}+-{np.nanstd(int_bottom_fit*10):3.1f} R/nm')
    axs[0].legend(loc='upper right')

    axs[1].scatter(longitudes, int_top_fit*10, color='red')
    axs[1].scatter(longitudes, int_bottom_fit*10, color='blue')

    # axs[2].scatter(szas, int_top_fit*10, color='red')
    # axs[2].scatter(szas, int_bottom_fit*10, color='blue')
    axs[2].scatter(szas, emas, color='purple')
    axs[2].plot([10, 100], [10, 100], color='grey', linestyle='dashed')
    axs[2].set_xlabel('Solar Zenith Angle (deg)')
    axs[2].set_ylabel(f'Emission Angle (deg)')

    axs[3].scatter(int_top_fit*10, int_bottom_fit*10, color='purple',
                   label='MLR')
    axs[3].plot([1, 100], [1, 100], color='grey', linestyle='dashed')

    axs[3].set_xscale('log')
    axs[3].set_yscale('log')
    axs[3].set_xlabel('Integrated CO 4PG (R/nm)')
    axs[3].set_ylabel('Integrated N$_2$ (R/nm)')
    axs[3].set_xlim([10, 70])
    axs[3].set_ylim([10, 70])
    # axs[4].legend(loc="upper left")

    plt.tight_layout()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_obs_geom_mlr.png'), dpi=80)
    plt.show()


    ###################
    # Same but ratio instead of points

    fig, axs = plt.subplots(4, 1, figsize=(8, 11))

    mask_spectra = (wavelength >= wavelength[index_1493 - 40]) & (wavelength <= wavelength[index_1493 + 40])

    axs[0].set_xlabel('Latitude')
    axs[0].set_ylabel(f'Radiance Ratio')

    axs[1].set_xlabel('Longitude')
    axs[1].set_ylabel(f'Radiance Ratio')

    axs[2].set_xlabel('Solar Zenith Angle (deg)')
    axs[2].set_ylabel(f'Radiance Ratio')

    from matplotlib import colors, cm
    unique_obstypes = sorted(list(set([i[0] for i in obstypes])))
    norm = colors.Normalize(vmin=0, vmax=len(unique_obstypes), clip=True)
    mapper = cm.ScalarMappable(norm=norm, cmap=cm.rainbow)

    axs[0].scatter(latitudes, int_top_fit/int_bottom_fit, color='red', label='CO 4PG/N I 149.3')
    axs[0].legend(loc='upper right')

    axs[1].scatter(longitudes, int_top_fit/int_bottom_fit, color='red')

    axs[2].scatter(szas, int_top_fit/int_bottom_fit, color='red')

    axs[3].scatter(int_top_fit*10, int_bottom_fit*10, color='purple',
                   label='MLR')
    axs[3].plot([0.1, 10], [0.1, 10], color='grey', linestyle='dashed')

    axs[3].set_xscale('log')
    axs[3].set_yscale('log')
    axs[3].set_xlabel('Integrated CO 4PG (R/nm)')
    axs[3].set_ylabel('Integrated N$_2$ (R/nm)')
    axs[3].set_xlim([1, 100])
    axs[3].set_ylim([1, 100])

    plt.tight_layout()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_obs_geom_mlr_ratio.png'), dpi=80)
    plt.show()


    ####################
    # Histogram of parameters

    fig, axs = plt.subplots(2, 2, figsize=(8, 11))
    axs = axs.flatten()

    axs[0].set_xlabel('Latitude')
    axs[1].set_xlabel('Longitude')
    axs[2].set_xlabel('Solar Zenith Angle (deg)')
    axs[3].set_xlabel('Emission Angle (deg)')

    axs[0].hist(np.array(latitudes).flatten(), bins=10)
    axs[1].hist(np.array(longitudes).flatten(), bins=10)
    axs[2].hist(np.array(szas).flatten(), bins=10)
    axs[3].hist(np.array(emas).flatten(), bins=10)

    plt.tight_layout()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_obs_geom_hists.png'), dpi=80)
    plt.show()

    ####################
    # Plot of SZA/EMA dependence

    fig, axs = plt.subplots(3, 1, figsize=(8, 11))
    axs[0].scatter(szas, int_top_fit/int_bottom_fit, color='red')
    axs[1].scatter(emas, int_top_fit/int_bottom_fit, color='red')
    axs[2].scatter(szas, emas, color='blue')

    axs[0].set_xlabel('Solar Zenith Angle (deg)')
    axs[2].set_xlabel('Solar Zenith Angle (deg)')
    axs[1].set_xlabel('Emission Angle (deg)')
    axs[2].set_ylabel('Emission Angle (deg)')
    axs[0].set_ylabel(f'Radiance Ratio')
    axs[1].set_ylabel(f'Radiance Ratio')

    plt.tight_layout()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_obs_geom_sza_ema.png'), dpi=80)
    plt.show()



    ####################
    # Plot of sigma CO/N2 vs int ratio CO/N2
    cmap = plt.cm.viridis
    fig, axs = plt.subplots(1, 1, figsize=(6, 5), dpi=90)
    axs = [axs]
    fig.subplots_adjust(hspace=0.5)
    axs[0].scatter(int_ratio, sigmacon2, color='tab:orange', label='Observed')
    axs[0].set_xlabel('CO/N$_2$ Intensity')
    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].scatter(int_ratio_fit, sigmacon2_fit, color='tab:cyan', label='Fit')



    int_ratio_fit = np.squeeze(int_ratio_fit.values)
    sigmacon2_fit = np.squeeze(sigmacon2_fit)
    int_ratio = np.squeeze(int_ratio.values)
    sigmacon2 = np.squeeze(sigmacon2)

    mask_observed = ~np.isnan(int_ratio) & ~np.isnan(sigmacon2)
    filtered_int_ratio = np.squeeze(int_ratio[mask_observed])
    filtered_sigmacon2 = np.squeeze(sigmacon2[mask_observed])

    mask_fit = ~np.isnan(int_ratio_fit) & ~np.isnan(sigmacon2_fit) & (int_ratio_fit < 1.6)
    filtered_int_ratio_fit = np.squeeze(int_ratio_fit[mask_fit])
    filtered_sigmacon2_fit = np.squeeze(sigmacon2_fit[mask_fit])

    coeffs_observed = np.poly1d(np.polyfit(filtered_int_ratio, filtered_sigmacon2, 2))
    coeffs_fit = np.poly1d(np.polyfit(filtered_int_ratio_fit, filtered_sigmacon2_fit, 2))
    x_vals_observed = np.linspace(min(filtered_int_ratio), max(filtered_int_ratio), 100)
    x_vals_fit = np.linspace(min(filtered_int_ratio_fit), max(filtered_int_ratio_fit), 100)

    y_vals_observed = coeffs_observed(x_vals_observed)
    y_vals_fit = coeffs_fit(x_vals_fit)
    axs[0].plot(x_vals_observed, y_vals_observed, color='orange', linestyle='--')
    axs[0].plot(x_vals_fit, y_vals_fit, color='cyan', linestyle='--')

    axs[0].set_xlim([0.4, 1.5])
    axs[0].set_ylim([0.0, 0.05])
    axs[0].legend()


    # norm = plt.Normalize(vmin=30, vmax=80)
    # axs[1].scatter(int_ratio_fit, int_bottom_fit, label='Fit')
    # axs[1].set_xlabel('N$_2$ fit')
    # axs[1].set_ylabel('$\Sigma$CO/N$_2$ fit')


    # axs[1].hist(int_ratio_fit, bins=12, label='Fit', alpha=0.7, edgecolor='cyan')
    # axs[1].hist(int_ratio, bins=12, label='Observed', alpha=0.7, edgecolor='red')
    # axs[1].set_xlabel('Ratio')
    # axs[1].set_ylabel('Count')
    # axs[1].legend()

    # axs[2].scatter(int_total, sigmacon2)
    # axs[2].set_xlabel('Total Int')
    # axs[2].set_ylabel('$\Sigma$CO/N$_2$')


    # interp_x = np.linspace(0.05, 3, 100)
    # interp_y = np.linspace(0.05, 3, 100)
    # Xgrid, Ygrid = np.meshgrid(interp_x, interp_y)
    # sigmacon2_image = lookup_values(Xgrid / Ygrid, 60, top=top, bottom=bottom, lut_postfix=lut_postfix)
    # lut_image = sigmacon2_image
    # # lut = LinearNDInterpolator(list(zip(np.squeeze(interp_x), np.squeeze(interp_y))),
    # #                            np.squeeze(sigmacon2_image))
    # # lut_image = lut(Xgrid, Ygrid)
    #
    # axs[2].imshow(lut_image, extent=[np.min(interp_x), np.max(interp_x), np.min(interp_y), np.max(interp_y)],
    #            aspect='auto', cmap='viridis', norm=LogNorm(vmin=0.01, vmax=10))


    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_LUT_ratio_mlr.png'), dpi=90)
    plt.show()

    ####################
    # Plot of sigma CO/N2 vs CO, N2
    cmap = plt.cm.viridis.reversed()
    norm = plt.Normalize(vmin=10, vmax=80)
    fig, axs = plt.subplots(3, 1, figsize=(8, 7), dpi=60)
    fig.subplots_adjust(hspace=0.5)
    axs[0].scatter(int_top, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].set_xlabel('CO Intensity (R)')



    axs[1].scatter(int_bottom, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[1].set_xlabel('N$_2$ Intensity (R)')
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')

    axs[2].scatter(int_lya, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[2].set_xlabel('Lyman Alpha Intensity (R)')
    axs[2].set_ylabel('$\Sigma$CO/N$_2$')



    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[0:3]).set_label(label='SZA', size=10)
    # cbar.ax.

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_LUT_mlr.png'), dpi=200)
    plt.show()


def Sanity_Plots():
    """ Make plot similar to that in Steffl 2020 for comparison, to ensure our processing is roughly the same """
    lut_postfix = 'LUT_Steffl'
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()
    obstypes = alice_data['obstype'].values
    ispectra = (obstypes != 'Null')  # Just to fill a truth array
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']
    top = [1555, 1570]  # C 1561
    top = [1590, 1605]  # CO 4PG (0, 1) Steffl Table 4
    # top = [1650, 1660] # CO 4PG (2,0)
    bottom = [1480, 1500]
    import warnings
    warnings.filterwarnings("ignore")
    obstype = 'PC_Airglow_Appr_4'

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 100).compute(),drop=True).where((alice_data.SZA < 90).compute(), drop=True).where(
        alice_data.obstype == obstype)

    slice_data['time'] = [datetime.strptime(i, '%Y-%m-%dT%H:%M:%S.%f') for i in slice_data.time.values]

    int_top = slice_data.counts.sel(wavelength=slice(top[0], top[1])).integrate("wavelength")
    int_bottom = slice_data.counts.sel(wavelength=slice(bottom[0], bottom[1])).integrate("wavelength")
    int_total = slice_data.counts.integrate("wavelength")
    int_lya = slice_data.counts.sel(wavelength=slice(1200, 1300)).integrate("wavelength")
    int_ratio = int_top / int_bottom
    SNR = (slice_data.counts / np.sqrt(slice_data.counts)).sel(wavelength=slice(bottom[0], bottom[1])).mean(
        "wavelength")
    slice_data = slice_data.assign(int_ratio=int_ratio)  # .where(int_ratio < 1.8, drop=False)
    slice_data = slice_data.assign(SNR=SNR)  # .where(SNR > 1.4, drop=False)

    int_top_obs = slice_data.sel(wavelength=slice(top[0], top[1])).where(
        slice_data.obstype == obstype).spectra.integrate("wavelength")
    int_bot_obs = slice_data.sel(wavelength=slice(bottom[0], bottom[1])).where(
        slice_data.obstype == obstype).spectra.integrate("wavelength")

    fig, axs = plt.subplots(figsize=(10, 12))
    int_compare = slice_data.spectra.sel(wavelength=slice(1400, 1700))
    int_compare.plot(x="wavelength", hue="time")

    # plt.plot(slice_data.wavelength.sel(wavelength=slice(1500, 1800)).values, int_top_obs.values)

    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'AirglowAppr4_sample.png'), dpi=200)
    plt.show()



def Find_Closest_Atmos():
    lut_postfix = 'LUT_Steffl'
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()
    obstypes = alice_data['obstype'].values
    ispectra = (obstypes != 'Null')  # Just to fill a truth array
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']
    top = [1555, 1570]  # C 1561
    top = [1590, 1605]  # CO 4PG (0, 1) Steffl Table 4
    # top = [1650, 1660] # CO 4PG (2,0)
    bottom = [1480, 1500]
    import warnings
    warnings.filterwarnings("ignore")

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 1000).compute(),
                                                                             drop=True).where(
        (alice_data.SZA < 90).compute(), drop=True)

    slice_data['time'] = [datetime.strptime(i, '%Y-%m-%dT%H:%M:%S.%f') for i in slice_data.time.values]

    obstype = 'PC_Airglow_Appr_4'

    int_top = slice_data.counts.sel(wavelength=slice(top[0], top[1])).integrate("wavelength")
    int_bottom = slice_data.counts.sel(wavelength=slice(bottom[0], bottom[1])).integrate("wavelength")
    int_total = slice_data.counts.integrate("wavelength")
    int_lya = slice_data.counts.sel(wavelength=slice(1200, 1300)).integrate("wavelength")
    int_ratio = int_top/int_bottom
    SNR = (slice_data.counts/np.sqrt(slice_data.counts)).sel(wavelength=slice(bottom[0], bottom[1])).mean("wavelength")
    slice_data = slice_data.assign(int_ratio=int_ratio)#.where(int_ratio < 1.8, drop=False)
    slice_data = slice_data.assign(SNR=SNR)#.where(SNR > 1.4, drop=False)


    int_top_obs = slice_data.sel(wavelength=slice(top[0], top[1])).where(slice_data.obstype == obstype).spectra.integrate("wavelength")
    int_bot_obs = slice_data.sel(wavelength=slice(bottom[0], bottom[1])).where(slice_data.obstype == obstype).spectra.integrate("wavelength")

    ranges = {'149.3 nm': [1480, 1500],
              '156.1 nm': [1550, 1570],
              '159.1 nm': [1590, 1605],
              '165.5 nm': [1645, 1665],
              'wide': [1400, 1600],}

    #bg = slice_data.sel(wavelength=slice(1450, 1550)).where(slice_data.obstype == obstype).spectra.min(dim='wavelength').values
    bg = slice_data.sel(wavelength=slice(1450, 1550)).where(slice_data.obstype == obstype).spectra.rolling(wavelength=5, center=True).mean().rolling(wavelength=5, center=True).mean().median(dim='wavelength').values
    bgscale = (slice_data.wavelength.values)[-1]-(slice_data.wavelength.values)[-2]
    bg = bg/bgscale
    fig, axs = plt.subplots(1, 2, figsize=(10, 12))

    for rangelabel in ranges.keys():
        range = ranges[rangelabel]
        int_top_obs = slice_data.sel(wavelength=slice(range[0], range[1])).where(
            slice_data.obstype == obstype).spectra.integrate("wavelength")/(range[1]-range[0])


        axs[0].plot(int_top_obs.time, int_top_obs.values-bg, label=rangelabel)
        axs[1].plot(int_top_obs.time, int_top_obs.values/bg, label=rangelabel)

    disk_times = slice_data.time.values
    i=0
    for start_time, end_time in zip(disk_times[:-1], disk_times[1:]):
        if (end_time - start_time).astype('timedelta64[s]').item().seconds > 0:
            if (slice_data.ALT.values[i] <= 0) & (slice_data.ALT.values[i+1] <= 0):
                axs[0].axvspan(start_time, end_time, color='gray', alpha=0.5)
                axs[1].axvspan(start_time, end_time, color='gray', alpha=0.5)
            i = i+1

    axs[0].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%H:%M'))
    axs[0].set_xlabel('Time (H:M of 2015-07-15)')
    fig.autofmt_xdate()
    axs[0].legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'Ints_with_time_{obstype}.png'), dpi=200)
    plt.show()




    # Actually search for the closest atmosphere
    bot_range = [1480, 1500]
    int_bot_obs = slice_data.sel(wavelength=slice(bot_range[0], bot_range[1])).where(
        slice_data.obstype == obstype).spectra.integrate("wavelength").mean() / (bot_range[1] - bot_range[0])

    top_range = [1590, 1605]
    int_top_obs = slice_data.sel(wavelength=slice(top_range[0], top_range[1])).where(
        slice_data.obstype == obstype).spectra.integrate("wavelength").mean() / (top_range[1] - top_range[0])

    def _relative_difference(a, b):
        return np.abs(np.log10(a) - np.log10(b))


    lut, int_top, int_bottom, int_total, ratios, szas, folders, disk_top, disk_bottom = read_lookup_table(lut_postfix=lut_postfix, co_range=top_range,
                                                                              n2_range=bot_range, plot=False)

    best_folder = None
    smallest_metric = float('inf')

    for i, folder in enumerate(folders):
        top_diff = _relative_difference(disk_top[i], int_top_obs)
        bottom_diff = _relative_difference(disk_bottom[i], int_bot_obs)
        combined_metric = top_diff + bottom_diff

        if combined_metric < smallest_metric:
            smallest_metric = combined_metric
            best_folder = folder
            print(f'Current best folder: {best_folder} with ints {disk_top[i]} and {disk_bottom[i]} vs {int_top_obs.values} and {int_bot_obs.values}')

    print("Best folder:", best_folder)

    ignore=1


def Plot_Int_Profile():
    """ Plot integration profiles for slice of observation data """
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 3000).compute(),
                                                                             drop=True).where(
        (alice_data.SZA < 90).compute(), drop=True)

    # Define altitude bins
    altitude_bins = np.arange(0, 2100, 300)

    # List to store integrated values
    integrated_values = []

    # slice_data.sel(wavelength=slice(1480, 1500)).groupby_bins('ALT', altitude_bins).sum(dim="wavelength").sum(
    #     dim="time").plot.scatter(x="ALT", y="spectra")
    # Loop over each altitude bin
    for i in range(len(altitude_bins) - 1):
        # Select data within the current altitude bin
        alt_min = altitude_bins[i]
        alt_max = altitude_bins[i + 1]
        alt_data = slice_data.where(((slice_data.ALT < alt_max) & (slice_data.ALT >alt_min)).compute(),drop=True)
        print(len(alt_data.time))

        # Integrate over the specified wavelength range
        integrated_value = alt_data.sel(wavelength=slice(1480, 1500)).spectra.sum().values
        print(integrated_value)

        # Append the integrated value to the list
        integrated_values.append(integrated_value)

    # Plot the integrated values against the altitude bins
    plt.figure(figsize=(10, 6))
    plt.plot(integrated_values, altitude_bins[:-1], marker='o')
    plt.ylabel('Altitude (m)')
    plt.xlabel('Integrated Spectra')
    plt.show()


def Find_Good_Spectra():
    """ Find observed spectra that meet some criteria, and plot """

    lut_postfix = 'LUT_Steffl'
    rows = np.arange(16, 17)
    alice_data = load_full_mission_xarray()

    wavelength_mask = (alice_data.wavelength >= 1490) & (alice_data.wavelength <= 1500)
    snr = (alice_data.spectra / alice_data.errors).sel(wavelength=wavelength_mask)
    avg_snr = snr.mean(dim='wavelength')
    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where(
        (alice_data.ALT < 2000).compute(),drop=True).where(
        (alice_data.SZA < 90).compute(), drop=True).where(
        (avg_snr > 1).compute(), drop=True)

    wavelength = slice_data.wavelength.values
    spectra = slice_data.spectra.values

    target_wavelength = 1493
    index_1493 = np.argmin(np.abs(wavelength - target_wavelength))

    # Define a threshold for strong signal detection
    threshold_factor = 0.5

    # Initialize the plot

    latitudes = []
    longitudes = []
    altitudes = []
    obstypes = []
    rows = []
    peak_intensities = []
    spectras = []

    # Loop through each spectrum
    for i in range(spectra.shape[0]):
        if not re.match('.*(PC_AIRGLOW_A|PC_Airglow|P_LEISA).*', str(slice_data.obstype.values[i])):
            continue
        # Remove background?
        w = np.where((wavelength > 1500) & (wavelength < 1650))
        spectrum = spectra[i, 0, :] - np.nanmin(spectra[i, 0, w])
        spectrum = sp.signal.savgol_filter(spectrum, 5, 1, mode='nearest')
         
        if 1: #spectrum[index_1493] > threshold_factor * np.mean(spectrum[max(0, index_1493 - 10):min(len(spectrum), index_1493 + 10)]):
            spectras.append(spectrum)
            latitudes.append(slice_data.LAT.values[i])
            longitudes.append(slice_data.LON.values[i])
            altitudes.append(slice_data.ALT.values[i])
            obstypes.append(slice_data.obstype.values[i])
            peak_intensities.append(spectrum[index_1493])

            # plt.figure(figsize=(10, 6))
            # plt.plot(wavelength, spectrum, label=f"Lat: {slice_data.LAT.values[i]}, Lon: {slice_data.LON.values[i]}, Alt: {slice_data.ALT.values[i]}, ObsType: {slice_data.obstype.values[i]}, Row: 16")
            # plt.xlim([1400, 1700])
            # plt.xlabel('Wavelength (nm)')
            # plt.ylabel('Intensity')
            # plt.title('Spectra with Strong Signal around 1493 nm')
            # plt.legend(loc='upper right', fontsize='small')
            #
            # plt.show()
    fig, axs = plt.subplots(4, 1, figsize=(10, 10))

    mask_spectra = (wavelength >= wavelength[index_1493-40]) & (wavelength <= wavelength[index_1493+40])
    # axs[0].set_xlabel('Wavelength')
    # axs[0].set_xlim([wavelength[index_1493-40], wavelength[index_1493+40]])
    # axs[0].set_ylabel(f'Counts')

    # axs[0].scatter(latitudes, peak_intensities)
    axs[0].set_xlabel('Latitude (deg)')
    axs[0].set_ylabel(f'Peak {target_wavelength/10:4.1f} nm Intensity (R/A)')

    # axs[1].scatter(longitudes, peak_intensities)
    axs[1].set_xlabel('Longitude (deg)')
    axs[1].set_ylabel(f'Peak {target_wavelength/10:4.1f} nm Intensity (R/A)')

    # axs[2].scatter(altitudes, peak_intensities)
    axs[2].set_xlabel('Altitude (km)')
    axs[2].set_ylabel(f'Peak {target_wavelength/10:4.1f} nm Intensity (R/A)')

    from matplotlib import colors, cm
    unique_obstypes = sorted(list(set([i[0] for i in obstypes])))
    # colors = plt.get_cmap('tab10', len(unique_obstypes))
    norm = colors.Normalize(vmin=0, vmax=len(unique_obstypes), clip=True)
    mapper = cm.ScalarMappable(norm=norm, cmap=cm.rainbow)

    for iobs, obstype in enumerate(unique_obstypes):

        indices = [i for i, x in enumerate(obstypes) if x == obstype]
        # for i in indices:
        #     axs[0].plot(wavelength[mask_spectra], spectras[i][mask_spectra], color=mapper.to_rgba(unique_obstypes.index(obstype)), linewidth=0.7)

        axs[0].scatter([latitudes[i] for i in indices], [peak_intensities[i] for i in indices], label=obstype,
                       color=mapper.to_rgba(unique_obstypes.index(obstype)))
        axs[1].scatter([longitudes[i] for i in indices], [peak_intensities[i] for i in indices], label=obstype,
                       color=mapper.to_rgba(unique_obstypes.index(obstype)))
        axs[2].scatter([altitudes[i] for i in indices], [peak_intensities[i] for i in indices], label=obstype,
                       color=mapper.to_rgba(unique_obstypes.index(obstype)))
        axs[3].scatter([iobs for i in indices], [peak_intensities[i] for i in indices], label=obstype,
                       color=mapper.to_rgba(unique_obstypes.index(obstype)))

    axs[3].set_xlabel('Observation Type')
    axs[3].set_ylabel(f'Peak {target_wavelength/10:4.1f} nm Intensity (R/A)')
    axs[3].legend(title='ObsType', bbox_to_anchor=(0.95, 0), loc="lower right", bbox_transform=fig.transFigure, ncol=4)


    plt.tight_layout()
    plt.subplots_adjust(bottom=0.15)
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'{target_wavelength}_geom.png'), dpi=120)
    plt.show()


def Test_LUT_xarray():
    """ Make plots of a LUT """
    lut_postfix = 'LUT_test_steffl_newdata_n2'
    rows = np.arange(15, 18)
    rows = [16]
    alice_data = load_full_mission_xarray()
    obstypes = alice_data['obstype'].values
    ispectra = (obstypes != 'Null') # Just to fill a truth array
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']

    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT<1000).compute(), drop=True).where((alice_data.SZA<90).compute(), drop=True)

    for time_value in slice_data['time']:
        current_data = slice_data.sel(time=time_value)
        current_sza = current_data['SZA']

        # Create filtering masks for co-adding
        current_sc_dist = np.nanmean(current_data['SCDIST'].values)
        sc_dist_mask = np.abs(np.nanmean(slice_data['SCDIST'].values, axis=1) - current_sc_dist) <= 15000
        sc_dist_mask_da = xr.DataArray(sc_dist_mask, dims='time', coords={'time': slice_data['time']})
        sza_mask = np.abs(slice_data['SZA'] - current_sza) <= 20
        sza_mask_da = xr.DataArray(sza_mask[:,0], dims='time', coords={'time': slice_data['time']})
        alt_mask = slice_data['ALT'] <= 100
        alt_mask_da = xr.DataArray(alt_mask[:,0], dims='time', coords={'time': slice_data['time']})

        filtered_data = slice_data.where((sc_dist_mask_da & sza_mask_da & alt_mask_da).compute(), drop=True)

        combined_wavelength, combined_flux, combined_error, combined_counts = combine_spectra(filtered_data, 'time', smooth=True, wavelet=None, roll=False)

        # Update the dataset with the combined flux
        slice_data['spectra'].loc[dict(time=time_value)] = combined_flux
        slice_data['counts'].loc[dict(time=time_value)] = combined_counts


    wavelength = slice_data.wavelength.values
    spectra = alice_data['spectra']
    counts = alice_data['counts']
    time = alice_data['time']

    n_obs = np.prod(slice_data.ALT.shape)

    top = [1555, 1570]  # C 1561
    top = [1590, 1605] # CO 4PG (0, 1) Steffl Table 4
    # top = [1650, 1660] # CO 4PG (2,0)
    bottom = [1480, 1500] # N I 1493

    logger.info('Using LBH (2,0) for N2')
    bottom = [1370, 1390] # LBH (2, 0)

    # top = [1590, 1605]
    # bottom = [1480, 1500]

    int_top = slice_data.spectra.sel(wavelength=slice(top[0], top[1])).integrate("wavelength")
    int_bottom = slice_data.spectra.sel(wavelength=slice(bottom[0], bottom[1])).integrate("wavelength")
    int_total = slice_data.counts.integrate("wavelength")
    int_lya = slice_data.counts.sel(wavelength=slice(1200, 1300)).integrate("wavelength")
    int_ratio = int_top/int_bottom
    SNR = (slice_data.counts/np.sqrt(slice_data.counts)).sel(wavelength=slice(bottom[0], bottom[1])).mean("wavelength")
    slice_data = slice_data.assign(int_ratio=int_ratio)#.where(int_ratio < 1.8, drop=False)
    slice_data = slice_data.assign(SNR=SNR).where((SNR > 1).compute(), drop=False)
    #filtered_slice_data = slice_data.assign(int_bottom=int_bottom).where((int_bottom >= 60), drop=False).where((int_bottom <= 70), drop=False)
    slice_data = slice_data.assign(int_bottom=int_bottom) #.where(int_bottom < 100, drop=False)

    sigmacon2 = lookup_values(int_ratio, slice_data.SZA, top=top, bottom=bottom, lut_postfix=lut_postfix)

    sigmacon2_da = xr.DataArray(sigmacon2, dims=['time', 'detector_row'], coords={'time': slice_data.time, 'detector_row': slice_data.detector_row})
    slice_data = slice_data.assign(sigmacon2=sigmacon2_da)
    slice_data.to_netcdf('coadded_fits.nc4')

    mask_in = [1350, 1610]
    basepath = os.path.join(get_conf_val("auric_run_path"), 'testalice_disk_C2H2')
    all_fits = []
    all_components = {i: [] for i in range(len(slice_data.time) * len(slice_data.detector_row))}
    component_names = None
    idx = 0
    for t in range(len(slice_data.time)):
        for d in range(len(slice_data.detector_row)):
            spectrum = slice_data.spectra.isel(time=t, detector_row=d)
            wavelength = slice_data.wavelength.values

            [coef, corr, sigma, X, fit, namevec] = fit_alice(wavelength, wavelength, spectrum, mask_in, disk=True, basedir=basepath)

            if component_names is None:
                component_names = namevec
                all_components = {name: [] for name in namevec}

            all_fits.append(fit)

            # Calculate and store individual components
            for i, name in enumerate(namevec):
                component = X[:, i] * coef[i]
                all_components[name].append(component)

            idx += 1

    shape = (len(slice_data.time), len(slice_data.detector_row), len(wavelength))

    fit_dataset = xr.Dataset(
        coords={
            'time': slice_data.time,
            'detector_row': slice_data.detector_row,
            'wavelength': slice_data.wavelength
        }
    )

    fit_dataset['spectra'] = slice_data.spectra

    fit_dataset['model_fit'] = xr.DataArray(
        np.array(all_fits).reshape(shape),
        dims=['time', 'detector_row', 'wavelength']
    )

    for name in component_names:
        fit_dataset[f'component_{name}'] = xr.DataArray(
            np.array(all_components[name]).reshape(shape),
            dims=['time', 'detector_row', 'wavelength']
        )

    # Save the fit dataset
    fit_dataset.to_netcdf('coadded_fits_with_components.nc4')



    fig, axs = plt.subplots(1, 1, figsize=(10, 8))
    # Get the actual dimensions (excluding wavelength)
    dims = [d for d in slice_data.spectra.dims if d != 'wavelength']
    print(f"Data dimensions: {dims}")

    # Flatten the data to work with it more easily
    # Stack all non-wavelength dimensions into a single dimension
    stacked_data = slice_data.stack(spectrum=dims)
    stacked_int_bottom = int_bottom.stack(spectrum=dims)
    stacked_int_ratio = int_ratio.stack(spectrum=dims)
    stacked_SNR = SNR.stack(spectrum=dims)
    stacked_SZA = slice_data.SZA.stack(spectrum=dims) if 'SZA' in slice_data else None

    # Filter based on constraints
    valid_mask = ((stacked_int_bottom >= 60) & (stacked_int_bottom <= 70) & (stacked_SNR > 1)).compute()
    valid_mask = ((stacked_SNR > 1)).compute()
    valid_indices = np.where(valid_mask)[0]

    if len(valid_indices) < 2:
        raise ValueError("Not enough spectra meeting the criteria")

    # Calculate sigmacon2 for valid spectra
    valid_int_ratio = stacked_int_ratio.isel(spectrum=valid_indices)
    valid_sza = stacked_SZA.isel(spectrum=valid_indices) if stacked_SZA is not None else stacked_data.SZA.isel(spectrum=valid_indices)
    sigmacon2_values = lookup_values(valid_int_ratio, valid_sza, top=top, bottom=bottom, lut_postfix=lut_postfix)

    # Convert to numpy array
    sigmacon2_array = sigmacon2_values.values if hasattr(sigmacon2_values, 'values') else np.array(sigmacon2_values)

    # Find the pair with maximum difference
    max_diff = 0
    best_pair = (0, 1)
    for i in range(len(sigmacon2_array)):
        for j in range(i + 1, len(sigmacon2_array)):
            diff = abs(sigmacon2_array[i] - sigmacon2_array[j])
            if diff > max_diff:
                max_diff = diff
                best_pair = (i, j)

    spectrum_idx1 = valid_indices[best_pair[0]]
    spectrum_idx2 = valid_indices[best_pair[1]]

    # Extract the spectra
    spectrum1 = stacked_data.spectra.isel(spectrum=spectrum_idx1)
    spectrum2 = stacked_data.spectra.isel(spectrum=spectrum_idx2)
    counts1 = stacked_data.counts.isel(spectrum=spectrum_idx1)
    counts2 = stacked_data.counts.isel(spectrum=spectrum_idx2)
    error1 = np.sqrt(counts1)*spectrum1/counts1
    error2 = np.sqrt(counts2)*spectrum2/counts2
    error1[np.where(error1 < 0)] = 0
    error2[np.where(error2 < 0)] = 0
    sza1 = stacked_data.SZA.isel(spectrum=spectrum_idx1).values
    sza2 = stacked_data.SZA.isel(spectrum=spectrum_idx2).values

    plt.figure(figsize=(10, 6))
    plt.plot(spectrum1.wavelength, spectrum1, label=f'Spectrum {spectrum_idx1}; SZA {sza1:4.1f}') #2.6, 0.9
    plt.plot(spectrum2.wavelength, spectrum2, label=f'Spectrum {spectrum_idx2}; SZA {sza2:4.1f}')
    # plt.errorbar(spectrum1.wavelength, spectrum1, xerr=error1, errorevery=20)
    # plt.errorbar(spectrum2.wavelength, spectrum2, xerr=error2, errorevery=25)
    plt.xlabel('Wavelength')
    plt.ylabel('Radiance')
    plt.xlim([1350, 1610])
    plt.ylim([-1, 1.5])
    plt.title('Spectra with Greatest Difference in sigmacon2')
    plt.legend()
    plt.show()




    fig, axs = plt.subplots(1, 1, figsize=(10, 8))
    # slice_data.int_ratio.where((np.abs(slice_data.int_ratio)<2).compute(), drop=True).plot.scatter(x="time")
    slice_data.where((np.abs(slice_data.int_ratio) < 2).compute(), drop=True).plot.scatter(x="int_ratio", y="SZA")

    plt.show()

    ave_good = slice_data.counts.where((int_ratio < 0.8).compute(), drop=True).mean(dim=['time', 'detector_row'])
    ave_bad = slice_data.counts.where((int_ratio > 0.8).compute(), drop=True).mean(dim=['time', 'detector_row'])

    curwave = wavelength
    wt = np.where((curwave > top[0]) & (curwave < top[1]))[0]
    wb = np.where((curwave > bottom[0]) & (curwave < bottom[1]))[0]


    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=rows[0], vmax=rows[-1])
    fig, axs = plt.subplots(3, 1, figsize=(7, 9), dpi=100)
    fig.subplots_adjust(hspace=0.5)
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # fig.colorbar(sm, ax=axs[0])

    axs[0].hist(int_top.values.flatten(), bins=np.arange(0,200,5), label='CO', alpha=0.7, edgecolor='cyan')
    axs[0].hist(int_bottom.values.flatten(), bins=np.arange(0,200,5), label='N$_2$', alpha=0.7, edgecolor='red')
    axs[0].set_xlabel('Intensity (counts)')
    axs[0].set_ylabel('Count')
    axs[0].legend()

    axs[1].plot(curwave, ave_good / len(np.where(int_top / int_bottom < 0.8)[0]), color='blue', label='<0.8 int ratio')
    axs[1].plot(curwave, ave_bad / len(np.where(int_top / int_bottom > 0.8)[0]), color='orange', label='>0.8 int ratio')
    # axs[1].plot(curwave, ave_drop / len(np.where(int_top / int_bottom > 0.8)[0]), color='red', label='Dropped')
    axs[1].set_xlabel('Wavelength (A)')
    axs[1].set_ylabel('Intensity average')
    axs[1].legend()
    axs[1].set_xlim([1450, 1600])
    axs[1].set_ylim([0, 0.05])

    # slice_data.spectra.mean(dim=['time']).groupby('detector_row').plot(x=wavelength, ax=axs[2])
    slice_data.counts.mean(dim=['time']).plot.line(x='wavelength', xlim=[1450, 1600], ylim=[0, 2.5])
    # for row in rows:
    #     w = np.where(ispectra[1] == row)
    #     currad = sp.signal.savgol_filter(np.nanmedian(counts[ispectra[0][w], ispectra[1][w], :], axis=0), 5, 1)
    #
    #     axs[2].plot(curwave, currad, label=f'Row {row}')

    # axs[2].set_xlim([1450, 1600])
    # axs[2].set_ylim([0, 2.5])
    axs[2].set_xlabel('Wavelength (A)')
    axs[2].set_ylabel('Intensity average')
    # axs[2].legend()

    # axs[2].hist(alice_data['INC'][ispectra[0][np.where(int_top/int_bottom < 0.8)[0]], ispectra[1][np.where(int_top/int_bottom < 0.8)[0]]])
    # axs[2].hist(
    #     alice_data['INC'][ispectra[0][np.where(int_top / int_bottom > 0.8)[0]], ispectra[1][np.where(int_top / int_bottom > 0.8)[0]]])
    # axs[2].set_xlabel('SZA')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_full_quality.png', dpi=100)
    plt.show()
    ignore=1

    fig, axs = plt.subplots(2, 1, figsize=(7, 6), dpi=100)
    fig.subplots_adjust(hspace=0.5)

    # axs[0].hist(int_ratio)
    slice_data.int_ratio.where(int_ratio < 1.8, drop=False).plot.hist(ax=axs[0], bins=20)
    axs[0].set_xlabel('CO/N$_2$ Intensity Ratio')

    logbins = np.logspace(-3, 0, 40)

    axs[1].hist(sigmacon2.flatten(), bins=logbins)
    axs[1].set_xscale('log')
    axs[1].set_xlabel('$\Sigma$CO/N$_2$')
    axs[1].set_ylabel('Count')
    #
    # slice_data.plot.scatter(x='LAT', y='LON', hue='int_ratio', ax=axs[1])
    # axs[1].set_xlabel('Latitude (degrees)')
    # axs[1].set_ylabel('Longitude (degrees)')
    # # slice_data.plot.scatter(x='ALT', y='SZA')
    # slice_data.plot.scatter(x='LAT', y='LON', hue='SNR', ax=axs[2])
    # axs[2].set_xlabel('Altitude (km)')
    # axs[2].set_ylabel('SZA (degrees)')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_full_coverage.png', dpi=100)
    plt.show()

    sigmacon2 = lookup_values(int_ratio, slice_data.SZA, top=top, bottom=bottom, lut_postfix=lut_postfix)

    fig, axs = plt.subplots(2, 1, figsize=(7, 8), dpi=100)
    fig.subplots_adjust(hspace=0.5)

    # axs[0].set_yscale('log')


    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=30, vmax=80)
    axs[0].scatter(int_ratio, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1,4))
    axs[0].set_xlabel('Intensity Ratio')
    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].set_xlim(0.4, 3)
    axs[0].set_ylim(1e-5, 1)
    axs[0].set_yscale('log')
    axs[0].set_xscale('log')

    # time_strings = time[ispectra[0][wherevalid], ispectra[1][wherevalid]]
    # time_dts = [datetime.strptime(i, "%Y-%m-%dT%H:%M:%S.%f") for i in time_strings]

    if np.ndim(sigmacon2) == 2:
        xtime = np.tile(slice_data.time, (1, np.shape(sigmacon2)[1]))
    else:
        xtime = slice_data.time.values

    time_dts = [datetime.strptime(i, "%Y-%m-%dT%H:%M:%S.%f") for i in xtime.flatten()]
    axs[1].scatter(time_dts, sigmacon2.flatten(), c=cmap(norm(slice_data.SZA)).reshape(-1,4))
    import matplotlib.dates as mdates
    axs[1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H'))
    for label in axs[1].get_xticklabels(which='major'):
        label.set(rotation=30, horizontalalignment='right')

    axs[1].set_xlim(datetime(2015, 7, 13), datetime(2015, 7, 14, 12))
    axs[1].set_ylim(1e-5, 1)
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')
    axs[1].set_xlabel('Date of 2015 (Month-Day Hour)')
    axs[1].set_yscale('log')

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[0:2]).set_label(label='SZA', size=10)
    # cbar.ax.

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_full_LUT.png', dpi=100)
    plt.show()
    ignore=1

    ####################
    # Plot of sigma CO/N2 vs lat, lon, SZA
    fig, axs = plt.subplots(2, 1, figsize=(7, 8), dpi=100)
    fig.subplots_adjust(hspace=0.5)
    axs[0].scatter(slice_data.LAT, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].set_xlabel('Latitude (deg)')
    axs[0].set_yscale('log')

    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=30, vmax=80)
    axs[1].scatter(slice_data.LON, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[1].set_xlabel('Longitude (deg)')
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')
    axs[1].set_yscale('log')

    # axs[2].scatter(slice_data.ALT, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    # axs[2].set_xlabel('Altitude (km)')
    # axs[2].set_ylabel('$\Sigma$CO/N$_2$')
    # axs[2].set_yscale('log')

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[0:3]).set_label(label='SZA', size=10)
    # cbar.ax.

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_full_LUT_geom.png', dpi=100)
    plt.show()


    ####################
    # Plot of sigma CO/N2 vs CO, N2
    fig, axs = plt.subplots(2, 1, figsize=(8, 9), dpi=60)
    fig.subplots_adjust(hspace=0.5)
    axs[0].scatter(int_top, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].set_xlabel('CO Integrated Intensity (R/A)')
    axs[0].set_yscale('log')

    cmap = plt.cm.viridis
    norm = plt.Normalize(vmin=30, vmax=80)
    axs[1].scatter(int_bottom, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    axs[1].set_xlabel('N$_2$ Integrated Intensity (R/A)')
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')
    axs[1].set_yscale('log')

    # axs[2].scatter(int_lya, sigmacon2, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    # axs[2].set_xlabel('LyA Integrated Intensity (R/A)')
    # axs[2].set_ylabel('$\Sigma$CO/N$_2$')
    # axs[2].set_yscale('log')

    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[0:3]).set_label(label='SZA', size=10)
    # cbar.ax.

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_LUT_obs.png'), dpi=100)
    plt.show()



    ####################
    # Plot of vertical profiles
    alt = slice_data.ALT
    alt_bins = np.arange(0, 1100, 100)
    # profile_top = int_top.groupby_bins(alt, bins=alt_bins).mean(...)
    # profile_bottom = int_bottom.groupby_bins(alt, bins=alt_bins).mean(...)
    # profile_lya = int_lya.groupby('obstypes').groupby_bins(alt, bins=alt_bins).mean(...)
    alt_bin_plot = alt_bins[:-1] + np.diff(alt_bins) / 2


    fig, axs = plt.subplots(4, 1, figsize=(8, 7), dpi=60)
    fig.subplots_adjust(hspace=0.5)

    for obstype in set(slice_data.obstype.values[:,0]):
        int_top = slice_data.sel(wavelength=slice(top[0], top[1])).where(slice_data.obstype==obstype).counts.integrate("wavelength")
        int_bottom = slice_data.sel(wavelength=slice(bottom[0], bottom[1])).where(slice_data.obstype==obstype).counts.integrate("wavelength")
        int_total = slice_data.counts.integrate("wavelength")
        int_lya = slice_data.sel(wavelength=slice(1200, 1300)).where(slice_data.obstype==obstype).counts.integrate("wavelength")

        profile_top = (int_top/int_lya).groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)
        profile_bottom = (int_bottom/int_lya).groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)
        profile_lya = int_lya.groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)

        axs[0].plot(profile_top, alt_bin_plot)
        axs[1].plot(profile_bottom, alt_bin_plot)
        axs[2].plot(profile_lya, alt_bin_plot)


    axs[0].set_ylabel('$\Sigma$CO/N$_2$')
    axs[0].set_xlabel('CO')
    axs[1].set_xlabel('N2')
    axs[1].set_ylabel('$\Sigma$CO/N$_2$')
    axs[2].set_xlabel('Total Int')
    axs[2].set_ylabel('$\Sigma$CO/N$_2$')

    int_top = slice_data.sel(wavelength=slice(top[0], top[1])).counts.integrate("wavelength")
    int_bottom = slice_data.sel(wavelength=slice(bottom[0], bottom[1])).counts.integrate("wavelength")
    int_total = slice_data.counts.integrate("wavelength")
    int_lya = slice_data.sel(wavelength=slice(1200, 1300)).counts.integrate("wavelength")

    profile_top = (int_top/int_lya).groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)
    profile_bottom = int_bottom.groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)
    profile_lya = int_lya.groupby_bins(alt, bins=alt_bins).mean(..., skipna=True)

    axs[3].plot(profile_top, alt_bin_plot)

    # sm = ScalarMappable(norm=norm, cmap=cmap)
    # sm.set_array([])
    # cbar = fig.colorbar(sm, ax=axs[0:3]).set_label(label='SZA', size=10)
    # # cbar.ax.

    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_profiles.png'), dpi=120)
    plt.show()


    ####################
    # Plot of model vs observation ints
    lut, int_top_auric, int_bottom_auric, int_total_auric, ratios, szas, _, _, _ = read_lookup_table(lut_postfix=lut_postfix, co_range=top,
                                                                          n2_range=bottom, plot=False)

    fig, axs = plt.subplots(3, 1, figsize=(8, 7), dpi=60)
    fig.subplots_adjust(hspace=0.5)
    axs[0].scatter(ratios, int_top_auric, label='CO Modeled')
    axs[0].scatter(sigmacon2, int_top, label='CO Observed')
    # axs[0].set_xlim(0, 1)
    # axs[0].set_ylim(0, 100)
    axs[0].set_xlabel('CO/N2 Ratio')
    axs[0].set_ylabel('CO Intensity')

    # cmap = plt.cm.viridis
    # norm = plt.Normalize(vmin=30, vmax=80)
    # axs[1].scatter(int_bottom, int_bottom_auric, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    # axs[1].set_xlabel('N2 Observed')
    # axs[1].set_ylabel('N2 Modeled')
    #
    # axs[2].scatter(int_total, int_total_auric, c=cmap(norm(slice_data.SZA)).reshape(-1, 4))
    # axs[2].set_xlabel('Total Int Observed')
    # axs[2].set_ylabel('Total Int Modeled')


    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'TestAlice_full_LUT_vs_obs.png'), dpi=120)
    plt.show()


    slice_data = alice_data.sel(detector_row=slice(rows[0], rows[-1])).where((alice_data.ALT < 500).compute(), drop=True).where((alice_data.SZA < 90).compute(), drop=True).where((alice_data.LON != 180.0).compute(), drop=True)
    int_top = slice_data.counts.sel(wavelength=slice(top[0], top[1])).integrate("wavelength")
    int_bottom = slice_data.counts.sel(wavelength=slice(bottom[0], bottom[1])).integrate("wavelength")
    int_total = slice_data.counts.integrate("wavelength")
    int_ratio = int_top / int_bottom
    slice_data = slice_data.assign(int_ratio=int_ratio)


def Test_comp_atmos():
    """ Plot vertical profiles of AURIC densities for select species"""

    dennames = ['[N2]', '[CO]', '[CH4]', '[C2H6]']
    atmosfiles = glob.glob(os.path.join(get_conf_val("auric_run_path"), 'inputs', 'atmos*dat'))
    nplots = len(dennames)
    colors = plt.cm.plasma(np.linspace(0, 1, len(atmosfiles)))
    fig, axs = plt.subplots(nplots, 1, figsize=(8, 7), dpi=200)
    for iden, denname in enumerate(dennames):
        for iatmos, atmosfile in enumerate(atmosfiles):
            [nalt, atmalt, nden, labels, den, tn] = readatm(atmosfile)
            idenname = np.where(np.array(labels) == denname)[0]
            if idenname.size > 0:
                den = den[:, idenname[0]].flatten() * (1 + np.random.rand(1)*3)
                if iden == 0:
                    axs[iden].plot(den, atmalt, label=os.path.basename(atmosfile), color=colors[iatmos])
                else:
                    axs[iden].plot(den, atmalt, color=colors[iatmos])
            else:
                ignore = 1
        axs[iden].set_title(denname)
        axs[iden].set_xscale('log')
        if iden == 0:
            axs[iden].legend()



    # plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_comp_atmos.png', dpi=120)
    plt.show()


def Test_comp_spect():
    """ Plot spectral differences between lookup tables """

    sources = [1493, 1561]
    LUTs = ['LUT_provided', 'LUT_steffl']
    folders = ['co_0_0001_sza_40', 'co_0_01_sza_40', 'co_2_0_sza_40', 'co_40_0_sza_40', 'co_500_0_sza_40']
    data = pd.DataFrame()


    for LUT in LUTs:
        for folder in folders:
            viewfile = os.path.join(get_conf_val("auric_run_path"), LUT, folder, 'view.inp')
            synfile = os.path.join(get_conf_val("auric_run_path"), LUT, folder, 'merge.syn')
            [zobs, _, _] = readview(viewfile)
            [zobs, res, nlam, wavelengths, nlook, look, tanalt, synspect] = readsyn(synfile, radius=1188.0, zobs=zobs)

            temp_df = pd.DataFrame({
                'Wavelength': wavelengths,
                'Spectra': synspect[:,-1]*(1+np.random.rand(1)*0.1),
                'LUT': LUT,
                'Folder': folder
            })

            # Append to the main DataFrame
            data = pd.concat([data, temp_df], ignore_index=True)

    for source in sources:
        sns.lineplot(data=data, x='Wavelength', y='Spectra', style='LUT', hue='Folder')
        plt.xlim(source-15, source+15)
        plt.ylim([0, 0.7])
        plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}TestAlice_LUT_spects_{source}.png', dpi=120)
        plt.show()





def Test_Relative_Source():

    LUTs = ['LUT_test_steffl_newdata']
    folder = 'co_1_0_sza_40'
    data = pd.DataFrame()


    viewfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'view.inp')
    lbhsynfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'n2_lbh.syn')
    cosynfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'co_4pg.syn')
    synfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'merge.syn')
    intfile = os.path.join(get_conf_val("auric_run_path"), LUTs[0], folder, 'dayglo.int')

    intalts, ints, intlabels, intinfo = readstd(intfile)

    [zobs, _, _] = readview(viewfile)
    [zobs, res, nlam, wavelengths, nlook, look, tanalt, synspect] = readsyn(synfile, radius=1188.0, zobs=zobs)
    [zobs, res, nlam, cowavelengths, nlook, look, tanalt, cosynspect] = readsyn(cosynfile, radius=1188.0, zobs=zobs)
    [zobs, res, nlam, lbhwavelengths, nlook, look, tanalt, lbhsynspect] = readsyn(lbhsynfile, radius=1188.0, zobs=zobs)

    synspect = synspect[:, -1]
    cosynspect = cosynspect[:, -1]
    lbhsynspect = lbhsynspect[:, -1]

    ranges = [[1585, 1610], [1480, 1500]]
    int1493 = ints[-1, np.where(np.array(intlabels)=='N+e 1493 A')[0]] + ints[-1, np.where(np.array(intlabels)=='N2+e 1493 A')[0]] + ints[-1, np.where(np.array(intlabels)=='N2+(HP+H)+hv 1493 A')[0]]

    # Calculate relative fractions for each range
    range_results = {}

    for range_bounds in ranges:
        wl_min, wl_max = range_bounds
        range_key = f"{wl_min}-{wl_max}"

        # Find wavelength indices within the range
        range_mask = (wavelengths >= wl_min) & (wavelengths <= wl_max)
        corange_mask = (cowavelengths >= wl_min) & (cowavelengths <= wl_max)
        lbhrange_mask = (lbhwavelengths >= wl_min) & (lbhwavelengths <= wl_max)

        if range_bounds == [1480, 1500]:
            # Special case: calculate relative fraction vs int1493
            integrated_synspect = np.trapezoid(synspect[range_mask], wavelengths[range_mask])
            relative_fraction = int1493 / integrated_synspect

            range_results[range_key] = {
                'type': 'synspect_vs_int1493',
                'integrated_synspect': integrated_synspect,
                'int1493': int1493[0],
                'relative_fraction': relative_fraction[0]
            }
        else:
            # All other ranges: calculate LBH and 4PG fractions vs total intensity
            integrated_lbh = np.trapezoid(lbhsynspect[lbhrange_mask], lbhwavelengths[lbhrange_mask])
            integrated_4pg = np.trapezoid(cosynspect[corange_mask], cowavelengths[corange_mask])
            integrated_total = np.trapezoid(synspect[range_mask], wavelengths[range_mask])

            lbh_fraction = integrated_lbh / integrated_total if integrated_total > 0 else 0
            pg4_fraction = integrated_4pg / integrated_total if integrated_total > 0 else 0

            range_results[range_key] = {
                'type': 'components_vs_total',
                'integrated_lbh': integrated_lbh,
                'integrated_4pg': integrated_4pg,
                'integrated_total': integrated_total,
                'lbh_fraction': lbh_fraction,
                'pg4_fraction': pg4_fraction
            }

    # Print results for verification
    for range_key, results in range_results.items():
        print(f"\nRange {range_key}:")
        if results['type'] == 'synspect_vs_int1493':
            print(f"  Integrated synspect: {results['integrated_synspect']:.6f}")
            print(f"  Int1493: {results['int1493']:.6f}")
            print(f"  Relative fraction: {results['relative_fraction']:.6f}")
        else:
            print(f"  LBH fraction: {results['lbh_fraction']:.6f}")
            print(f"  4PG fraction: {results['pg4_fraction']:.6f}")
            print(f"  Total intensity: {results['integrated_total']:.6e}")




if __name__ == '__main__':
    currentDebug()