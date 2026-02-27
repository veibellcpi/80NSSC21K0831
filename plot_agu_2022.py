""" For maintaining plots made for AGU 2022 poster """
import matplotlib
import scipy

from alice_auric import calc_int, get_tau, get_auod
from get_observations import get_obs_by_type
from get_profiles import get_profile_spectra_by_obstype, get_profile_bandpass

# matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
import numpy as np
from glob import glob
import os

from pyauric import *
from vmlr import *
from vmlr.plot_spectra import *
from analyze_alice import *
from alice_simulator import *
from alice_config import get_conf_val




def plot_AGU_2022():
    """
    Make set of plots corresponding to AGU 2022 poster
    """

    # fit_disk_airglow_AGU2022(mask_in=[1375, 1525])
    auric_basedir = os.path.join(get_conf_val('auric_run_path'), 'testalice_limb_C2H2')

    plot_auric_run_profile(auric_basedir, sources=['CH4 1216 A', 'CH4 1026 A', 'CH4 1657 A', 'C2H2 1216 A','C2H2 1026 A','C2H6 1216 A', 'N2+e 1493 A'],
                           plotmerge=False)


    logging.debug('Plotting AURIC profile for directory: {}'.format(auric_basedir))

    [zobs, nlook, look] = readview(auric_basedir + 'view.inp')
    [zobs, res, nlam, wavelength, nlook, look, tanalt, spect] = readsyn(auric_basedir + 'merge.syn', radius=1188.0, zobs=zobs)

    fig, ax = plt.subplots(dpi=200, figsize=(12, 8))

    ax.set_xlabel('Density (cm$^{-3}$)')
    ax.set_ylabel('Tangent Altitude (km)')

    [nalt, atmalt, nden, denname, den, tn] = readatm(auric_basedir + 'atmos.dat')

    plt.plot(den[:, np.where(np.array(denname) == '[CH4]')].flatten(), atmalt, label='CH4', color=mapsourcecolor('CH4'))

    plt.ylim([0, 2250])
    plt.legend()
    filename = f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_CH4_den_profile.png'
    print('Saving ' + filename)
    plt.savefig(filename, dpi=240)






    '''
    Old plots from 2021 for reference
    '''

    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_obstype(obstype='PC_Airglow_Appr_4', rowselect=range(19, 31))
    # [wavelength, spectra, alt_range, nspectras] = get_profile_spectra_by_type(obstype='P_Alice_Airglow_Held_1Dump', alt_range=range(800,1600,100), rowselect=range(4,18))
    [wavelength_mean, profile_lbh_soc, profile_lbh_soc_error] = get_profile_bandpass(wavelength, spectra, error, bandpass=[1400, 1600])
    # [wavelength_mean, profile_lbh] = get_profile_bandpass(wavelength, spectra, bandpass=[1600, 2000])

    plt.plot(profile_lbh_soc[0:9], alt_range[0:9], label='N$_2$ LBH', marker='+')
    # plt.plot(profile_4pg[0:9], alt_range[0:9], label='CO 4PG')
    plt.xlabel('Total Intensity (R)')
    plt.ylabel('Tangent Altitude (km)')
    plt.ylim([0 ,2250])
    plt.legend()
    # plt.show()

    filename = os.path.join(get_conf_val("plot_path"), 'Misc', 'Airglow_SOC_Profile_LBH.png')
    print('Saving ' + filename)
    plt.savefig(filename, dpi=240)
    plt.close()
    plt.clf()

    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_obstype(obstype='PC_Airglow_Appr_4',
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


    [wavelength, spectra, counts, error, alt_range, nspectras] = get_profile_spectra_by_obstype(obstype='PC_AIRGLOW_APPR_3', rowselect=range(18, 31))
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

    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided')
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

    ground_cal = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
    wave_gc, gc = np.genfromtxt(ground_cal, unpack=True, delimiter=',')
    cal_gc = spectres.spectres(wave_gc, wave, cal)
    gc *= cal_gc
    gc[np.where(cal < 0.0)] = 0.0
    gc[np.where((wave_gc > 1178) & (wave_gc < 1260))] = 0.

    mymlr.mlr_fit()

    [coef, corr, sigma, X, fit, _] = mymlr.get_results()

    # plot_fit(wavefit, spectfit, wavefit, fit)
    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'}, dataerror=errorfit)



def profile_spect(wavelength, spectra, at_wavelength, width=0):
    wave_index = np.argmin(np.abs(wavelength - at_wavelength))
    if width == 0:
        return spectra[wave_index, :]
    else:
        return np.nansum(spectra[wave_index-width:wave_index+width, :], axis=0)



def plot_AUOD():
    [alt_profile, wave_profile, synspect, ch4_ver, ch4_tau] = get_tau('[CH4]', 'N2+e LBH', 'ch4abs.sig',
                                                                  normfile='n2_lbh.syn', mass=16)
    [_, _, _, c2h2_ver, c2h2_tau] = get_tau('[C2H2]', 'N2+e LBH', 'c2h2abs.sig', normfile='n2_lbh.syn', mass=26)
    [_, _, _, c2h6_ver, c2h6_tau] = get_tau('[C2H6]', 'N2+e LBH', 'c2h6abs.sig', normfile='n2_lbh.syn', mass=30)

    tau_total = ch4_tau + c2h2_tau + c2h6_tau

    int_profile_total = calc_int(ch4_ver+c2h2_ver+c2h6_ver, wave_profile, synspect, tau_total, alt_profile)
    int_profile_ch4 = calc_int(ch4_ver, wave_profile, synspect, tau_total, alt_profile)
    int_profile_c2h2 = calc_int(c2h2_ver, wave_profile, synspect, tau_total, alt_profile)
    int_profile_c2h6 = calc_int(c2h6_ver, wave_profile, synspect, tau_total, alt_profile)

    auod_ch4 = get_auod(alt_profile, ch4_tau)
    auod_c2h2 = get_auod(alt_profile, c2h2_tau)
    auod_c2h6 = get_auod(alt_profile, c2h6_tau)

    fig, ax = plt.subplots(dpi=200, figsize=(8, 5))
    plt.plot(wave_profile, auod_ch4, label='CH$_4$')
    plt.plot(wave_profile, auod_c2h2, label='C$_2$H$_2$')
    plt.plot(wave_profile, auod_c2h6, label='C$_2$H$_6$')
    plt.xlabel('Wavelength (A)')
    plt.ylabel('Altitude (km)')
    plt.title('Altitude of unit optical depth')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'Tau_AUOD.png'), dpi=200)
    plt.close()


    tau_at = 1493
    fig, ax = plt.subplots(dpi=200, figsize=(8, 5))
    plt.plot(profile_spect(wave_profile, ch4_tau, tau_at), alt_profile, label=f'CH$_4$ {tau_at}')
    plt.plot(profile_spect(wave_profile, c2h2_tau, tau_at), alt_profile, label=f'C$_2$H$_2$ {tau_at}')
    plt.plot(profile_spect(wave_profile, c2h6_tau, tau_at), alt_profile, label=f'C$_2$H$_6$ {tau_at}')

    plt.plot(profile_spect(wave_profile, ch4_tau, 1561), alt_profile, label='CH$_4$ 1561', linestyle='dashed')
    plt.plot(profile_spect(wave_profile, c2h2_tau, 1561), alt_profile, label='C$_2$H$_2$ 1561', linestyle='dashed')
    plt.plot(profile_spect(wave_profile, c2h6_tau, 1561), alt_profile, label='C$_2$H$_6$ 1561', linestyle='dashed')
    plt.xlabel('Tau')
    plt.ylabel('Altitude (km)')
    plt.title(f'Tau at {tau_at} A')
    # plt.xlim([0.001,2])
    ax.set_xscale('log')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'Tau_profile_{tau_at}.png'), dpi=200)
    plt.close()

    fig, ax = plt.subplots(dpi=200, figsize=(8, 5))
    plt.plot(np.exp(-profile_spect(wave_profile, ch4_tau, tau_at)), alt_profile, label=f'CH$_4$ {tau_at}')
    plt.plot(np.exp(-profile_spect(wave_profile, c2h2_tau, tau_at)), alt_profile, label=f'C$_2$H$_2$ {tau_at}')
    plt.plot(np.exp(-profile_spect(wave_profile, c2h6_tau, tau_at)), alt_profile, label=f'C$_2$H$_6$ {tau_at}')

    plt.plot(np.exp(-profile_spect(wave_profile, ch4_tau, 1561)), alt_profile, label='CH$_4$ 1561', linestyle='dashed')
    plt.plot(np.exp(-profile_spect(wave_profile, c2h2_tau, 1561)), alt_profile, label='C$_2$H$_2$ 1561', linestyle='dashed')
    plt.plot(np.exp(-profile_spect(wave_profile, c2h6_tau, 1561)), alt_profile, label='C$_2$H$_6$ 1561', linestyle='dashed')
    plt.xlabel('Tau')
    plt.ylabel('Altitude (km)')
    plt.title(f'Tau at {tau_at} A')
    plt.xlim([0.0,1.1])
    # ax.set_xscale('log')
    plt.legend()
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', f'Tau_eminus_profile_{tau_at}.png'), dpi=200)
    plt.close()



    auric_basedir = os.path.join(get_conf_val("auric_run_path"), 'testalice_tan_LBH_noabs')
    [zobs, nlook, look] = readview(os.path.join(auric_basedir, 'view.inp'))
    [zobs, res, nlam, wavelength, nlook, look, tanalt, spect] = readsyn(os.path.join(auric_basedir, 'n2_lbh.syn'), radius=1188.0,
                                                                        zobs=zobs)

    # plt.plot(wave_profile, int_profile[:,92])
    # plt.plot(wave_profile, int_profile)
    # plt.plot(wavelength, np.abs(1.0 - int_profile / spect.flatten()) * 100.)
    walt = np.argmin(np.abs(alt_profile-200))
    plt.plot(wavelength/10, np.exp(-ch4_tau[:, walt]*10), label='CH$_4$')
    plt.plot(wavelength/10, np.exp(-c2h2_tau[:, walt]), label='C$_2$H$_2$', color='red')
    plt.plot(wavelength/10, np.exp(-c2h6_tau[:, walt]*20), label='C$_2$H$_6$', color='blue')
    plt.xlim([135.0, 160.0])
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Transmission')
    plt.legend(loc='lower right')
    plt.title('Transmission of CH$_4$, C$_2$H$_2$, and C$_2$H$_6$')
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'N2_hydrocarbon_transmission.png'), dpi=200)
    plt.close()

    # print(np.c_[alt_profile, int_profile])
    # print(np.trapz(int_profile[:, 5], x=alt_profile))
    # print(np.trapz(spect.flatten(), x=wavelength))




    [ch4_alt_profile, wave_profile, synspect, ver, ch4_tau] = get_tau('[CH4]', 'N2+e LBH', 'ch4abs.sig',
                                                                  normfile='n2_lbh.syn', mass=16)
    ch4_int_profile = calc_int_prof(ver, wave_profile, synspect, ch4_tau, ch4_alt_profile)
    [c2h2_alt_profile, _, synspect, ver, c2h2_tau] = get_tau('[C2H2]', 'N2+e LBH', 'c2h2abs.sig', normfile='n2_lbh.syn', mass=26)
    c2h2_int_profile = calc_int_prof(ver, wave_profile, synspect, c2h2_tau, c2h2_alt_profile)
    [c2h6_alt_profile, _, synspect, ver, c2h6_tau] = get_tau('[C2H6]', 'N2+e LBH', 'c2h6abs.sig', normfile='n2_lbh.syn', mass=30)
    c2h6_int_profile = calc_int_prof(ver, wave_profile, synspect, c2h6_tau, c2h6_alt_profile)


    # intfile = os.path.join(get_conf_val("auric_run_path"), 'testalice_disk_C2H2', 'dayglo.int')
    # intalts, ints, intlabels, _ = readstd(intfile)
    CH4intT = np.abs(scipy.integrate.cumtrapz(ch4_int_profile, x=ch4_alt_profile, initial=ch4_int_profile[0]))
    C2H2intT = np.abs(scipy.integrate.cumtrapz(c2h2_int_profile, x=c2h2_alt_profile, initial=c2h2_int_profile[0]))
    C2H6intT = np.abs(scipy.integrate.cumtrapz(c2h6_int_profile, x=c2h6_alt_profile, initial=c2h6_int_profile[0]))
    cm = plt.cm.viridis(np.linspace(0, 1, 3))
    fig, ax = plt.subplots(dpi=200, figsize=(8, 5))
    ax.set_prop_cycle('color', list(cm))
    ax.plot(CH4intT / CH4intT[-1], ch4_alt_profile, label='CH$_4$')
    ax.plot(C2H2intT / C2H2intT[-1], c2h2_alt_profile, label='C$_2$H$_2$')
    ax.plot(C2H6intT / C2H6intT[-1], c2h6_alt_profile, label='C$_2$H$_6$')
    plt.legend()
    ax.set_xlabel('Fraction of total intensity')
    ax.set_ylabel('Altitude (km)')
    plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'N2_hydrocarbon_altfraction.png'), dpi=200)


if __name__ == '__main__':
    plot_AUOD()
    plot_AGU_2022()








