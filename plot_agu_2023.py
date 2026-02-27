import numpy as np
import matplotlib.pyplot as plt
import os

import scipy
from matplotlib.cm import ScalarMappable
from vmlr import delta_spect
from pyauric import readview, readstd, readsyn, get_species_number_density

from alice_config import get_conf_val


def TestRatioPlot():
    """
    Plot
    :return:
    """

    basepath = os.path.join(get_conf_val("auric_run_path"), 'testalice_disk_C2H2')
    viewfile = f'{basepath}view.inp'
    cofile = f'{basepath}co_4pg.syn'
    lbhfile = f'{basepath}n2_lbh.syn'
    mergefile = f'{basepath}merge.syn'
    verfile = f'{basepath}e_impact.ver'
    intfile = f'{basepath}dayglo.int'
    [zobs, _, _] = readview(viewfile)
    intalts, ints, intlabels, _ = readstd(intfile)
    [zobs, res, nlam, colam, nlook, look, tanalt, cospect] = readsyn(cofile, radius=1188.0 ,zobs=zobs)
    [zobs, res, nlam, lbhlam, nlook, look, tanalt, lbhspect] = readsyn(lbhfile, radius=1188.0, zobs=zobs)
    [zobs, res, nlam, lam, nlook, look, tanalt, mergespect] = readsyn(mergefile, radius=1188.0, zobs=zobs)

    int_1493 = (ints[:, np.where(np.array(intlabels) == 'N2+e 1493 A')[0]]).flatten()
    int_1561 = (ints[:, np.where(np.array(intlabels) == 'CO+e 1561 A')[0]]).flatten()

    spect_1493 = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(1493), convolve=0)
    spect_1561 = delta_spect(lam, lam, mergespect[: -1], 5, None, np.array(1561), convolve=0)

    spect_1493 = spect_1493/np.max(spect_1493) * int_1493
    spect_1561 = spect_1561/np.max(spect_1561) * int_1561



    cm = plt.cm.viridis(np.linspace(0, 1, 3))
    fig, axs = plt.subplots(1, 1, figsize=(12,8), dpi= 100)
    # plt.prop_cycle('color', list(cm))
    plt.plot(colam, cospect[:,-1], label='CO 4PG')
    plt.plot(lbhlam, lbhspect[:, -1], label='N2 LBH')
    plt.plot(lam, spect_1493, label='N2+e 1493')
    plt.plot(lam, spect_1561, label='CO+e 1561')
    plt.plot(lam, mergespect[:,-1], label='Total')
    plt.xlabel('Wavelength (nm)')
    plt.ylabel('Intensity')

    plt.xlim([1450, 1600])
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Appr4_4pgcontrib.png', dpi=120)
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
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Appr4_intensities.png', dpi=120)
    plt.show()


    atmfile = f'{basepath}atmos.dat'
    (alt, N2den) = get_species_number_density(atmfile, 'N2')
    (alt, COden) = get_species_number_density(atmfile, 'CO')
    # (alt, Cden) = get_species_number_density(atmfile, 'C')
    (alt, CHden) = get_species_number_density(atmfile, 'CH4')
    (alt, Tden) = get_species_number_density(atmfile, 'Total')

    N2vcolden = np.abs(scipy.integrate.cumtrapz(N2den, x=alt, initial=0))
    COvcolden = scipy.integrate.cumtrapz(COden, x=alt, initial=0)
    CHvcolden = scipy.integrate.cumtrapz(CHden, x=alt, initial=0)
    Tvcolden = np.abs(scipy.integrate.cumtrapz(Tden, x=alt, initial=Tden[0]))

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
    axs[1].plot(N2den, alt, label='N2')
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
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Appr4_mixratio.png', dpi=120)
    plt.show()



    veralts, ver, verlabels, _ = readstd(verfile)
    N2LBH = (ver[:, np.where(np.array(verlabels) == 'N2+e LBH')[0]]).flatten()
    N21493 = (ver[:, np.where(np.array(verlabels) == 'N2+e 1493 A')[0]]).flatten()
    CO4PG = (ver[:, np.where(np.array(verlabels) == 'CO+e 4PG')[0]]).flatten()
    fig, axs = plt.subplots(3, 1, figsize=(12, 8), dpi=100)
    plt.subplots_adjust(hspace=0.4)
    axs[0].set_prop_cycle('color', list(cm))
    axs[0].plot(N2LBH, veralts, label='N2 LBH')
    axs[0].plot(N21493, veralts, color='mediumpurple', label='N2 1493')
    axs[0].plot(CO4PG, veralts, label='CO 4PG')

    axs[0].set_xscale('log')

    ax2 = axs[0].twiny()
    ax2.set_prop_cycle('color', list(cm))
    ax2.plot(N2den, alt, label='N2 Den', linestyle='dashed')
    ax2.plot(COden, alt, label='CO Den', linestyle='dashed')
    ax2.set_xscale('log')
    axs[0].legend()
    axs[0].set_xlabel('Volume Emission Rate')
    ax2.set_xlabel('Density')
    axs[0].set_ylabel('Altitude')
    ax2.legend(loc='lower left')

    axs[1].set_prop_cycle('color', list(cm))
    axs[1].plot(N2den / Tden, Tvcolden, label='N2')
    axs[1].plot(COden / Tden, Tvcolden, label='CO')
    # axs[1].plot(CHden / Tden, Tvcolden, label='CH4')
    axs[1].set_xlabel('Mixing ratio')
    axs[1].set_ylabel('Total Vertical Column Density (cm$^{-2}$)')
    axs[1].set_yscale('log')
    axs[1].set_xscale('log')
    axs[1].legend()


    from plot_agu_2022 import get_tau
    from alice_auric import calc_int_prof
    [alt_profile, wave_profile, synspect, ver, lbh_tau] = get_tau('[N2]', 'N2+e LBH', 'n2_ion.sig', normfile='n2_lbh.syn')
    n2_int_profile = calc_int_prof(ver, wave_profile, synspect, lbh_tau, alt_profile)

    [co_alt_profile, wave_profile, synspect, ver, co_tau] = get_tau('[CO]', 'CO+e 4PG', 'co_ion.sig', normfile='co_4pg.syn')
    co_int_profile = calc_int_prof(ver, wave_profile, synspect, co_tau, co_alt_profile)

    intalts, ints, intlabels, _ = readstd(intfile)
    N2LBHint = (ints[:, np.where(np.array(intlabels) == 'N2+e LBH')[0]]).flatten()
    CO4PGint = (ints[:, np.where(np.array(intlabels) == 'CO+e 4PG')[0]]).flatten()
    N2LBHintT = np.abs(scipy.integrate.cumtrapz(n2_int_profile, x=alt_profile, initial=n2_int_profile[0]))
    CO4PGintT = np.abs(scipy.integrate.cumtrapz(co_int_profile, x=co_alt_profile, initial=co_int_profile[0]))
    axs[2].set_prop_cycle('color', list(cm))
    axs[2].plot(N2LBHintT/N2LBHintT[-1] , alt_profile, label='N2 LBH')
    axs[2].plot(CO4PGintT/CO4PGintT[-1] , co_alt_profile, label='CO 4PG')

    print(f'N2 95% at {alt_profile[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))]}')
    print(f'N2 density at rollover: {N2LBHintT[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))]}')
    print(f'CO2 95% at {alt_profile[np.argmin(np.diff(N2LBHintT/N2LBHintT[-1],2))]}')
    axs[2].set_xlabel('Fraction of total intensity')
    axs[2].set_ylabel('Altitude (km)')
    # axs[2].set_yscale('log')
    # axs[2].set_xscale('log')
    # axs[2].set_ylim([0, 500])
    axs[2].legend()

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Appr4_ver.png', dpi=120)
    plt.show()



    from scipy.signal import savgol_filter
    obstype = 'PC_Airglow_Appr_4' #PC_AIRGLOW_APPR_3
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
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # fig.colorbar(sm, ax=axs[0])

    for i in np.arange(n_obs):
        curwave = wavelength[ispectra[0][i], ispectra[1][i], :]
        currad = sp.signal.savgol_filter(counts[ispectra[0][i], ispectra[1][i], :], 5, 1)
        wt = np.where((curwave > top[0]) & (curwave < top[1]))[0]
        wb = np.where((curwave > bottom[0]) & (curwave < bottom[1]))[0]
        int_top[i] = np.trapz(currad[wt], curwave[wt])#/np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wt+len(wt)] , curwave[wt+len(wt)])
        int_bottom[i] = np.trapz(currad[wb], curwave[wb])#/np.trapz(sp.signal.savgol_filter(currad, 5, 1)[wb+len(wb)] , curwave[wb+len(wb)])
        whigh = np.argmin(np.abs(curwave - 1700))
        wlow = np.argmin(np.abs(curwave - 1540))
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

    # axs[2].hist(alice_data['INC'][ispectra[0][np.where(int_top/int_bottom < 0.8)[0]], ispectra[1][np.where(int_top/int_bottom < 0.8)[0]]])
    # axs[2].hist(
    #     alice_data['INC'][ispectra[0][np.where(int_top / int_bottom > 0.8)[0]], ispectra[1][np.where(int_top / int_bottom > 0.8)[0]]])
    # axs[2].set_xlabel('SZA')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_{obstype}_quality.png', dpi=120)
    plt.show()


    fig, axs = plt.subplots(3, 1)
    fig.subplots_adjust(hspace=0.5)

    # axs[0].scatter(int_top, int_bottom, color=cmap(norm(ispectra[0][:])))
    # axs[0].scatter(alice_data['ALT'][ispectra[0][:], ispectra[1][:]], int_top/int_bottom, color=cmap(norm(ispectra[0][:])))
    # axs[0].plot(alice_data['ALT'][ispectra[0][:], ispectra[1][:]],alice_data['ALT'][ispectra[0][:], ispectra[1][:]]*0.+1., linestyle='dashed')
    axs[0].hist(int_top/int_bottom)
    # axs[0].hist(int_top)
    # axs[0].hist(int_bottom)
    # sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    # fig.colorbar(sm, ax=axs[0])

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

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_{obstype}_coverage.png', dpi=120)
    plt.show()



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

    for i in np.arange(n_obs):
        curwave = wavelength[ispectra[0][i], ispectra[1][i], :]
        currad = sp.signal.savgol_filter(counts[ispectra[0][i], ispectra[1][i], :], 5, 1)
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
    axs[1].set_ylim([0, 0.25])
    for row in rows:
        w = np.where(ispectra[1] == row)
        currad = scipy.signal.savgol_filter(np.nanmedian(counts[ispectra[0][w], ispectra[1][w], :], axis=0), 5, 1)

        axs[2].plot(curwave, currad, label=f'Row {row}')

    axs[2].set_xlim([1450, 1600])
    axs[2].set_ylim([0, 0.3])
    axs[2].set_xlabel('Wavelength (A)')
    axs[2].set_ylabel('Intensity average')
    axs[2].legend()

    # axs[2].hist(alice_data['INC'][ispectra[0][np.where(int_top/int_bottom < 0.8)[0]], ispectra[1][np.where(int_top/int_bottom < 0.8)[0]]])
    # axs[2].hist(
    #     alice_data['INC'][ispectra[0][np.where(int_top / int_bottom > 0.8)[0]], ispectra[1][np.where(int_top / int_bottom > 0.8)[0]]])
    # axs[2].set_xlabel('SZA')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_full_quality.png', dpi=120)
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

    axs[2].scatter(alice_data['ALT'][ispectra[0][wherevalid], ispectra[1][wherevalid]], alice_data['INC'][ispectra[0][wherevalid], ispectra[1][wherevalid]])
    axs[2].set_xlabel('Altitude')
    axs[2].set_ylabel('SZA')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_full_coverage.png', dpi=120)
    plt.show()


    sigmacon2 = lookup_values((int_top/int_bottom)[wherevalid], SZAs[ispectra[0][wherevalid], ispectra[1][wherevalid]])


    fig, axs = plt.subplots(3, 1, figsize=(8, 7), dpi=60)
    fig.subplots_adjust(hspace=0.5)
    # axs[0].hist(sigmacon2, bins=20)
    # axs[0].set_xlabel('$\Sigma$CO/N$_2$')
    # axs[0].set_ylabel('Count')

    cmap = plt.cm.plasma
    norm = plt.Normalize(vmin=np.nanmin(sigmacon2), vmax=np.nanmax(sigmacon2))
    axs[0].scatter(alice_data['PHA'][ispectra[0][wherevalid], ispectra[1][wherevalid]], alice_data['INC'][ispectra[0][wherevalid], ispectra[1][wherevalid]], color=cmap(norm(sigmacon2)))
    axs[0].set_xlabel('Longitude (deg)')
    axs[0].set_ylabel('Latitude (deg)')
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axs[0]).set_label(label='$\Sigma$CO/N$_2$', size=10)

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

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_full_LUT.png', dpi=120)
    plt.show()


    ignore=1
