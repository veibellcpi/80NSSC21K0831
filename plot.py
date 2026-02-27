import matplotlib.pyplot as plt
import numpy as np
import logging
import alice_logging
from spectres import spectres
import os

from alice_config import get_conf_val
from pyauric import *
from helperscripts import mapsourcecolor
from analyze_alice import *
from vmlr.plot_spectra import texify


def plot_alice_planet_overlay(wavelength, spectra, inframe):
    fig = plt.figure()
    im = plt.imshow(spectra, aspect='auto', extent=[np.min(wavelength), np.max(wavelength), 0, 31],
                    interpolation='none')  # norm=LogNorm(vmin=1, vmax=300)

    planet_overlay = spectra[:]
    for i in range(inframe.size):
        planet_overlay[i, :] = inframe[i]
    planet_overlay[:, 0:-32] = np.nan

    plt.imshow(planet_overlay, aspect='auto', extent=[np.min(wavelength), np.max(wavelength), 0, 31],
               interpolation='none', origin='lower')

    plt.plot(wavelength, wavelength * 0. + np.min(np.nonzero(inframe)) - 0.5, color='red', linewidth=0.5)
    plt.plot(wavelength, wavelength * 0. + np.max(np.nonzero(inframe)) + 0.5, color='red', linewidth=0.5)

    fig.colorbar(im)
    plt.show()


def plot_all_ispectra(wavelength, spectra, ispectra, info=None):
    logging.debug(f'Plotting all rows of {info}')

    nrows = len(ispectra[0])
    fig, axs = plt.subplots(nrows, 1, sharex=True)
    plt.xlim([800, 1800])
    fig.subplots_adjust(hspace=0)
    for i in range(nrows):
        axs[i].plot(wavelength[ispectra[0][i], ispectra[1][i], :], spectra[ispectra[0][i], ispectra[1][i], :])


        axs[i].set_ylim([0, 3])
        axs[i].yaxis.set_visible(False)

    if info is not None:
        axs[0].set_title(info)
    axs[-1].set_xlabel('Wavelength (A)')
    plt.show()


def plot_all_ispectra_by_var(wavelength, spectra, ispectra, VARs, VARbins=np.arange(5,105, 10), info=None):
    logging.debug(f'Plotting all ispectra by SZA of {info}')

    nrows = len(ispectra[0])
    rows = ispectra[1]
    plotrows = np.unique(rows)
    nplots = len(VARbins)
    fig, axs = plt.subplots(nplots, 1, sharex=True)
    plt.xlim([800, 1800])
    fig.subplots_adjust(hspace=0)
    for i in range(nrows):
        ploti = np.argmin(np.abs(VARs[ispectra[0][i], ispectra[1][i]] - VARbins))
        axs[ploti].plot(wavelength[ispectra[0][i], ispectra[1][i], :], spectra[ispectra[0][i], ispectra[1][i], :], 'ko', markersize=0.3)

        axs[ploti].set_ylim([0, 3])
        axs[ploti].yaxis.set_visible(False)
        axs[ploti].set_ylabel(VARbins[ploti])

    VARWidth = VARbins[1]-VARbins[0]
    for i in range(nplots):
        axs[i].text(0.9, 0.9, f'SZA {VARbins[i]-VARWidth/2:3.0f} - {VARbins[i]+VARWidth/2:3.0f}', horizontalalignment='right',
                    verticalalignment='top', transform=axs[i].transAxes)

    if info is not None:
        axs[0].set_title(info)
    axs[-1].set_xlabel('Wavelength (A)')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Categorize_BySZA.png', dpi=120)
    plt.show()


def plot_all_ispectra_by_row(wavelength, spectra, ispectra, info=None):
    logging.debug(f'Plotting all ispectra by row of {info}')

    nrows = len(ispectra[0])
    rows = ispectra[1]
    plotrows, rowcount = np.unique(rows, return_counts=True)
    nplots = len(np.unique(rows))
    fig, axs = plt.subplots(nplots, 1, sharex=True)
    plt.xlim([800, 1800])
    fig.subplots_adjust(hspace=0)
    firstforrow = np.zeros(len(plotrows))
    for i in range(nrows):
        ploti = np.where(plotrows == rows[i])[0][0]
        axs[ploti].plot(wavelength[ispectra[0][i], ispectra[1][i], :], spectra[ispectra[0][i], ispectra[1][i], :], 'ko', markersize=0.3)

        if firstforrow[ploti] == 0:
            axs[ploti].text(0.9, 0.9, f'Row {ispectra[1][i]}: N{rowcount[ploti]}', horizontalalignment='right',
                        verticalalignment='top', transform=axs[ploti].transAxes)
            axs[ploti].set_ylim([0, 3])
            axs[ploti].yaxis.set_visible(False)
            axs[ploti].set_ylabel(plotrows[ploti])

        firstforrow[ploti] = 1

    if info is not None:
        axs[0].set_title(info)
    axs[-1].set_xlabel('Wavelength (A)')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_Categorize_ByRow.png', dpi=120)
    plt.show()


def plot_alts_by_row(ALTs, SZAs, ispectra, info=''):
    fig, axs = plt.subplots(1, 2, sharey=True)
    axs[0].plot(SZAs, ALTs,'.')
    axs[0].set_xlabel('SZA (deg)')
    axs[0].set_ylabel('ALT (km)')
    axs[0].set_title(info)

    axs[1].plot(ispectra, ALTs.flatten(), '.')
    axs[1].set_xlabel('Row number')
    axs[1].set_ylabel('ALT (km)')
    source_safe_string = re.sub(r'[^\w]', '', info)
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_AllAlts_{info}.png', dpi=120)

def plot_auric_run_profile(basedir, sources=None, bandpass=None, plotmerge=True, yrange=None):
    if sources is None:
        sources = ['co_4pg.syn', 'n2_lbh.syn']
    if bandpass is None:
        bandpass = [1300, 1600]
    if yrange is None:
        yrange = [250, 2250]

    logging.debug(f'Plotting AURIC profile for directory: {basedir}')

    [zobs, nlook, look] = readview(f'{basedir}view.inp')
    [zobs, res, nlam, wavelength, nlook, look, tanalt, spect] = readsyn(f'{basedir}merge.syn', radius=1188.0, zobs=zobs)

    fig, ax = plt.subplots(dpi=100, figsize=(10, 6))
    if plotmerge:
        ax.plot(np.sum(spect, axis=0).flatten(), tanalt, label='Full Model', color='red')
    ax.set_xlabel('Total Intensity (R)')
    ax.set_ylabel('Tangent Altitude (km)')

    addsyns = ['co_4pg.syn', 'n2_lbh.syn', 'n2_vk.syn']

    [nalt, intalt, lab, ion] = readion(f'{basedir}dayglo.int')

    for source in sources:
        if source.endswith('.syn'):
            [zobs, res, nlam, wavelength, nlook, look, tanalt, spect] = readsyn(basedir + source, radius=1188.0,
                                                                                zobs=zobs)
            plt.plot(np.sum(spect, axis=0).flatten(), tanalt, label=mapfilenames(source), color=mapsourcecolor(mapfilenames(source)))
        else:
            if source in lab:
                plt.plot(ion[:, np.where(np.array(lab) == source)].flatten(), tanalt, label=texify(source), color=mapsourcecolor(source))


    plt.ylim(yrange)
    plt.xscale('log')
    plt.legend()
    filename = f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_limb_profile.png'
    print(f'Saving {filename}')
    plt.savefig(filename, figsize=(14,8), dpi=160)


def plot_auric_den_profile(basedir, sources=None, bandpass=None):
    if sources is None:
        sources = ['[CH4]', '[CO]']
    if bandpass is None:
        bandpass = [1300, 1600]

    logging.debug(f'Plotting AURIC profile for directory: {basedir}')

    [zobs, nlook, look] = readview(f'{basedir}view.inp')

    fig, ax = plt.subplots(dpi=100, figsize=(12, 8))

    ax.set_xlabel('Density (cm$^{-3}$)')
    ax.set_ylabel('Tangent Altitude (km)')

    addsyns = ['co_4pg.syn', 'n2_lbh.syn', 'n2_vk.syn']

    [nalt, atmalt, nden, denname, den, tn] = readatm(f'{basedir}atmos.dat')

    for source in sources:
        if source in denname:
            plt.plot(den[:, np.where(np.array(denname) == source)].flatten(), atmalt, label=source, color=mapsourcecolor(source))


    plt.ylim([0, 2250])
    plt.legend()
    filename = f'{get_conf_val("plot_path")}Misc{os.sep}/TestAlice_limb_profile.png'
    print(f'Saving {filename}')
    plt.savefig(filename, dpi=240)

def plot_used_spectra(wavelength, spectra, counts, error, rowselect=None, ispectra=None, SZAs=None, ALTs=None):
    nrows = len(ispectra[0])
    logging.debug(f'Plotting used spectra. Should have {nrows} rows')

    if nrows == 0:
        return

    fig, axs = plt.subplots(nrows+1, 1, sharex=True)
    plt.xlim([1370, 1550])
    plt.xlim([1200, 1240])
    fig.subplots_adjust(hspace=0)

    for i in range(nrows):
        wl = wavelength[ispectra[0][i], ispectra[1][i], :]
        cn = counts[ispectra[0][i], ispectra[1][i], :]

        cn = spectres.spectres(wl[::2], wl, cn)
        wl = wl[::2]

        axs[i].plot(wl, cn)
        axs[i].set_ylim([0, 5])
        axs[i].set_ylim([0, 15])

        if SZAs is not None:
            if np.size(np.shape(SZAs)) == 2:
                axs[i].text(0.9, 0.9, 'Row {} -- Alt {:5.0f} -- SZA {:4.0f}'.format(ispectra[1][i], ALTs[ispectra[0][i],ispectra[1][i]], SZAs[ispectra[0][i],ispectra[1][i]]), horizontalalignment='right',
                        verticalalignment='top', transform=axs[i].transAxes)
            else:
                axs[i].text(0.9, 0.9, 'Row {} -- Alt {:5.0f} -- SZA {:4.0f}'.format(ispectra[1][i], ALTs[ispectra[1][i]],
                                                                                    SZAs[ispectra[1][i]]),
                            horizontalalignment='right',
                            verticalalignment='top', transform=axs[i].transAxes)

        if i == 0:
            test = cn * 0.
        test += cn
    axs[i + 1].plot(wl, test, linestyle='dashed')
    axs[i + 1].set_ylim([0, 15])
    axs[i + 1].set_ylim([0, 50])
    plt.show()


def plot_lya():
    lya_ipm = np.load(path.join(get_conf_val('combined_data_path'), 'lya_ipm.npz'))
    lya_ipm_wavelength = lya_ipm['wavelength'] # [15,:]
    lya_ipm_rads = lya_ipm['radiance'] # [15,:]

    ground_cal = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
    wave_gc, gc = np.genfromtxt(ground_cal, unpack=1, delimiter=',')

    fig = plt.figure()
    plt.plot(lya_ipm_wavelength[14, :], lya_ipm_rads[14, :] / np.nanmax(lya_ipm_rads[14, :]), label='IPM 14')
    plt.plot(lya_ipm_wavelength[15, :], lya_ipm_rads[15, :]/np.nanmax(lya_ipm_rads[15, :]), label='IPM 15')
    plt.plot(lya_ipm_wavelength[16, :], lya_ipm_rads[16, :] / np.nanmax(lya_ipm_rads[16, :]), label='IPM 16')
    plt.plot(wave_gc, gc / np.nanmax(gc), color='red', label='GC')

    plt.legend()
    plt.xlabel('Wavelength (A)')
    plt.ylabel('Normalized Radiance')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/lya_ipm_gc_rad.png')

    fig = plt.figure()
    lya_ipm_counts = lya_ipm['counts']
    plt.plot(lya_ipm_wavelength[14, :], lya_ipm_counts[14, :] / np.nanmax(lya_ipm_counts[14, :]), label='IPM 14')
    plt.plot(lya_ipm_wavelength[15, :], lya_ipm_counts[15, :]/np.nanmax(lya_ipm_counts[15, :]), label='IPM 15')
    plt.plot(lya_ipm_wavelength[16, :], lya_ipm_counts[16, :] / np.nanmax(lya_ipm_counts[16, :]), label='IPM 16')

    calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
    wave, cal = np.genfromtxt(calfile, unpack=1)
    gc_cnt = spectres.spectres(wave, wave_gc, gc, verbose=False)

    plt.plot(wave_gc, gc_cnt*cal / np.nanmax(gc_cnt*cal), color='red', label='GC Count')

    plt.legend()
    plt.xlabel('Wavelength (A)')
    plt.ylabel('Normalized Counts')

    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/lya_ipm_gc_cnt.png')
    plt.show()





