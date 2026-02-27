import matplotlib.dates as mdates
from tqdm import tqdm

from mission import load_full_mission
from analyze_alice import *
import os
import glob
import dateutil
import logging
import alice_logging

logger = logging.getLogger(__name__)

# from pympler import tracker
# import tracemalloc


def plot_all_quicklook():
    filebase = get_conf_val('observation_path')

    files = glob.glob(filebase + '*201507*/*.fit')
    files = glob.glob(filebase + '*20150714*/*.fit')
    files = glob.glob(os.path.normpath(filebase + '*20150714_029917/ali_0299177830_0x4b2_sci.fit'))


    logger.info(f"Plotting quicklooks for {len(files)} files")

    # tr = tracker.SummaryTracker()
    # tracemalloc.start()

    pbar = tqdm(files)

    for file in pbar:

        plotname = plot_quicklook(file, quiet=True)
        if plotname is not None:
            pbar.set_description(plotname[22:])

        # tr.print_diff()
        # snapshot = tracemalloc.take_snapshot()
        # top_stats = snapshot.statistics('lineno')
        #
        # print("[ Top 5 ]")
        # for stat in top_stats[:5]:
        #     print(stat)


def plot_quicklook(filename, outdir=None, quiet=False):
    if outdir is None:
        outdir = get_conf_val('plot_path')

    [wavelength, spectra, counts, error, time, obstype] = read_alice(filename)

    FOV = fov_geom(time)
    inframe = FOV['LIMB']
    ondisk = FOV['DISK']
    limbindex = np.flatnonzero(inframe)
    diskindex = np.flatnonzero(ondisk)
    # if np.min(FOV['ALT']) > 2000:
    #     return

    try:
        fig = plt.figure(0)

        ax1 = plt.subplot(221)

        im = ax1.imshow(spectra, aspect='auto', extent=[np.min(wavelength/10.), np.max(wavelength/10.), 0, 31],
                        interpolation='none', vmax=20)  # norm=LogNorm(vmin=1, vmax=300)

        planet_overlay = np.zeros_like(spectra)
        for i in range(0, inframe.size):
            planet_overlay[i, :] = inframe[i]
        planet_overlay[:, 0:-32] = np.nan

        im2 = ax1.imshow(planet_overlay, aspect='auto', extent=[np.min(wavelength/10.), np.max(wavelength/10.), 0, 31],
                         interpolation='none', origin='lower')

        if np.sum(diskindex) > 0:
            ax1.plot(wavelength/10., wavelength * 0. + np.min(diskindex) - 0.5, color='red', linewidth=0.5)
            ax1.plot(wavelength/10., wavelength * 0. + np.max(diskindex) + 0.5, color='red', linewidth=0.5)

        ax1.set_xlabel('Wavelength (nm)')
        ax1.set_ylabel('Detector row')
        ax1.set_title(time)

        fig.colorbar(im)

        ax2 = plt.subplot(222)
        plot_alice_fov(time, zoom=True)
        ax2.set_xlabel('FOV x (rad)')
        ax2.set_ylabel('FOV y (rad)')

        ymax = 0
        ax3 = plt.subplot(223)
        for i in limbindex:
            ax3.plot(wavelength[i, :]/10., spectra[i, :], linewidth=0.5)
            ymax = np.maximum(ymax, np.max(spectra[i, np.where(np.logical_and(wavelength[i, :] > 1300, wavelength[i, :] < 1600))]))
        ax3.set_xlim([80, 160])
        if ymax != 0:
            ax3.set_ylim([0, ymax*1.1])
        ax3.set_xlabel('Wavelength (nm)')
        ax3.set_ylabel(r'Intensity ($\frac{photon}{cm^2s}$)')


        nbin = spectra[:, i].size
        bands = {'1356': np.zeros(nbin), '1216': np.zeros(nbin)}
        for i in range(0, nbin):
            w = np.where(np.logical_and(wavelength[i, :] > 1350, wavelength[i, :] < 1360))
            bands['1356'][i] = np.trapz(spectra[i, w], x=wavelength[i, w])

            w = np.where(np.logical_and(wavelength[i, :] > 1210, wavelength[i, :] < 1220))
            bands['1216'][i] = np.trapz(spectra[i, w], x=wavelength[i, w])

        ax4 = plt.subplot(224)
        ax4.plot(FOV['LOOK'], bands['1216'], marker='o')
        ax4.set_xlabel('Look Angle (rad)')
        ax4.set_ylabel(r'Lyman Alpha Intensity ($\frac{photon}{cm^2s}$)')
        # ax4.set_ylim([0, 2000])

        plt.tight_layout(h_pad=1.3)

        plotfilename = os.path.join(outdir, obstype, f'{os.path.basename(filename)}.png')
        os.makedirs(os.path.dirname(plotfilename), exist_ok=True)
        if not quiet:
            logger.info(f'Saving {plotfilename}')
        plt.savefig(plotfilename, dpi=240)
        plt.clf()
        plt.close('all')
    except Exception as e:
        logger.error(f'Plotting failed for file: {filename} -- {e}')
        return None

    return(plotfilename)


def plot_mission_figures():
    load_alice_spice()
    alice_data = load_full_mission()

    date_et = alice_data['time'][:,0]
    et = spice.str2et(date_et)
    date_utc = np.array([dateutil.parser.parse(i) for i in date_et])
    obst = alice_data['obstypes'][:,0]
    # dists = np.array([i['SCDIST'] for i in alice_data['FOV_GEOM']])
    dists = alice_data['SCDIST']

    # inframe = np.sum(np.array([i['LIMB'] for i in alice_data['FOV_GEOM']]), axis=1)
    inframe = np.sum(alice_data['LIMB'], axis=1)
    [_, ind1] = np.unique(obst, return_index=True)
    ind2 = np.nonzero(inframe)
    ind = np.intersect1d(ind1, ind2)


    # et = et.ravel()
    # obst = obst.ravel()
    dists = dists.ravel()

    ind = ind[np.argsort(et[ind])]

    fig, ax = plt.subplots()
    plt.plot(date_utc[ind], dists[ind], marker='.')
    plt.ylabel('Distance (km)')
    plt.xlabel('Time')
    plt.yscale('log')
    for i in ind:
        plt.text(date_utc[i], dists[i], obst[i], fontsize='xx-small', clip_on=True)


    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate()

    filename = os.path.join(get_conf_val('plot_path'), 'Mission','obstimes.png')
    logger.info(f'Saving {filename}')
    plt.savefig(filename, dpi=240)

    plt.axis([16630, 16631, 10723, 694846])
    filename = os.path.join(get_conf_val('plot_path'), 'Mission','obstimes-zoom.png')
    logger.info(f'Saving {filename}')
    plt.savefig(filename, dpi=240)

    plt.clf()
    plt.close('all')
