import shutil
import subprocess
import numpy as np
import os
import glob
import re
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import scipy
from scipy.interpolate import LinearNDInterpolator

import logging
import alice_logging
from alice_config import get_conf_val

from pyauric import get_species_number_density, readsyn, readview, readstd, readatm, get_mixing_ratios

logger = logging.getLogger(__name__)

def run_auric(run_base, data_path='data_new4pg_with_hydrocarbons', atmos_input_file='atmos_steffl.dat', scale_n2=None, scale_co=None, set_sza=None):
    """
    Run AURIC with a given set of inputs
    :param run_base: Full working directory for run
    :param data_path: Subpath of desired data input directory
    :param atmos_input_file: Which atmosphere input file to use
    :param scale_n2: Scale factor for N2 densities
    :param scale_co: Scale factor for CO densities
    :param set_sza: Specified solar zenith angle for run
    :return: Result of AURIC subprocess execution
    """
    dbpath = f'../../../{data_path}/'
    auric_base = get_conf_val('auric_base_path')
    auric_exe = os.path.join(auric_base, 'bin', 'auric')
    command = list(f'{auric_exe} --dbpath={dbpath} --verbose --nalt=93 --spect-min=800.0 --spect-max=2000.0 --spect-res=1.0 --atmos-dat-file=../../inputs/{atmos_input_file} --ionos-dat-file=../../inputs/ionos.krasnopolsky.dat --solar-dat-file=../../inputs/solar_2011_06_21_pluto_33AU.dat'.split())
    if scale_n2 is not None:
        command.append(f'--scale-den-N2={str(scale_n2)}')
    if scale_co is not None:
        command.append(f'--scale-den-CO={str(scale_co)}')
    if set_sza is not None:
        command.append(f'--sza={str(set_sza)}')

    my_env = os.environ.copy()
    my_env['AURIC_HOME'] = auric_base
    my_env['LD_LIBRARY_PATH'] = f'{os.path.join(auric_base, "bin")}:/usr/local/lib'

    print(' '.join(command))

    return subprocess.run(' '.join(command), cwd=run_base, shell=True, env=my_env)


def build_lookup_table(auric_base=get_conf_val('auric_base_path'), data_postfix='data', run_postfix='run/testalice_disk_C2H2', output_postfix='run/LUT/', atmos_input_file='atmos_steffl.dat', regen=0):
    """
    Given a base to build from, generate a lookup table at a set of scaled CO densities and solar zenith angles
    :param auric_base: AURIC installation path [Default: get_conf_val('auric_base_path')]
    :param data_postfix:  Subpath to data folder with desired run specification data [Default: 'data']
    :param run_postfix: Subpath to run directory to use as a base for all scaled copies [Default: 'run/testalice_disk_C2H2']
    :param output_postfix: Subpath to use as storage for all LUT runs [Default: 'run/LUT']
    :param atmos_input_file: Specific atmosphere to use since multiple may exist in data directory [Default: atmos_steffl.dat]
    :param regen: Whether to use cached files or forcible regenerate [Default: 0]
    :return:
    """

    scale_cos = [0.0001, 0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0, 60.0, 80.0, 100.0, 150.0, 200.0, 500.0, 1000.0]
    pick_szas = np.arange(10, 90, 10)

    for scale_co in scale_cos:
        for set_sza in pick_szas:
            new_run = f'{auric_base}{output_postfix}co_{str(scale_co).replace(".","_")}_sza_{set_sza}/'
            if not os.path.isdir(new_run):
                os.mkdir(new_run)
                result =  run_auric(new_run, data_path=data_postfix, scale_co=scale_co, set_sza=set_sza)
            elif regen == 1:
                result = run_auric(new_run, data_path=data_postfix, scale_co=scale_co, set_sza=set_sza)


def lookup_values(ratio, sza, top=None, bottom=None, lut_postfix='LUT'):
    """
    Given a lookup table and specific intensity ratio/SZA, return density ratio
    :param ratio: Intensity ratio
    :param sza: Solar zenith angle
    :param top: Specific wavelength rage to integrate for CO source [Default: 1555-1570]
    :param bottom: Specific wavelength range to integrate for N2 source [Default: 1480-1500]
    :param lut_postfix: Which lookup table to use. [Default: 'LUT']
    :return: value from lookup table
    """
    if bottom is None:
        bottom = [1480, 1500]
    if top is None:
        top = [1555, 1570]
    lut_extension = lut_postfix.replace('/', '_').replace('\\', '_')
    rangestr = f'{top[0]}-{top[1]}_{bottom[0]}-{bottom[1]}'
    savefile = f'{get_conf_val("combined_data_path")}lut_{lut_extension}_{rangestr}.npz'
    if not os.path.exists(savefile):
        logger.warning(f'{savefile} doesn\'t exist. Creating with defaults')
        read_lookup_table(lut_postfix=lut_postfix, co_range=top, n2_range=bottom)

    with np.load(savefile, allow_pickle=True) as npz:
        lut = npz['lut'].item()
        return lut(ratio, sza)


def save_interpolated_lut(lut, lut_postfix, top=None, bottom=None):
    """
    Given a lookup table object and name, save results to numpy file
    :param lut: LUT object
    :param lut_postfix: LUT name
    :param top: Specific wavelength range to integrate for CO source [Default: 1555-1570]
    :param bottom: Specific wavelength range to integrate for N2 source [Default: 1480-1500]
    """
    if bottom is None:
        bottom = [1480, 1500]
    if top is None:
        top = [1555, 1570]
    lut_extension = lut_postfix.replace('/', '_').replace('\\', '_')
    rangestr = f'{top[0]}-{top[1]}_{bottom[0]}-{bottom[1]}'
    lut_filename = f'{get_conf_val("combined_data_path")}lut_{lut_extension}_{rangestr}.npz'
    logger.info(f'Saving LUT to {lut_filename}')
    np.savez(lut_filename, lut=lut)

def plot_co_optical_thickness(auric_base=get_conf_val('auric_base_path'), data_postfix='data', lut_postfix='LUT'):
    """
    Function for plotting optical thickness of CO by way of multiple LUT runs
    :param auric_base: AURIC installation path
    :param data_postfix: Data subpath
    :param lut_postfix: LUT name
    :return:
    """
    glob_string = os.path.join(auric_base, 'run', lut_postfix, '*_sza_30_*')
    folders = sorted(glob.glob(glob_string))
    folders = [i for i in folders if float(re.search(r'co_.*_sza_30_(\d+)', i)[1]) <= 600 ]
    n_runs = len(folders)

    logger.info(f'Reading LUT at base {auric_base}run{os.sep}{lut_postfix} with {n_runs} runs')

    fig, axs = plt.subplots(1, 1, figsize=(7, 7))
    oldspect = None
    for irun, folder in enumerate(folders):
        result = re.search(r'co_.*_sza_30_(\d+)', folder)
        refalt = float(result[1])

        cofile = os.path.join(folder, 'co_4pg.syn')
        viewfile = os.path.join(folder, 'view.inp')
        [zobs, _, _] = readview(viewfile)

        [zobs, res, nlam, lam, nlook, look, tanalt, spect] = readsyn(cofile, radius=1188.0, zobs=zobs)
        ialt = np.argmin(np.abs(tanalt - 1000))

        if oldspect is None:
            oldspect = spect
        else:

            print(f'{zobs-100}:{zobs} - {np.abs(np.nanmax(oldspect) - np.nanmax(spect))/np.nanmax(spect):8.4f}')
            oldspect = spect

        if irun==0:
            base_spect = spect[:, ialt]

        w = np.argmin(np.abs(lam - 1435))
        plot_spect = spect[:, ialt] / spect[w, ialt] * base_spect[w]
        plt.plot(lam, plot_spect, label=f'{refalt:4.0f} km')

    plt.xlim([1375, 1550])
    plt.ylim([0, 0.7])
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/4PG_norm_changes.png', dpi=120)
    plt.show()




def read_lookup_table(auric_base=get_conf_val('auric_base_path'), data_postfix='data', lut_postfix='LUT', co_range = [1555, 1570], n2_range = [1480, 1500], plot=False):
    # This should rely on base auric calls in a loop and build resulting arrays for desired values
    # Int_top and int_bottom are column integrated values
    # disk_top and disk_bottom are purely spectral integrations for the disk observation (look angle 180)

    glob_string = os.path.join(auric_base, 'run', lut_postfix, '*')
    folders = glob.glob(glob_string)
    n_runs = len(folders)
    ratios = np.zeros(n_runs)
    szas = np.zeros(n_runs)
    n2_scales = np.zeros(n_runs)
    int_top = np.zeros(n_runs)
    int_bottom = np.zeros(n_runs)
    disk_top = np.zeros(n_runs)
    disk_bottom = np.zeros(n_runs)
    int_total = np.zeros(n_runs)
    folder_strings = ['' for i in range(n_runs)]

    logger.info(f'Reading LUT at base {auric_base}run{os.sep}{lut_postfix} with {n_runs} runs')

    for irun, folder in enumerate(folders):
        if 'n2' in folder:
            result = re.search(r'co_(\d+)_(\d+)_n2_(\d+)_(\d+)_sza_(\d+)', folder)
            coscale = float(f'{result[1]}.{result[2]}')
            n2_scale = float(f'{result[3]}.{result[4]}')
            sza = float(result[5])
        else:
            result = re.search(r'co_(\d+)_(\d+)_sza_(\d+)', folder)
            coscale = float(f'{result[1]}.{result[2]}')
            sza = float(result[3])
            n2_scale = 1

        refalt = 575 # Value used pre 03/20/25. Lowering slightly increases SZA dependence
        # refalt = 300
        atmfile = os.path.join(folder, 'atmos.dat')
        mergefile = os.path.join(folder, 'merge.syn')
        viewfile = os.path.join(folder, 'view.inp')
        [zobs, _, _] = readview(viewfile)
        (alt, N2den) = get_species_number_density(atmfile, 'N2')
        (alt, COden) = get_species_number_density(atmfile, 'CO')
        (alt, Tden) = get_species_number_density(atmfile, 'Total')

        refind = np.argmin(np.abs(np.flip(alt)-refalt))
        N2vcolden = np.abs(scipy.integrate.trapezoid(np.flip(N2den)[refind:], x=np.flip(alt)[refind:]))
        COvcolden = scipy.integrate.trapezoid(np.flip(COden)[refind:], x=np.flip(alt)[refind:])
        Tvcolden = np.abs(scipy.integrate.trapezoid(np.flip(Tden)[refind:], x=np.flip(alt)[refind:]))

        CON2ratio = COvcolden/N2vcolden

        # Get CO/LBH intensity ratio

        [zobs, res, nlam, lam, nlook, look, tanalt, mergespect] = readsyn(mergefile, radius=1188.0, zobs=zobs)


        wt = np.where((lam > co_range[0]) & (lam < co_range[1]))[0]
        wb = np.where((lam > n2_range[0]) & (lam < n2_range[1]))[0]
        int_current_top = np.zeros(len(tanalt))
        int_current_bottom = np.zeros(len(tanalt))
        int_current_total = np.zeros(len(tanalt))
        for ialt, _ in enumerate(tanalt):
            int_current_top[ialt] = np.trapezoid(mergespect[wt, ialt], lam[wt])#/np.trapezoid(sp.signal.savgol_filter(currad, 5, 1)[wt+len(wt)] , curwave[wt+len(wt)])
            int_current_bottom[ialt] = np.trapezoid(mergespect[wb, ialt], lam[wb])
            int_current_total[ialt] = np.trapezoid(mergespect[: , ialt], lam)

        gfac_top = get_gfactor(folder, species='CO')
        gfac_bottom = get_gfactor(folder, species='N2')

        refind = np.argmin(np.abs(np.flip(tanalt) - refalt))
        int_top[irun] = np.trapezoid(np.flip(int_current_top)[refind:], np.flip(tanalt)[refind:])
        int_bottom[irun] = np.trapezoid(np.flip(int_current_bottom)[refind:], np.flip(tanalt)[refind:])
        int_total[irun] = np.trapezoid(np.flip(int_current_total)[refind:], np.flip(tanalt)[refind:])
        folder_strings[irun] = folder

        if look[-1] != 180.0:
            logger.warning('lowest observation angle not 180 degrees. Disk values may not correspond to disk observation')
        disk_top[irun] = int_current_top[-1]
        disk_bottom[irun] = int_current_bottom[-1]


        if int_bottom[irun] == 0:
            ignore = 1
            raise ValueError('Bottom integration range has zero value, cannot divide')
            # print(folder)


        ratios[irun] = CON2ratio
        if CON2ratio > 50:
            ignore=1
        szas[irun] = sza
        n2_scales[irun] = n2_scale
        test=1
        # integrate densities down to 575 km

    logger.info('Constructing interpolator from LUT data')
    # int_bottom[np.where(int_bottom == 0)] = np.nan
    if len(np.where(int_bottom == 0)[0]) > 0:
        ignore = 1
    wfinite = np.where((int_bottom > 0) & (int_top > 0))
    lut = LinearNDInterpolator(list(zip(int_top[wfinite] / (int_bottom[wfinite]), szas[wfinite])), ratios[wfinite])

    save_interpolated_lut(lut, lut_postfix, top=co_range, bottom=n2_range)
    if plot:
        plot_lut(int_top, int_bottom, ratios, szas, n2_scales=n2_scales)

    return lut, int_top, int_bottom, int_total, ratios, szas, folders, disk_top, disk_bottom



def plot_lut(int_top, int_bottom, ratios, szas, n2_scales=None):
    """
    Plot a given lookup table when provided with irradiance and density ratios
    :param int_top: Intensities of CO
    :param int_bottom: Intensities of N2
    :param ratios: Density ratios
    :param szas: Solar zenith angles
    :param n2_scales: N2 density scale factors for visualizing variance (optional)
    """

    plt.set_cmap('viridis')
    # plt.scatter(int_top/int_bottom, ratios, c=szas)

    x=int_top/int_bottom
    y=ratios
    usza = np.unique(szas)

    import matplotlib
    norm = matplotlib.colors.Normalize(vmin=usza[0], vmax=usza[-1], clip=True)
    mapper = matplotlib.cm.ScalarMappable(norm=norm, cmap=matplotlib.cm.viridis)

    # Draw lines connecting the points, with colors matching the scatter plot
    for sz in usza:
        if n2_scales is not None:
            wi = np.where((szas == sz) & (n2_scales == 1))[0]
            wei = np.where((szas == sz) & (n2_scales != 1))[0]
        else:
            wi = np.where(szas == sz)[0]
        si = x[wi].argsort()


        if n2_scales is not None:
            # Group variance points by their y-values to match with main points
            x_errors = []
            for i in wi[si]:
                # Find corresponding variance points (same y-value)
                matching_var = wei[np.abs(y[wei] - y[i]) < 1e-10]
                if len(matching_var) > 0:
                    x_var = np.var(x[matching_var])
                    x_errors.append(np.sqrt(x_var))
                else:
                    x_errors.append(0)

            plt.errorbar(x[wi[si]], y[wi[si]], xerr=x_errors, fmt='-o',
                         color=mapper.to_rgba(szas[wi[si[0]]]),
                         label=f'SZA {int(szas[wi[si[0]]])}')
        else:
            plt.plot(x[wi[si]], y[wi[si]], '-o', color=mapper.to_rgba(szas[wi[si[0]]]), label=f'SZA {int(szas[wi[si[0]]])}')
    plt.legend()
    plt.xlim([0.1, 10])
    plt.xscale('log')
    plt.yscale('log')
    plt.xlabel('Intensity Ratio')
    plt.ylabel('$\Sigma$CO/N2')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_int_sza.png', dpi=120)
    plt.show()



    plt.plot(int_top, ratios, 'o', color='blue', label='CO')
    plt.plot(int_bottom, ratios, 'o', color='orange', label='N2')
    plt.xscale('log')
    plt.yscale('log')
    plt.ylim([1e-5, 1])
    plt.legend()
    plt.xlabel('Intensity (R)')
    plt.ylabel('$\Sigma$CO/N2')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_int_species.png', dpi=120)
    plt.show()

    plt.hist(ratios, bins=20)
    plt.ylabel('Count')
    plt.xlabel('$\Sigma$CO/N2')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_hist.png', dpi=120)
    plt.show()





    data_2d = (int_top/int_bottom, szas)
    data_grid = (np.arange(0, 1, 0.01), np.arange(30, 80, 0.1))
    lut = LinearNDInterpolator(list(zip(int_top/int_bottom, szas)), ratios)
    interp_x = np.linspace(0.1, 6, 100)
    interp_y = np.linspace(0, 90, 100)
    X, Y = np.meshgrid(interp_x, interp_y)
    lut_image = lut(X, Y)
    plt.imshow(lut_image, extent=[np.min(interp_x), np.max(interp_x), np.min(interp_y), np.max(interp_y)], aspect='auto')
    plt.colorbar(label='$\Sigma$CO/N$_2$')
    # plt.xscale('log')
    plt.xlabel('Intensity Ratio')
    plt.ylabel('Solar Zenith Angle')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_image.png', dpi=120)
    plt.show()


def comp_lut(lut1_postfix='run/LUT/', lut2_postfix='run/LUT_provided/'):
    """
    Plot a comparison of two lookup tables
    :param lut1_postfix: Name/path of first lookup table
    :param lut2_postfix: Name/path of second lookup table
    """
    lut, int_top, int_bottom, int_total, ratios, szas, _, _, _ = read_lookup_table(lut_postfix=lut1_postfix)
    lut2, int_top2, int_bottom2, int_total2, ratios2, szas2, _, _, _ = read_lookup_table(lut_postfix=lut2_postfix)



    interp_x = np.linspace(0, 1, 100)
    interp_y = np.linspace(30, 80, 100)
    X, Y = np.meshgrid(interp_x, interp_y)
    lut_image = lut(X, Y)
    lut2_image = lut2(X, Y)

    fig, axs = plt.subplots(2,2)
    axs = axs.ravel()
    axs[0].imshow((lut2_image-lut_image)/lut_image, extent=[np.min(interp_x), np.max(interp_x), np.min(interp_y), np.max(interp_y)],
               aspect='auto')
    # plt.colorbar(label='%|lut2-lut1|', ax=axs[0])
    axs[1].hist((int_top2 - int_top) / int_top)
    # plt.colorbar(label='%|CO-CO|', ax=axs[1])

    axs[2].hist((int_bottom2 - int_bottom) / int_bottom)
    # plt.colorbar(label='%|N-N|', ax=axs[2])

    axs[3].hist((int_total2 - int_total) / int_total)
    # plt.colorbar(label='%|total-total|', ax=axs[3])

    # plt.xscale('log')
    axs[0].set_xlabel('Intensity Ratio')
    axs[0].set_ylabel('Solar Zenith Angle')
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_comp.png', dpi=120)
    plt.show()


def get_gfactor(folder, species):
    """
    Calculate g-factor of given species from an AURIC run (see Barth 65 or Conway 81 papers)
    :param folder: path to AURIC run
    :param species: Species to calculate g-factor for
    :return: g-factor
    """
    lam, mergespect, alt, denprofile, ver, gloalt, glo = get_disk_spectra(folder, species=species)

    from alice_auric import get_tau, calc_int_prof
    rundir = os.path.normpath(os.path.join(get_conf_val("auric_base_path"), 'run','LUT_test_steffl_newdata', 'co_1_0_sza_30'))
    datadir = os.path.join(get_conf_val("auric_base_path"), 'data_new4pg_with_hydrocarbons')
    intfile = os.path.join(rundir, 'dayglo.int')

    species_map = {'CO':'CO+e 4PG', 'N2':'N2+e LBH'}

    [alt_profile, wave_profile, synspect, ver, co_tau] = get_tau(f'[{species}]', species_map[species], f'{species.lower()}_ion.sig', normfile='co_4pg.syn')
    co_int_profile = calc_int_prof(ver, wave_profile, synspect, co_tau, alt_profile)

    intalts, ints, intlabels, _ = readstd(intfile)

    CO4PGint = (ints[:, np.where(np.array(intlabels) == species_map[species])[0]]).flatten()

    COcolden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])

    # CO4PGint_interp = np.interp(alt_profile, intalts, CO4PGint)
    colden_interp = np.interp(-gloalt, -alt_profile, COcolden)
    gfac = CO4PGint / colden_interp

    return gfac


def get_disk_spectra(folder, species='CO'):
    """
    Get nadir-viewing spectrum from an AURIC run, along with dayglow profile of given spcies
    :param folder: AURIC run path
    :param species: Species for glow profile
    :return: wavelength, nadir spectrum, altitude profile, density profile, volume emission rates, tangent altitudes, glow profile
    """
    atmfile = os.path.join(folder, 'atmos.dat')
    mergefile = os.path.join(folder, 'merge.syn')
    viewfile = os.path.join(folder, 'view.inp')
    dayglofile = os.path.join(folder, 'dayglo.int')
    if not os.path.exists(dayglofile):
        dayglofile = os.path.join(folder, 'twilight.int')
    [zobs, _, _] = readview(viewfile)
    [zobs, res, nlam, lam, nlook, look, tanalt, mergespect] = readsyn(mergefile, radius=1188.0, zobs=zobs)
    [gloalt, gloprofiles, glonames, _] = readstd(dayglofile)

    (alt, denprofile) = get_species_number_density(atmfile, species)

    [alts, vers, labels, _] = readstd(os.path.join(folder, 'e_impact.ver'))
    if species == 'CO':
        vername = 'CO+e 4PG'
    elif species == 'N2':
        vername = 'N2+e LBH'
    elif species == 'CH4':
        vername = 'CH4+e 1216 A'
    ver = (vers[:, np.where(np.array(labels) == vername)[0]]).flatten()
    glo = gloprofiles[:, glonames.index(vername)]

    # Just use disk spectra
    if mergespect.ndim == 2:
        mergespect = mergespect[:, -1]

    return lam, mergespect, alt, denprofile, ver, tanalt, glo

def comp_lut_atmospheres():
    """
    Compare specific a-priori atmospheres visually
    """

    auric_base = get_conf_val('auric_base_path')

    # Can add as many base profiles and solar zenith angles as desired, if LUT runs exist for them
    bases = ['krasn','steffl']
    sza_values = [30, 60, 90]
    species_list = ['CO', 'N2', 'CH4']

    data = {base: {sza: {species: None for species in species_list} for sza in sza_values} for base in bases}

    for base in bases:
        for sza in sza_values:
            folder = os.path.normpath(auric_base + f'/run//LUT_test_{base}_newdata/' + f'co_1_0_sza_{sza}')
            for species in species_list:
                lam, mergespect, alt, denprofile, ver, gloalt, glo = get_disk_spectra(folder, species=species)

                molemass_file = os.path.join(get_conf_val("auric_base_path"), 'data', 'molemass.dat')
                atmfile = os.path.join(folder, 'atmos.dat')
                mixing_ratios = get_mixing_ratios(atmfile, molemass_file)

                data[base][sza][species] = (lam, mergespect, alt, denprofile, ver, gloalt, glo, mixing_ratios[species])
            data[base][sza]['Total'] = (lam, mergespect, alt, denprofile, ver, gloalt, glo, mixing_ratios['Total'])

    fig, axs = plt.subplots(6, 3, figsize=(14, 14))

    line_styles = ['-', '--', '-.', ':','-','--']
    markers = ['o', 's', '^', 'd','2','x']
    markeverys = [5, 5, 9, 11, 13, 15]
    # Plot 1: CO density profiles
    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 0].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 0].set_title('CO Density Profiles')
    axs[0, 0].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 0].set_ylabel('Altitude (km)')
    axs[0, 0].set_xscale('log')
    axs[0, 0].legend()

    # Plot 2: N2 density profiles
    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['N2']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 1].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 1].set_title('N$_2$ Density Profiles')
    axs[0, 1].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 1].set_ylabel('Altitude (km)')
    axs[0, 1].set_xscale('log')
    axs[0, 1].legend()

    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 2].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 2].set_title('CH$_4$ Density Profiles')
    axs[0, 2].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 2].set_ylabel('Altitude (km)')
    axs[0, 2].set_xscale('log')
    axs[0, 2].legend()

    # VERs
    for i, sza in enumerate(sza_values):
        _, _, alt, _, ver, gloalt, glo, _ = data['steffl'][sza]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 0].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[1, 0].set_title('CO VER (atmos=Steffl)')
    axs[1, 0].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[1, 0].set_ylabel('Altitude (km)')
    axs[1, 0].set_xscale('log')
    axs[1, 0].set_ylim([300, 1600])
    axs[1, 0].set_xlim([1e-6, 2e-1])
    axs[1, 0].legend()

    for i, sza in enumerate(sza_values):
        _, _, alt, _, ver, gloalt, glo, _ = data['steffl'][sza]['N2']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 1].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[1, 1].set_title('N$_2$ VER (atmos=Steffl)')
    axs[1, 1].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[1, 1].set_ylabel('Altitude (km)')
    axs[1, 1].set_xscale('log')
    axs[1, 1].set_ylim([300, 1600])
    axs[1, 1].set_xlim([1e-6, 2e-1])
    axs[1, 1].legend()

    for i, sza in enumerate(sza_values):
        _, _, alt, _, ver, gloalt, glo, _ = data['steffl'][sza]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 2].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[1, 2].set_title('CH$_4$ VER (atmos=Steffl)')
    axs[1, 2].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[1, 2].set_ylabel('Altitude (km)')
    axs[1, 2].set_xscale('log')
    axs[1, 2].set_ylim([300, 1600])
    axs[1, 2].set_xlim([1e-6, 2e-1])
    axs[1, 2].legend()
    
    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[2, 0].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[2, 0].set_title('CO VER (sza=30)')
    axs[2, 0].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[2, 0].set_ylabel('Altitude (km)')
    axs[2, 0].set_xscale('log')
    axs[2, 0].set_ylim([300, 1600])
    axs[2, 0].set_xlim([1e-8, 1e-0])
    axs[2, 0].legend()

    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['N2']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[2, 1].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[2, 1].set_title('N$_2$ VER (sza=30)')
    axs[2, 1].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[2, 1].set_ylabel('Altitude (km)')
    axs[2, 1].set_xscale('log')
    axs[2, 1].set_ylim([300, 2000])
    axs[2, 1].set_xlim([1e-6, 1e-0])
    axs[2, 1].legend()


    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[2, 2].plot(ver, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[2, 2].set_title('CH$_4$ VER (SZA=30)')
    axs[2, 2].set_xlabel('Volume Emission Rate (cm$^{-3}$ s$^{-1}$)')
    axs[2, 2].set_ylabel('Altitude (km)')
    axs[2, 2].set_xscale('log')
    axs[2, 2].set_ylim([300, 1600])
    axs[2, 2].set_xlim([1e-7, 1e-3])
    axs[2, 2].legend()
    
    
    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[3, 0].plot(glo, gloalt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[3, 0].set_title('CO CER (sza=30)')
    axs[3, 0].set_xlabel('Column Emission Rate (R)')
    axs[3, 0].set_ylabel('Altitude (km)')
    axs[3, 0].set_xscale('log')
    axs[3, 0].set_ylim([300, 1600])
    # axs[3, 0].set_xlim([1e-8, 1e-0])
    axs[3, 0].legend()
    
    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['N2']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[3, 1].plot(glo, gloalt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[3, 1].set_title('N$_2$ CER (sza=30)')
    axs[3, 1].set_xlabel('Column Emission Rate (R)')
    axs[3, 1].set_ylabel('Altitude (km)')
    axs[3, 1].set_xscale('log')
    axs[3, 1].set_ylim([300, 1600])
    # axs[3, 1].set_xlim([1e-8, 1e-0])
    axs[3, 1].legend()
    
    for i, base in enumerate(bases):
        _, _, alt, _, ver, gloalt, glo, _ = data[base][30]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[3, 2].plot(glo, gloalt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[3, 2].set_title('CH$_4$ CER (sza=30)')
    axs[3, 2].set_xlabel('Column Emission Rate (R)')
    axs[3, 2].set_ylabel('Altitude (km)')
    axs[3, 2].set_xscale('log')
    axs[3, 2].set_ylim([300, 1600])
    # axs[3, 2].set_xlim([1e-8, 1e-0])
    axs[3, 2].legend()



    for i, base in enumerate(bases):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[4, 0].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[4, 0].set_title('CO CER/N2 (sza=30)')
    axs[4, 0].set_xlabel('Column Emission Rate (R)')
    axs[4, 0].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[4, 0].set_xscale('log')
    axs[4, 0].set_yscale('log')
    axs[4, 0].set_ylim(axs[4,0].get_ylim()[::-1])
    # axs[4, 0].set_ylim([400, 1600])
    # axs[3, 0].set_xlim([1e-8, 1e-0])
    axs[4, 0].legend()

    tick_positions = axs[4, 0].get_yticks()
    altitude_labels = []
    for tick in tick_positions:
        index = np.argmin(np.abs(N2colden - tick))
        altitude_labels.append(alt[index])
    ax2 = axs[4, 0].twinx()
    ax2.set_yscale('log')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_yticks(tick_positions)
    ax2.set_ylim(axs[4, 0].get_ylim())
    ax2.set_yticklabels([f'{a:.2f}' for a in altitude_labels])

    for i, base in enumerate(bases):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[4, 1].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[4, 1].set_title('N$_2$ CER/N2 (sza=30)')
    axs[4, 1].set_xlabel('Column Emission Rate (R)')
    axs[4, 1].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[4, 1].set_xscale('log')
    axs[4, 1].set_yscale('log')
    axs[4, 1].set_ylim(axs[4, 1].get_ylim()[::-1])
    # axs[4, 1].set_ylim([400, 1600])
    # axs[3, 1].set_xlim([1e-8, 1e-0])
    axs[4, 1].legend()

    for i, base in enumerate(bases):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[4, 2].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[4, 2].set_title('CH$_4$ CER/N2 (sza=30)')
    axs[4, 2].set_xlabel('Column Emission Rate (R)')
    axs[4, 2].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[4, 2].set_xscale('log')
    axs[4, 2].set_yscale('log')
    axs[4, 2].set_ylim(axs[4, 2].get_ylim()[::-1])
    # axs[4, 2].set_ylim([400, 1600])
    # axs[3, 2].set_xlim([1e-8, 1e-0])
    axs[4, 2].legend()
    
    
    base = 'steffl'
    for i, sza in enumerate(sza_values):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[5, 0].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[5, 0].set_title('CO CER/N2 (atmos=Steffl)')
    axs[5, 0].set_xlabel('Column Emission Rate (R)')
    axs[5, 0].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[5, 0].set_xscale('log')
    axs[5, 0].set_yscale('log')
    axs[5, 0].set_ylim(axs[5,0].get_ylim()[::-1])
    # axs[5, 0].set_ylim([500, 1600])
    # axs[3, 0].set_xlim([1e-8, 1e-0])
    axs[5, 0].legend()

    tick_positions = axs[5, 0].get_yticks()
    altitude_labels = []
    for tick in tick_positions:
        index = np.argmin(np.abs(N2colden - tick))
        altitude_labels.append(alt[index])
    ax2 = axs[5, 0].twinx()
    ax2.set_yscale('log')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_yticks(tick_positions)
    ax2.set_ylim(axs[5, 0].get_ylim())
    ax2.set_yticklabels([f'{a:.2f}' for a in altitude_labels])

    for i, sza in enumerate(sza_values):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[5, 1].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[5, 1].set_title('N$_2$ CER/N2 (atmos=Steffl)')
    axs[5, 1].set_xlabel('Column Emission Rate (R)')
    axs[5, 1].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[5, 1].set_xscale('log')
    axs[5, 1].set_yscale('log')
    axs[5, 1].set_ylim(axs[5, 1].get_ylim()[::-1])
    # axs[5, 1].set_ylim([500, 1600])
    # axs[3, 1].set_xlim([1e-8, 1e-0])
    axs[5, 1].legend()

    for i, sza in enumerate(sza_values):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_interpolated[np.where(alt>np.nanmax(gloalt))] = np.nan
        axs[5, 2].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[5, 2].set_title('CH$_4$ CER/N2 (atmos=Steffl)')
    axs[5, 2].set_xlabel('Column Emission Rate (R)')
    axs[5, 2].set_ylabel('N$_2$ Column Density (cm^-2)')
    axs[5, 2].set_xscale('log')
    axs[5, 2].set_yscale('log')
    axs[5, 2].set_ylim(axs[5, 2].get_ylim()[::-1])
    # axs[5, 2].set_ylim([500, 1600])
    # axs[3, 2].set_xlim([1e-8, 1e-0])
    axs[5, 2].legend()
    
    

    folder_base = auric_base + f'/run//LUT_test_steffl_newdata/' + f'co_1_0_sza_30'
    lam, mergespect, alt, denprofile, ver, gloalt, glo = get_disk_spectra(folder_base, species='N2')
    oscillator = 1
    albedo = 1
    # expected_den = get_g_factor(folder_base, lam, oscillator, albedo, species=None, intensity=None)


    plt.tight_layout()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_comp_spec.png', dpi=150)
    plt.show()


    ###############
    # Smaller plot with just densities, and mixing ratios

    fig, axs = plt.subplots(2, 3, figsize=(14, 8))

    line_styles = ['-', '--', '-.', ':','-','--']
    markers = ['o', 's', '^', 'd','2','x']
    markeverys = [5, 5, 9, 11, 13, 15]
    # Plot 1: CO density profiles
    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 0].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 0].set_title('CO Density Profiles')
    axs[0, 0].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 0].set_ylabel('Altitude (km)')
    axs[0, 0].set_xscale('log')
    axs[0, 0].legend()

    # Plot 2: N2 density profiles
    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['N2']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 1].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 1].set_title('N$_2$ Density Profiles')
    axs[0, 1].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 1].set_ylabel('Altitude (km)')
    axs[0, 1].set_xscale('log')
    axs[0, 1].legend()

    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, _ = data[base][30]['CH4']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[0, 2].plot(denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[0, 2].set_title('CH$_4$ Density Profiles')
    axs[0, 2].set_xlabel('Density (cm$^{-3}$)')
    axs[0, 2].set_ylabel('Altitude (km)')
    axs[0, 2].set_xscale('log')
    axs[0, 2].legend()


    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, mixing_ratio = data[base][30]['CO']
        Tden = data[base][30]['Total'][7]
        Tvcolden = np.abs(scipy.integrate.cumulative_trapezoid(Tden, x=alt, initial=0)) + Tden[0]
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 0].plot(mixing_ratio, Tvcolden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[1, 0].set_title('CO Mixing Ratio')
    axs[1, 0].set_xlabel('Mixing Ratio')
    axs[1, 0].set_ylabel('Column Density (cm$^{-2}$)')
    axs[1, 0].set_xscale('log')
    axs[1, 0].set_yscale('log')
    axs[1, 0].invert_yaxis()
    axs[1, 0].legend()

    # Plot 2: N2 density profiles
    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, mixing_ratio = data[base][30]['N2']
        Tden = data[base][30]['Total'][7]
        Tvcolden = np.abs(scipy.integrate.cumulative_trapezoid(Tden, x=alt, initial=0)) + Tden[0]
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 1].plot(mixing_ratio, Tvcolden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[1, 1].set_title('N$_2$ Mixing Ratio')
    axs[1, 1].set_xlabel('Mixing Ratio')
    axs[1, 1].set_ylabel('Column Density (cm$^{-2}$)')
    axs[1, 1].set_xscale('log')
    axs[1, 1].set_yscale('log')
    axs[1, 1].invert_yaxis()
    axs[1, 1].legend()

    for i, base in enumerate(bases):
        _, _, alt, denprofile, _, gloalt, glo, mixing_ratio = data[base][30]['CH4']
        Tden = data[base][30]['Total'][7]
        Tvcolden = np.abs(scipy.integrate.cumulative_trapezoid(Tden, x=alt, initial=0)) + Tden[0]
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        axs[1, 2].plot(mixing_ratio, Tvcolden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
    axs[1, 2].set_title('CH$_4$ Mixing Ratio')
    axs[1, 2].set_xlabel('Mixing Ratio')
    axs[1, 2].set_ylabel('Column Density (cm$^{-2}$)')
    axs[1, 2].set_xscale('log')
    axs[1, 2].set_yscale('log')
    axs[1, 2].invert_yaxis()
    axs[1, 2].legend()

    plt.tight_layout()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_comp_spec_paper.png', dpi=150)
    plt.show()
    
    
    #--------------------------------
    # Secondary plot
    #

    fig, axs = plt.subplots(1, 3, figsize=(10, 8))
    for i, base in enumerate(bases):
        _, _, alt, denprofile, ver, gloaltn2, glon2, _ = data[base][30]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][30]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolatedn2 = np.interp(alt[::-1], gloaltn2[::-1], glon2[::-1])[::-1]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_ratio = glo_interpolated/glo_interpolatedn2
        axs[0].plot(glo_ratio, N2colden, linestyle=style, marker=marker, markevery=markeverys[i],
                       label=f'{base}')
    axs[0].set_title('CO/N2 CER (sza=30)')
    axs[0].set_xlabel('Column Emission Rate Ratio (R)')
    axs[0].set_ylabel('N$_2$ Column Density (cm$^-2$)')
    axs[0].set_xscale('log')
    axs[0].set_yscale('log')
    axs[0].set_ylim(axs[0].get_ylim()[::-1])
    # axs[0, 0].set_ylim([400, 1600])
    # axs[3, 0].set_xlim([1e-8, 1e-0])
    axs[0].legend()

    tick_positions = axs[0].get_yticks()
    altitude_labels = []
    for tick in tick_positions:
        index = np.argmin(np.abs(N2colden - tick))
        altitude_labels.append(alt[index])
    ax2 = axs[0].twinx()
    ax2.set_yscale('log')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_yticks(tick_positions)
    ax2.set_ylim(axs[0].get_ylim())
    ax2.set_yticklabels([f'{a:.2f}' for a in altitude_labels])

    for i, sza in enumerate(sza_values):
        _, _, alt, denprofile, ver, gloaltn2, glon2, _ = data['steffl'][sza]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        _, _, alt, denprofile, ver, gloalt, glo, _ = data['steffl'][sza]['CO']
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolatedn2 = np.interp(alt[::-1], gloaltn2[::-1], glon2[::-1])[::-1]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        glo_ratio = glo_interpolated/glo_interpolatedn2
        axs[1].plot(glo_ratio, N2colden, linestyle=style, marker=marker, markevery=markeverys[i],
                       label=f'SZA {sza}')
    axs[1].set_title('CO/N$_2$ CER (atmos=steffl)')
    axs[1].set_xlabel('Column Emission Rate Ratio (R)')
    axs[1].set_ylabel('N$_2$ Column Density (cm$^-2$)')
    axs[1].set_xscale('log')
    axs[1].set_yscale('log')
    axs[1].set_ylim(axs[1].get_ylim()[::-1])
    # axs[0, 1].set_ylim([400, 1600])
    # axs[3, 1].set_xlim([1e-8, 1e-0])
    axs[1].legend()
    tick_positions = axs[1].get_yticks()
    altitude_labels = []
    for tick in tick_positions:
        index = np.argmin(np.abs(N2colden - tick))
        altitude_labels.append(alt[index])
    ax2 = axs[1].twinx()
    ax2.set_yscale('log')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_yticks(tick_positions)
    ax2.set_ylim(axs[1].get_ylim())
    ax2.set_yticklabels([f'{a:.2f}' for a in altitude_labels])

    for i, sza in enumerate(sza_values):
        _, _, alt, denprofile, ver, gloalt, glo, _ = data[base][sza]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(denprofile, x=alt, initial=0)+denprofile[0])
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]
        glo_interpolated = np.interp(alt[::-1], gloalt[::-1], glo[::-1])[::-1]
        axs[2].plot(glo_interpolated, N2colden, linestyle=style, marker=marker, markevery=markeverys[i], label=f'SZA {sza}')
    axs[2].set_title('N$_2$ CER (atmos=Steffl)')
    axs[2].set_xlabel('Column Emission Rate (R)')
    axs[2].set_ylabel('N$_2$ Column Density (cm$^-2$)')
    axs[2].set_xscale('log')
    axs[2].set_yscale('log')
    axs[2].set_ylim(axs[2].get_ylim()[::-1])
    axs[2].legend()
    tick_positions = axs[2].get_yticks()
    altitude_labels = []
    for tick in tick_positions:
        index = np.argmin(np.abs(N2colden - tick))
        altitude_labels.append(alt[index])
    ax2 = axs[2].twinx()
    ax2.set_yscale('log')
    ax2.set_ylabel('Altitude (km)')
    ax2.set_yticks(tick_positions)
    ax2.set_ylim(axs[2].get_ylim())
    ax2.set_yticklabels([f'{a:.2f}' for a in altitude_labels])


    plt.tight_layout()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_comp_spec_emiss.png', dpi=180)
    plt.show()



    # --------------------------------
    # Tertiary plot
    #

    fig, axs = plt.subplots(1, 3, figsize=(10, 8))
    for i, base in enumerate(bases):
        _, _, alt, n2denprofile, ver, gloaltn2, glon2, _ = data[base][30]['N2']
        N2colden = np.abs(scipy.integrate.cumulative_trapezoid(n2denprofile, x=alt, initial=0)+n2denprofile[0])
        _, _, alt, codenprofile, ver, gloalt, glo, _ = data[base][30]['CO']
        COcolden = np.abs(scipy.integrate.cumulative_trapezoid(codenprofile, x=alt, initial=0)+codenprofile[0])
        style = line_styles[i % len(line_styles)]
        marker = markers[i % len(markers)]

        axs[0].plot(codenprofile/n2denprofile, alt, linestyle=style, marker=marker, markevery=markeverys[i], label=f'{base}')
        axs[1].plot(COcolden / N2colden, alt, linestyle=style, marker=marker, markevery=markeverys[i],
                       label=f'{base}')

    axs[0].set_title('CO/N$_2$ den (sza=30)')
    axs[0].set_xlabel('Density Ratio')
    axs[0].set_ylabel('Altitude (km)')
    axs[0].set_xscale('log')
    # axs[0, 0].set_ylim([400, 1600])
    # axs[3, 0].set_xlim([1e-8, 1e-0])
    axs[0].legend()

    axs[1].set_title('CO/N$_2$ Column Density Ratio (sza=30)')
    axs[1].set_xlabel('Column Density Ratio')
    axs[1].set_ylabel('Altitude (km)')
    axs[1].set_xscale('log')
    # axs[0, 1].set_ylim([400, 1600])
    # axs[3, 1].set_xlim([1e-8, 1e-0])
    axs[1].legend()

    from alice_auric import get_tau, calc_int_prof
    rundir = os.path.normpath(os.path.join(get_conf_val("auric_base_path"), 'run','LUT_test_steffl_newdata', 'co_1_0_sza_30'))
    datadir = os.path.join(get_conf_val("auric_base_path"), 'data_new4pg_with_hydrocarbons')
    intfile = os.path.join(rundir, 'dayglo.int')
    [alt_profile, wave_profile, synspect, ver, lbh_tau] = get_tau('[N2]', 'N2+e 1493 A', 'n2_ion.sig', normfile='n2_lbh.syn', photovername='N2+(HP+H)+hv 1493 A')
    n2_int_profile = calc_int_prof(ver, wave_profile, synspect, lbh_tau, alt_profile)

    [co_alt_profile, wave_profile, synspect, ver, co_tau] = get_tau('[CO]', 'CO+e 4PG', 'co_ion.sig', normfile='co_4pg.syn')
    co_int_profile = calc_int_prof(ver, wave_profile, synspect, co_tau, co_alt_profile)

    intangs, ints, intlabels, _ = readstd(intfile)
    N2LBHint = (ints[:, np.where(np.array(intlabels) == 'N2+e LBH')[0]]).flatten()
    CO4PGint = (ints[:, np.where(np.array(intlabels) == 'CO+e 4PG')[0]]).flatten()
    N2LBHintT = np.abs(scipy.integrate.cumulative_trapezoid(n2_int_profile, x=alt_profile, initial=0)+n2_int_profile[0])
    CO4PGintT = np.abs(scipy.integrate.cumulative_trapezoid(co_int_profile, x=co_alt_profile, initial=0)+co_int_profile[0])

    N2cumulativeNorm = N2LBHintT/N2LBHintT[-1]
    COcumulativeNorm = CO4PGintT/CO4PGintT[-1]

    N2rollat = np.argmin(np.abs(N2cumulativeNorm-0.95))
    COrollat = np.argmin(np.abs(COcumulativeNorm - 0.95))

    axs[2].plot(N2cumulativeNorm , alt_profile, label=f'N$_2$ LBH: {alt_profile[N2rollat]:3.0f} km')
    axs[2].plot(COcumulativeNorm , co_alt_profile, label=f'CO 4PG: {alt_profile[COrollat]:3.0f} km')
    axs[2].plot(N2cumulativeNorm[N2rollat],alt_profile[N2rollat], marker='x', color='blue')
    axs[2].plot(COcumulativeNorm[COrollat], alt_profile[COrollat], marker='x', color='orange')
    axs[2].tick_params(axis='y', which='minor')
    axs[2].set_xlabel('Fraction of total intensity')
    axs[2].set_ylabel('Altitude (km)')
    axs[2].yaxis.set_minor_locator(ticker.AutoMinorLocator())
    axs[2].grid(axis='y', color='0.95', which='both')
    axs[2].legend()


    plt.tight_layout()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_comp_spec_three.png', dpi=180)
    plt.show()

    # GFactor plot
    [nalt, atmalt, nden, dennames, den, tn] = readatm(os.path.join(rundir, 'atmos.dat'))
    den_T = np.sum(den, axis=1)
    N2LBHint_interp = np.interp(-alt_profile, -gloalt, N2LBHint)
    CO4PGint_interp = np.interp(-alt_profile, -gloalt, CO4PGint)
    fig, axs = plt.subplots(figsize=(10, 8))
    plt.plot(CO4PGint_interp / COcolden, den_T, label='CO')
    plt.plot(N2LBHint_interp / N2colden, den_T, label='N2')
    plt.xscale('log')
    plt.yscale('log')
    plt.legend()
    plt.xlabel('G Factor')
    plt.ylabel('Total Number Density (cm$^{-3}$)')
    plt.tight_layout()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/LUT_gfac.png', dpi=180)
    plt.show()


def get_g_factor(base_folder, wavelength, oscillator, albedo, species=None, intensity=None):
    """
    Get g-factor (Barth 1966) for given wavelength and transition
    :param base_folder: Base of auric run to use
    :param wavelength: Specific wavelength to calculate g-factor at
    :param oscillator:  oscillator strength of line or multiplet
    :param albedo:  A_j / sum{A_j} for line where A is einstein transition probability
    :return: g-factor: # photons scattered per atom
    """
    constant = 8.829e-21 # cm^2 A
    solar_file = "X:\Work\ALICE\Observations\FISM_daily_2015001_v02_01.sav"
    solar_data = scipy.io.readsav(solar_file)
    solar_wavelength = solar_data.wavelength * 10. # nm to A
    solar_flux = solar_data.irradiance
    solar_flux_interp = np.interp(wavelength, solar_wavelength, solar_flux)


    g_factor = constant * solar_flux_interp * (wavelength ** 2) * oscillator * albedo

    if species is not None:
        atmos_file = os.path.join(base_folder, 'atmos.dat')
        alt, numden = get_species_number_density(atmos_file, species)

    calc_intensity = g_factor * numden

    # Reverse engineer column density
    if intensity is not None:
        reverse_den = intensity / g_factor
        return reverse_den

    return calc_intensity




if __name__ == '__main__':
    # For directly calling functions for testing. Can comment in or out as needed

    # build_lookup_table(run_postfix = 'run/provided', data_postfix='data', output_postfix = 'run/LUT_provided/')
    comp_lut_atmospheres()
    comp_lut(lut1_postfix='LUT_test_steffl_newdata', lut2_postfix='LUT_test_steffl_newdata_n2')
    plot_co_optical_thickness(lut_postfix='test_co_absorb_alt')
    read_lookup_table(lut_postfix='LUT_test_steffl_newdata_n2', plot=True)