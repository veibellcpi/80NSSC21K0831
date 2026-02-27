import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
import fortranformat as ff
import os

from pyauric import readstd, readionsig, interp_den_to_auric_atmos
from alice_config import get_conf_val


def print_source(printdens):
    lines = ff.FortranRecordWriter('(6E12.3)')
    out = lines.write(printdens)
    print(out)


def convertionsig(filename, correctfilename):
    [wantwaves, _] = readionsig(correctfilename)
    [waves, crosses] = readionsig(filename)

    newcrosses = np.zeros((len(wantwaves), len(crosses[0, :])))
    for iline in range(len(crosses[0, :])):
        solargrid = interpolate.interp1d(waves, crosses[:, iline], kind='linear', fill_value='extrapolate')
        newcrosses[:, iline] = solargrid(wantwaves)

    # fullprint(np.c_[wantwaves, newcrosses])

    lines = ff.FortranRecordWriter(f'({str(len(crosses[0, :])+2)}F9.3)')
    data = np.c_[wantwaves, newcrosses*1e18, newcrosses[:, 0]*1e18] # Added K state to end
    print(f'Conversion for file {filename}:')
    for iline in range(len(wantwaves)):
        out = lines.write(data[iline, :])
        print(out)


if __name__ == '__main__':
    misc_base = get_conf_val("misc_data_path")
    file_c2h2 = os.path.join(misc_base, 'c2h2.csv')
    file_c2h6 = os.path.join(misc_base, 'c2h6.csv')
    file_den = os.path.join(misc_base, 'ch4den.csv')

    c2h2_data = np.genfromtxt(file_c2h2, skip_header=1, delimiter=',')
    c2h6_data = np.genfromtxt(file_c2h6, skip_header=1, delimiter=',')
    ch4_denv = np.genfromtxt(file_den, skip_header=1, delimiter=',')

    atm_file = os.path.join(get_conf_val('auric_run_path'), 'inputs', 'atmos.steffl.dat')
    [alt, dens, labels, _] = readstd(atm_file)
    i = np.where(np.array(labels) == '[CH4]')[0]

    total_den = np.sum(dens, axis=1)
    ch4_alt = ch4_denv[:,1] - 1195.
    ch4_den = 10**ch4_denv[:, 0]

    # Data is presented as radius rather than altitude from surface, so subtract surface for altitude
    c2h2_alt = c2h2_data[:, 1] - 1195.
    c2h2_mix = c2h2_data[:, 0]
    c2h6_alt = c2h6_data[:, 1] - 1195.
    c2h6_mix = c2h6_data[:, 0]

    sorti = np.argsort(c2h6_alt)
    c2h6_alt = c2h6_alt[sorti]
    c2h6_mix = c2h6_mix[sorti]
    sorti = np.argsort(c2h2_alt)
    c2h2_alt = c2h2_alt[sorti]
    c2h2_mix = c2h2_mix[sorti]

    ch4_den_interp_fun = interpolate.interp1d(ch4_alt, ch4_den, kind='linear', fill_value='extrapolate')
    ch4_den_interp = ch4_den_interp_fun(alt)
    ch4_den_shouldbe = dens[:, i]
    ch4_den_interp = ch4_den_interp*ch4_den_shouldbe[0]/ch4_den_interp[0]

    ch4_mix = ch4_den_interp / total_den

    c2h2_den_interp = interpolate.interp1d(c2h2_alt, c2h2_mix, kind='linear', fill_value='extrapolate')
    c2h2_den = c2h2_den_interp(alt) * total_den

    c2h6_den_interp = interpolate.interp1d(c2h6_alt, c2h6_mix, kind='linear', fill_value='extrapolate')
    c2h6_den = c2h6_den_interp(alt) * total_den

    # c2h6_den_fullinterp = interpolate.interp1d(ch4_alt, c2h6_den, kind='cubic', fill_value='extrapolate')
    # c2h2_den_fullinterp = interpolate.interp1d(ch4_alt, c2h2_den, kind='cubic', fill_value='extrapolate')
    # c2h2_fullden = c2h2_den_fullinterp(alt)
    # c2h6_fullden = c2h6_den_fullinterp(alt)

    fig, ax = plt.subplots(dpi=100, figsize=(7, 4.5))
    # plt.plot(dens[:, i], alt, label='Steffl')
    # plt.plot(c2h2_fullden, alt, label='C2H2 Full')
    # plt.plot(c2h6_fullden, alt, label='C2H6 Full')
    plt.plot(ch4_den, ch4_alt, label='CH4')
    plt.plot(c2h2_den, alt, label='C2H2')
    plt.plot(c2h6_den, alt, label='C2H6')
    plt.xscale('log')
    plt.xlabel('Density (cm$^{-3}$)')
    plt.ylabel('Altitude (km)')
    plt.ylim([150,2250])
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/HydroDens.png', dpi=200)

    fig, ax = plt.subplots(dpi=100, figsize=(7, 4.5))
    # plt.plot(dens[:, i], alt, label='Steffl')
    # plt.plot(c2h2_fullden, alt, label='C2H2 Full')
    # plt.plot(c2h6_fullden, alt, label='C2H6 Full')
    plt.plot(ch4_mix, alt, label='CH4')
    plt.plot(c2h2_mix, c2h2_alt, label='C2H2')
    plt.plot(c2h6_mix, c2h6_alt, label='C2H6')
    plt.xscale('log')
    plt.xlabel('Mixing Ratio')
    plt.ylabel('Altitude (km)')
    plt.ylim([150, 2250])
    plt.legend()
    plt.savefig(f'{get_conf_val("plot_path")}Misc{os.sep}/HydroMix.png', dpi=200)

    print_source(c2h2_den)
    print('[C2H6]')
    print_source(c2h6_den)




