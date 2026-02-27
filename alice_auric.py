import os

import numpy as np
import scipy.interpolate as interp

from pyauric import readstd, readionsig, readabssig, readview, readatm, readsyn, calc_tau

from alice_config import get_conf_val


def get_tau(denname, vername, sigfile, normfile=None, mass=16,
            rundir=os.path.join(get_conf_val("auric_base_path"), 'run', 'testalice_disk_C2H2'),
            datadir=os.path.join(get_conf_val("auric_base_path"), 'data_new4pg_with_hydrocarbons'),
            photovername=None):
    """
    Calculate optical depth for a given species based on density, cross section, and mass
    :param denname: Name of species in AURIC density file, e.g. "[N2]"
    :param vername: Name of species in AURIC volume emission file, e.g. "N2+e LBH"
    :param sigfile: .sig file with cross sections for desired species (path provided by 'datadir')
    :param normfile: If you want to normalize spectra by another, provide the file containing it
    :param mass: Molar mass of the species desired
    :param rundir: Get densities, spectra, and volume emission rate for run
    :param datadir: AURIC data directory to use for cross sections
    :return:
    """

    [alts, vers, labels, _] = readstd(os.path.join(rundir, 'e_impact.ver'))
    [nalt, atmalt, nden, dennames, den, tn] = readatm(os.path.join(rundir, 'atmos.dat'))
    den = den[:, np.where(np.array(dennames) == denname)[0]].flatten()
    # [nalt, atmalt, nden, dennames, colden, coltn] = readatm(rundir + 'colden.dat')
    # colden = colden[:, np.where(np.array(dennames) == denname)[0]].flatten()
    ver = (vers[:, np.where(np.array(labels) == vername)[0]]).flatten()
    if photovername is not None:
        [alts, photovers, photolabels, _] = readstd(os.path.join(rundir, 'photo.ver'))
        ver +=(photovers[:, np.where(np.array(photolabels) == photovername)[0]]).flatten()

    if 'ion' in sigfile:
        [waves, crosses] = readionsig(os.path.join(datadir, sigfile))
        crosses = crosses[:,0]
    else:
        [waves, crosses] = readabssig(os.path.join(datadir, sigfile))

    cross_interp = interp.interp1d(waves, crosses, kind='linear', fill_value='extrapolate')



    if normfile is not None:
        [zobs, _, _] = readview(os.path.join(rundir, 'view.inp'))
        [_, _, _, synwave, _, _, synalt, synspect] = readsyn(os.path.join(rundir, normfile), radius=1188.0, zobs=zobs)
    else:
        [zobs, _, _] = readview(os.path.join(rundir, 'view.inp'))
        [_, _, _, synwave, _, _, synalt, synspect] = readsyn(os.path.join(rundir, 'n2_lbh.syn'), radius=1188.0, zobs=zobs)

        synspect = synspect * 0. + 1.

    cross_int = cross_interp(synwave)
    synspect /= np.nansum(synspect)
    synspect = synspect.flatten()

    denint = np.zeros(den.shape)
    for i in range(len(alts)):
        wi = np.where(alts >= alts[i])[0]
        denint[i] = np.abs(np.trapz(den[wi], x=alts[wi]*1e5))

    re = 1188  # radius of pluto
    gre = 62  # gravitational acceleration of pluto
    rgas = 8.314e7  # Gas constant
    zub = np.max(alts)
    term = ((re + zub) / re) ** 2
    rval = rgas * term / gre
    # Mass is 16 for CH4
    cdtop = den[0] * rval * tn[0] / mass
    # cden = np.array(range(alts.length)) * 0 +
    den = denint+cdtop

    tau = calc_tau(alts*1e5, cross_int.flatten(), den)

    return [alts, synwave, synspect, ver, tau]


'''
Get altitude of unit optical depth (AUOD)
'''
def get_auod(alts, tau):
    nspect, nalt = tau.shape
    auod = np.zeros(nspect)
    for i in range(nspect):
        auod[i] = alts[np.argmin(np.abs(tau[i, :]-1.0))]

    return auod

def calc_int(ver, synwave, synspect, tau, alts):
    ints = np.zeros(synspect.shape)

    for j in range(len(synwave)):
        ints[j] = np.abs(1e-6 * np.trapezoid(ver * synspect[j] * np.exp(-1*tau[j, :]), x=alts*1e5))

    return ints

def calc_int_prof(ver, synwave, synspect, tau, alts):
    ints = np.zeros(alts.shape)

    for j in range(len(alts)):
        ints[j] = np.abs(1e-6 * np.trapezoid(ver[j] * np.exp(-1*tau[:, j]), x=synspect))

    return ints