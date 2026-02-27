from analyze_alice import *
from alice_simulator import *
from get_observations import get_obs_by_type
from pyauric import *
from vmlr import MLR
from vmlr.plot_spectra import *

import numpy as np
import matplotlib.pyplot as plt
from glob import glob

def fit_disk_airglow(mask_in=[1250, 1500]):
    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_Airglow_Appr_4', mean=1, rowselect=16)
    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype='PC_AIRGLOW_APPR_3', mean=1, rowselect=16)
    #[wavelength, spectra] = get_best_limb_obs()

    psf = alice_psf(wavelength)

    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, CO4PG, _, _] = readstd(basedir + 'co_4pg.syn')

    wavein = wave4PG

    wavefit = wavelength
    spectfit = spectra
    errorfit = error

    mymlr = MLR(wavein, wavefit, spectfit, psf, mask_in=mask_in)
    namevec = []

    files = glob(basedir + 'co_4pg.syn') + glob(basedir + 'n2_vk.syn') + glob(basedir + 'n2_lbh.syn')
    for file in files:
        [wavesyn, spectsyn, _, _] = readstd(file)
        mymlr.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn))
        namevec.append(path.basename(file))

    lines = { "N I 1493": [[1492.6, 700],[1492.8, 490],[1494.7, 640]]} # "O I 1304": [[1304.0, 100], [1305.0, 200]], "C I 1931": 1931.0,
    mymlr.add_sources(lines)
    namevec.extend(list(lines.keys()))

    # mymlr.add_constant_term()
    # namevec.extend(['Constant'])

    mymlr.mlr_fit()

    [coef, corr, sigma, X, fit, _] = mymlr.get_results()

    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor':(1.04,1), 'loc': 'upper left'}, dataerror = errorfit)


def fit_disk_airglow_AGU2022(mask_in=[1250, 1500]):
    [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3'], mean=1, rowselect=range(16,17), alt=None)


    basedir = os.path.join(get_conf_val('auric_run_path'), 'provided','')
    [wave4PG, CO4PG, _, _] = readstd(basedir + 'co_4pg.syn')

    wavein = wave4PG

    [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavelength, spectra, mask_in, properror=error, disk=True)

    wavefit = wavelength
    spectfit = spectra
    errorfit = error

    plot_fit_comp(wavefit, spectfit, wavefit, fit, X, coef, namevec, labels=['Data', 'Fit'],
                  legendargs={'bbox_to_anchor' : (1.04, 1), 'loc': 'upper left'},
                  dataerror=errorfit, title='PC_Airglow_Appr_3,4 - {} observations'.format(len(ispectra[0])))