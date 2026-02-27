import os

import numpy as np
from scipy.optimize import least_squares

from pyauric import readstd
from vmlr import plot_fit_comp

from alice_config import get_conf_val
from alice_mlr import AliceMLR
from analyze_alice import fit_alice, combine_spectra
from mission import load_full_mission_xarray


def OptALICEMLR():
    from scipy.optimize import minimize
    x0 = [10,60, 10, 16, 1350, 1550]
    bounds = [[0, 360], [0, 360], [0, 31], [0, 31], [0, 2000], [0, 2000]]
    res = minimize(OptALICEMLR_fun, x0, method='Powell', bounds=bounds)

    print(res)

def OptALICEMLR_fun(x):
    x[0] = max(x[0], 0)
    x[1] = min(x[1], 360)
    x[2] = int(x[2])
    x[3] = int(x[3])

    if x[2] < 0:
        x[2] = 0
    if x[3] > 31:
        x[3] = 31

    if x[0] > x[1]:
        x[1] = x[0]

    if x[2] > x[3]:
        x[3] = x[2]

    if x[4] > x[5]-100:
        x[5] = x[4]+100

    myMLR = AliceMLR(sza_filter=[x[0], x[1]], row_filter=np.arange(x[2], x[3]), mask_in=[x[4], x[5]])
    corr = myMLR.corr
    return 1.0-corr

def OptALICEMLR_fun_final(x):
    x[0] = max(x[0], 0)
    x[1] = min(x[1], 360)
    x[2] = int(x[2])
    x[3] = int(x[3])

    myMLR = AliceMLR(sza_filter=[x[0], x[1]], row_filter=np.arange(x[2], x[3]), mask_in=[x[4], x[5]])
    return myMLR


def _opt_mlr_fun(optparams, wavein, cowavelength, cospectra, mask_in, basepath):
    bgshift = optparams[0]
    wlshift = optparams[1]

    wavelength = cowavelength + wlshift
    background = bgshift
    spectra = cospectra - background

    [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, wavelength, spectra, mask_in,
                                                     disk=True, basedir=basepath)#, params=optparams[2:])

    return 1-corr

def opt_mlr():
    """ Attempt to optimize MLR parameters like wavelength offset and background subtraction"""
    basepath = os.path.join(get_conf_val("auric_run_path"), "providedverify", '')

    [wave4PG, CO4PG, _, _] = readstd(basepath + 'co_4pg.syn')

    wavein = wave4PG
    # [wavelength, spectra, counts, error, ispectra] = get_obs_by_type(obstype=['PC_Airglow_Appr_4', 'PC_AIRGLOW_APPR_3'],
    #                                                                  mean=1, rowselect=range(16, 17), alt=None)

    mask_in = [1350, 1630] #1630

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
    cowavelength, cospectra, coerror = combine_spectra(slice_data, 'time', smooth=True)


    params = [3, 3, 0.01, 0.01, 0.01]
    bounds = [[0, -10.0, -1, -0.1, -0.1], [10., 10., 1, 0.1, 0.1]]

    params = [14, 3]
    bounds = [[13, -10.0], [20., 10.]]



    res = least_squares(_opt_mlr_fun, params, args=(wavein, cowavelength, cospectra, mask_in, basepath), bounds=bounds)

    print(res)
    print(res.x)
    cowavelength += res.x[1]
    cospectra -= res.x[0]

    [coef, corr, sigma, X, fit, namevec] = fit_alice(wavein, cowavelength, cospectra, mask_in,
                                                     disk=True, basedir=basepath)#, params=res.x[2:])

    plot_fit_comp(cowavelength, cospectra, cowavelength, fit, X, coef, namevec,
                  labels=['DataCo', 'Fit'],
                  legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'},
                  title='Coadded Opt PC_Airglow_Appr_4',
                  xrange=mask_in, dataerror=coerror, plotdir=os.path.join(get_conf_val("plot_path"), 'Misc'))