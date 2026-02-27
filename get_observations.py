import numpy as np
import logging

import analyze_alice
from alice_config import get_conf_val
from mission import load_full_mission_xarray
import plot


def get_coincident_obs(sza=30, alt=1000, obstype=None):
    """
    Get average of observations with similar viewing conditions
    :param sza: Solar zenith angle (deg)
    :param alt: Altitude (km)
    :param obstype: Observation type (string)
    :return: Averaged spectra and indices [spectra, ispectra]
    """
    # Todo: rework to include nearby times/profile resolution
    alice_data = load_full_mission_xarray(obstype)
    SZAs = np.array([i['SZA'] for i in alice_data['FOV_GEOM']])
    ALTs = np.array([i['ALT'] for i in alice_data['FOV_GEOM']])
    obstypes = alice_data['obstypes']

    # To-do: Account for resolution
    if obstype is not None:
        ispectra = np.where((SZAs < sza + 30) & (SZAs > sza - 30) & (ALTs < alt + 500) & (ALTs > alt - 500) & np.in1d(obstypes, obstype))
    else:
        ispectra = np.where((SZAs < sza + 30) & (SZAs > sza - 30) & (ALTs < alt + 500) & (ALTs > alt - 500))

    spectra = np.mean(alice_data['spectra'][ispectra[0], ispectra[1], :], axis=0)

    return [spectra, ispectra]


def get_consecutive_obs(time=None, width=86400, obstype=None):
    """
    Get the average observed spectra within a time window
    :param time: Time in epoch time
    :param width: Width of included window in seconds
    :param obstype: Observation mode string(s)
    :return: Averaged spectra and indices [spectra, ispectra]
    """

    alice_data = load_full_mission_xarray(obstype)
    ETs = np.array([i['time_et'] for i in alice_data['FOV_GEOM']])

    obstypes = alice_data['obstypes']

    if obstype is not None:
        ispectra = np.where((ETs < time + width) & (ETs > time - width) & np.in1d(obstypes, obstype))
    else:
        ispectra = np.where((ETs < time + width) & (ETs > time - width))

    spectra = np.mean(alice_data['spectra'][ispectra[0], ispectra[1], :], axis=0)

    return [spectra, ispectra]


def get_obs_by_type(obstype=None, alt=None, alt_width=None, mean=None, rowselect=None, SZA=None, debug_plot=None, center=None):
    """
    Gets observations by observation string "type", e.g. "PC_Airglow_Appr_4"
    :param obstype: string corresponding to observation type
    :param alt: center altitude
    :param alt_width: width of altitude window
    :param mean: flag of whether to do averaging
    :param rowselect: optional rows to prune results to
    :param SZA: optional SZAs to prune results to
    :param debug: Whether or not to print/plot debug things
    :param center: if the averaging should re-center spectra
    :return: [wavelength, spectra, counts, error, ispectra]
    """
    logging.debug('Gettings obs of type {} at alt {} =- {}. Mean: {}. rowselect: {}'.format(obstype, alt, alt_width, mean, rowselect))
    if alt_width is None:
        alt_width = 100

    alice_data = load_full_mission_xarray(obstype)
    obstypes = alice_data['obstype']
    ALTs = alice_data['ALT']
    SZAs = alice_data['SZA']

    if isinstance(obstype, str):
        ispectra = (obstypes == obstype)
    else:
        ispectra = (obstypes == obstype[0])
        for i in range(1, len(obstype)):
            ispectra = ispectra | (obstypes == obstype[i])

    if alt is None:
        pass
    elif alt <= 0:
        ispectra = ispectra & (ALTs <= 0)
        logging.debug('Alt <= 0 input. Returning Disk observations.')
    elif alt != None:
        ispectra = ispectra & (ALTs >= alt - alt_width / 2.) & (ALTs <= alt + alt_width / 2.)
        logging.debug(f'Alt specified. Returning limb observations between {alt} +- {alt_width} km.')

    if SZA is not None:
        ispectra = ispectra & (SZAs <= SZA)

    ispectra = np.where(ispectra)

    if rowselect is not None:
        w = np.where(np.isin(ispectra[1], rowselect))
        ispectra = (ispectra[0][w], ispectra[1][w])

    if debug_plot is not None:
        plot.plot_used_spectra(alice_data['wavelength'], alice_data['spectra'], alice_data['counts'], alice_data['errors'], ispectra=ispectra,
                          SZAs=SZAs, ALTs=ALTs)

    if mean is not None:
        if ispectra is not None:
            if len(ispectra[0]) == 0:
                return [None, None, None, None, None]
        [wavelength, spectra, counts, error] = analyze_alice.average_alice(alice_data['wavelength'], alice_data['spectra'], alice_data['counts'],
                                                                                   alice_data['errors'], ispectra=ispectra, center=center)
    else:
        wavelength = alice_data['wavelength']
        spectra = alice_data['spectra']
        counts = alice_data['counts']
        error = alice_data['errors']

    return [wavelength, spectra, counts, error, ispectra]





def get_best_limb_obs(rowselect=None):
    """
    Specifically selects some handpicked observations for data quality and usability
    :param rowselect: Limit to specific row [Default: 16]
    :return: [wavelength, spectra, counts]
    """
    rowselect = 16 if rowselect is None else rowselect

    filebase = get_conf_val('observation_path')

    files = ['20150714_029914/ali_0299149705_0x4b2_sci.fit',
             '20150714_029915/ali_0299151805_0x4b2_sci.fit',
             '20150714_029915/ali_0299150605_0x4b2_sci.fit',
             '20150714_029915/ali_0299150905_0x4b2_sci.fit',
             '20150714_029915/ali_0299151505_0x4b2_sci.fit',
             '20150714_029915/ali_0299152405_0x4b2_sci.fit',
             '20150714_029915/ali_0299150305_0x4b2_sci.fit',
             '20150714_029915/ali_0299151205_0x4b2_sci.fit',
             '20150714_029915/ali_0299150005_0x4b2_sci.fit',
             '20150714_029915/ali_0299152105_0x4b2_sci.fit']

    [wavelength, spectra, counts, error, _, _] = analyze_alice.read_alice([filebase + i for i in files])
    [wavelength, spectra, counts, error] = analyze_alice.average_alice(wavelength, spectra, error, rowselect=16)

    return [wavelength, spectra, counts]
