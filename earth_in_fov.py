from .analyze_alice import load_alice_spice
import spiceypy as spice
import numpy as np

def earth_in_fov():
    load_alice_spice()

    eti = '2015 July 14 03:11:26'

    plutoid = spice.bodn2c('Pluto')
    earthid = spice.bodn2c('Earth')
    sunid = spice.bodn2c('Sun')
    nhid = spice.bodn2c('New Horizons')
    aliceid = -98101  # NH_ALICE_AIRGLOW
    instrument = 'NH_LORRI'
    instrumentid = spice.bodn2c(instrument)

    et = spice.str2et(eti)

    windowsize = 10000
    starttime = spice.str2et("2015 JAN 1 06:30:00 TDB")
    endtime = spice.str2et("2017 JAN 1 06:30:00 TDB")
    newwindow = spice.cell_double(windowsize)

    NCORNR = 32
    [shape, frame, bsight, nbounds, bounds] = spice.getfov(instrumentid, NCORNR)
    resolution = (max(bounds[:, 2])-min(bounds[:, 2]))/33
    if resolution == 0:
        resolution = (max(bounds[:, 2]) - min(bounds[:, 2]))

    for et in np.arange(starttime, endtime, windowsize):
        try:
            [ptarg, _] = spice.spkpos('EARTH', et, instrument, 'CN+S', 'NEW_HORIZONS')
        except:
            continue
        [distance, ra, dec] = spice.recrad(ptarg)
        radearth = 6378.0  # Radius of pluto for figuring out relative scale in km
        fovearth = np.arctan(radearth / distance)
        if ra > np.pi / 2:
            ra = np.pi - ra
        center = [ra, dec]



        if np.abs(ra) < 0.022 and np.abs(dec) < 0.06:
            earthinframe = 1
            print(f'Earth in frame at {spice.et2datetime(et)}\n Resolution: {resolution}\nFOV: {fovearth}')
        else:
            earthinframe = 0
            continue

        try:
            [ptarg, _] = spice.spkpos('SUN', et, instrument, 'CN+S', 'NEW_HORIZONS')
        except:
            continue
        [distance, sra, sdec] = spice.recrad(ptarg)
        if sra > np.pi / 2:
            sra = np.pi - sra
        center = [sra, sdec]

        if np.abs(sra) < 0.022 and np.abs(sdec) < 0.06:
            suninframe = 1
            print('Sun in frame')
        else:
            suninframe = 0

        if earthinframe and suninframe:
            print(f'Earth and sun in frame at {et}:\nEarth: {ra} - {dec}\nSun: {sra} - {sdec}')

    print('Search complete')


if __name__ == '__main__':
    earth_in_fov()