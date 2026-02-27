import numpy as np
import spectres
import sys
import os
from scipy import signal, interpolate
from scipy.signal.windows import gaussian
from scipy.interpolate import UnivariateSpline

from vmlr import convol_mat

from alice_config import get_conf_val


def calc_fwhm(wavelength, signal):
    spline = UnivariateSpline(wavelength, signal - np.max(signal) / 2, s=0)
    r1, r2 = spline.roots()
    return r2-r1


def alice_psf(wavelength, disk=False):

    if disk:
        PSF = gaussian(101, std=6) # 6 Good for disk
    else:
        PSF = gaussian(101, std=4)

    peak, _ = signal.find_peaks(PSF)
    FWHM, _, _, _ = signal.peak_widths(PSF, peak, rel_height=0.5)

    x = range(0,101) + wavelength[0]

    # Assumes wavelength in angstroms
    maxwave = np.flatnonzero(wavelength >= wavelength[0]+100)

    newwave = wavelength[0:maxwave[0]]

    # PSF needs to have odd number of elements for convolution
    if len(newwave) % 2 == 0:
        newwave = wavelength[0:maxwave[1]]

    PSF_match = spectres.spectres(newwave, x, PSF, fill=0.)

    fwhm = calc_fwhm(newwave, PSF_match)

    return PSF_match

class alice_simulator:

    def __init__(self, wavein=None, spectin=None, psf=None, counts=None):

        if wavein is None:
            sys.exit('wavein must be defined')
        else:
            self.wavein = wavein

        if spectin is None:
            sys.exit('spectin must be provided')
        else:
            self.spectin = spectin

        if psf is None:
            psf = signal.windows.gaussian(10, 1)
        else:
            self.psf = psf

        # Outputs
        self.wavelength = None
        self.radiance = None


    def calibrate(self):
        # Todo: Generate calibration curve
        # "We divide by the instrument’s effective area curve
        # and by the solid angle of the sky as seen by a single detector
        # row (0.3° spatial along the slit by 0.1° across it) to calibrate the
        # spectrum in units of radiance."
        wavein = self.wavein
        spectra = self.spectin

        calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
        wave, cal = np.genfromtxt(calfile, unpack=1)

        cal_in = interpolate.interp1d(wave, cal, kind='nearest', fill_value='extrapolate')
        cal_spect = cal_in(wavein)

        spectra = spectra * cal_spect

        return spectra

    def regrid(self):
        wavein = self.wavein
        wavefit = self.wavefit
        spectra = self.spectin

        return spectra

    def apply_psf(self):
        # Todo: generate wavelength-dependent PSF
        psf = self.psf
        spectra = self.radiance

        s = spectra.shape
        sn = spectra.ndim

        if sn > 1 :
            for i in range(0, s[1]):
                spectra[:, i] = convol_mat(spectra[:, i], psf)

        else:
            buildX = convol_mat(spectra, psf)

        self.radiance = spectra


