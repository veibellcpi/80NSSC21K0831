import os

import numpy as np
import logging
from scipy import signal
from glob import glob
from os import path

from alice_config import get_conf_val
from external_helpers import fullprint
from mission import load_full_mission
from vmlr import MLR
from spectres import spectres
from pyauric import readstd
from vmlr.plot_spectra import plot_fit_comp


class AliceMLR(MLR):
    def __init__(self, *args, sza_filter=None, row_filter=None, alt_filter=None, type_filter=None, add_alice_sources=True,
                 auric_basedir=None, add_LyA=None, add_constant=None, **kwargs):
        """
        Initilization for class AliceMLR. Meant to be able to run entirely from the object initialization so an interactive interface can
        provide all the arguments, tweak them, and get results on the fly
        @param args: Unnamed arguments to pass through to base MLR class
        @param sza_filter: Filter solar zenith angles. Expects 2 element list/array for [min, max]
        @param row_filter: Filter detector rows. Expects 2 element list/array for [min, max]
        @param alt_filter: Filter tangent altitudes. Expects 2 element list/array for [min, max]. Setting max to 0 selects disk observations
        @param type_filter: Filter observation types. Expects array of observation type strings
        @param add_alice_sources: Bool if initialization should also add fit sources
        @param auric_basedir: String for base auric run directory to use
        @param add_LyA: Flag to add LyA as a fit source. 1 adds calibration curve, 3 adds LyA from IPM
        @param add_constant: Boolean flag to add constant term to fit
        @param kwargs: Extra named args to pass to base MLR class
        """
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(logging.INFO)

        if type_filter is not None:
            self.data = load_full_mission(type_filter)

            obstypes = self.data['obstypes']

            if isinstance(type_filter, str):
                if "!" in type_filter:
                    ispectra = (obstypes != type_filter.replace('!',''))
                else:
                    ispectra = (obstypes == type_filter)
            else:
                if "!" in type_filter[0]:
                    ispectra = (obstypes != type_filter[0].replace('!',''))
                else:
                    ispectra = (obstypes == type_filter[0])

                for i in range(1, len(type_filter)):
                    if "!" in type_filter[i]:
                        ispectra = ispectra | (obstypes != type_filter[i].replace('!',''))
                    else:
                        ispectra = ispectra | (obstypes == type_filter[i])

            self.ispectra = ispectra
        else:
            self.data = load_full_mission()
            self.ispectra = self.data['obstypes'] != 'zzz' # Default to everything

        if sza_filter is not None:
            self.set_filter(sza_filter=sza_filter)

        if alt_filter is not None:
            self.set_filter(alt_filter=alt_filter)

        if row_filter is not None:
            self.set_filter(row_filter=row_filter)

        # Converts from true/false to indices
        self.ispectra = np.where(self.ispectra)

        # Default wavelength grid to 1 A covering full FUV. Sufficient for ALICE
        if kwargs.get('wavein', None) is None:
            self.wavein = np.arange(400, 2000)

        # If mask_in is set, catch it here so averaging can scale to desired window
        self.mask_in = kwargs.get('mask_in', None)

        # Assume all filters are set and ready for averaged spectrum. Produces wavefit, spectfit, and properror
        self.average_spectra()

        # Set the PSF if a fit wavelength grid exists
        if kwargs.get('psf', None) is None and self.wavefit is not None:
            self.psf = self.alice_psf()

        super().__init__(wavein=self.wavein, wavefit=self.wavefit, spectfit=self.spectfit, psf=self.psf, **kwargs)

        if auric_basedir is None:
            auric_basedir = os.path.join(get_conf_val('auric_run_path'), 'testalice_limb_C2H2','')

        if add_alice_sources:
            self.add_alice_sources(auric_basedir, add_LyA, add_constant)

        # Perform the fit, results will be available
        self.mlr_fit()

        # Todo: Figure out optimal way to handle data. Storing entirety of ALICE spectra in every object means you can't have many objects,
        #  but having to call it externally every time makes it less accessible to internal functions.
        #  Should an MLR object only ever be called once, with changes constituting new objects? In which case, can just delete
        #  the .data variable when done. Could also just reduce the data array to only be desired spectra (filtered by ispectra)
        #  This would allow things like plotting all constituent spectra after a fit, but can also have an external plot framework
        #  that just takes the ispectra and loads the full dataset, but that somewhat defeats the purpose of having it all contained
        #  in this class.


    def set_filter(self, sza_filter=None, row_filter=None, alt_filter=None, type_filter=None, reset=False):
        """
        Method to set filtering paramters. Narrows down ispectra index
        @param sza_filter: Filter solar zenith angles. Expects 2 element list/array for [min, max]
        @param row_filter: Filter detector rows. Expects 2 element list/array for [min, max]
        @param alt_filter: Filter tangent altitudes. Expects 2 element list/array for [min, max]. Setting max to 0 selects disk observations
        @param type_filter: Filter observation types. Expects array of observation type strings
        @param reset: Resets internal self.ispectra index of observations to use
        @return:
        """

        # Reset ispectra to catch everything
        if reset:
            self.ispectra = self.data['obstypes'] != 'zzz'

        if sza_filter is not None:
            self.sza_filter = sza_filter
            if len(sza_filter) > 1:
                self.ispectra = self.ispectra & ((self.data['SZA'] >= sza_filter[0]) & (self.data['INC'] <= sza_filter[1]))
            else:
                self.ispectra = self.ispectra & (self.data['SZA'] <= sza_filter)

        if alt_filter is not None:
            self.alt_filter = alt_filter
            if alt_filter[1] == 0:
                self.ispectra = self.ispectra & (self.data['ALT'] <= 0)
                self.logger.debug('Alt <= 0 input. Returning Disk observations.')
            else:
                self.ispectra = self.ispectra & (self.data['ALT'] >= alt_filter[0]) & (self.data['ALT'] <= alt_filter[1])
                self.logger.debug(f'Alt specified. Returning limb observations between {alt_filter[0]} - {alt_filter[1]} km.')

        if row_filter is not None:
            self.row_filter = row_filter
            obs, rows = np.indices(np.shape(self.ispectra))
            rowsin = np.isin(rows, row_filter)
            self.ispectra = self.ispectra & rowsin

        if type_filter is not None:
            self.type_filter = type_filter
            if isinstance(type_filter, str):
                if "!" in type_filter:
                    self.ispectra = self.ispectra & (self.data['obstype'] != type_filter.replace('!',''))
                else:
                    self.ispectra = self.ispectra & (self.data['obstype'] == type_filter)
            else:
                if "!" in type_filter[0]:
                    type_ispectra = (self.data['obstype'] != type_filter[0].replace('!',''))
                else:
                    type_ispectra = (self.data['obstype'] == type_filter[0])

                for i in range(1, len(type_filter)):
                    if "!" in type_filter[i]:
                        type_ispectra = type_ispectra | (self.data['obstype'] != type_filter[i].replace('!',''))
                    else:
                        type_ispectra = type_ispectra | (self.data['obstype'] == type_filter[i])

                self.ispectra = self.ispectra & type_ispectra



    def average_spectra(self):
        """
        Take the filtered ispectra and average all contained spectra into a single output spectra for input into MLR
        @return:
        """
        ispectra = self.ispectra
        wavelength = self.data['wavelength']
        spectra = self.data['spectra']
        counts = self.data['counts']
        error = self.data['error']

        nfile, nrow, nspect = wavelength.shape
        wavelength_ave = np.nanmean(np.nanmean(wavelength, axis=0), axis=0)
        win = np.where((wavelength_ave >= self.mask_in[0]) & (wavelength_ave <= self.mask_in[1])) if self.mask_in is not None else None
        interp_spect = np.zeros((len(wavelength_ave), len(ispectra[0])))
        interp_count = np.zeros((len(wavelength_ave), len(ispectra[0])))
        interp_error = np.zeros((len(wavelength_ave), len(ispectra[0])))
        for i in range(len(ispectra[0])):
            interp_spect[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   spectra[ispectra[0][i], ispectra[1][i], :], verbose=False)
            interp_count[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   counts[ispectra[0][i], ispectra[1][i], :], verbose=False)
            interp_error[:, i] = spectres(wavelength_ave, wavelength[ispectra[0][i], ispectra[1][i], :],
                                                   error[ispectra[0][i], ispectra[1][i], :], verbose=False)

            # Assume a nonzero background and subtract it
            if win is not None:
                # if np.nanmin(interp_spect[win, i]) < 0:
                interp_spect[:, i] -= np.nanmin(interp_spect[win, i])
                interp_count[:, i] -= np.nanmin(interp_count[win, i])

        spectra = np.nanmedian(interp_spect, axis=1)
        counts = np.nansum(interp_count, axis=1)
        # error = np.nanmedian(interp_error, axis=1)
        error = np.linalg.norm(interp_error, axis=1) / (len(interp_spect[0, :]))

        if win is not None:
            spectra = spectra - np.nanmin(spectra[win])

        self.wavefit = wavelength_ave
        self.spectfit = spectra
        self.properror = error

    def alice_psf(self, disk=False):
        wavelength = self.wavefit

        PSF = signal.gaussian(101, std=6) if disk else signal.gaussian(101, std=4)
        x = range(101) + wavelength[0]

        # Assumes wavelength in angstroms
        maxwave = np.flatnonzero(wavelength >= wavelength[0] + 100)

        newwave = wavelength[:maxwave[0]]

        # PSF needs to have odd number of elements for convolution
        if len(newwave) % 2 == 0:
            newwave = wavelength[:maxwave[1]]

        return np.array(spectres(newwave, x, PSF, verbose=False))

    def add_alice_sources(self, auric_basedir=None, add_constant=False, add_LyA=False):
        self.namevec = []

        # Get relevant auric band model templates
        files = (
                glob(f'{auric_basedir}co_4pg.syn')
                + glob(f'{auric_basedir}n2_vk.syn')
                + glob(f'{auric_basedir}n2_lbh.syn')
        )
        for file in files:
            [wavesyn, spectsyn, _, _] = readstd(file)
            if len(spectsyn.shape) > 1:
                self.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn[:,0]))
            else:
                self.add_X_rows_offgrid(wavesyn, np.squeeze(spectsyn))
            self.namevec.append(path.basename(file))

        # Add ALICE-relevant atomic sources
        # lines = {"O I 1304": [[1304.0, 100], [1305.0, 200]], "C I 1931": 1931.0, "UK 1293.5": 1293.5}
        lines = {"N I 149.3": [[1492.6, 700], [1492.8, 490], [1494.7, 640]],
                 'C I 115.8': [[1157.91, 1158.03, 1158.11], [13, 19, 11]],
                 'C I 143.2': [[1431.6, 1432.11, 1432.53], [36, 44, 34]],
                 'C I 119.5': [[1194.68, 1197.87, 1198.24], [70, 26, 17]],
                 'C I 156.1': [[1561.44, 1560.68, 1560.31, 1561.34, 1560.71, 1561.37], [40, 40, 15, 10, 40, 3]],
                 'C II 133.5': [[1335.7, 1334.5, 1335.6], [300, 150, 30]],
                 'C I 165.7': [[1657.0, 1657.4, 1658.1, 1657.9, 1656.3, 1656.9], [30, 12, 15, 12, 15, 12]],
                 'C 126.1': 1261.,
                 'C 127.8': 1278.,
                 'C 132.9': 1329.,
                 'C I 146.3': 1463.,
                 'C I 154.3': 1543.,
                 'C I 119.3': 1193.,
                 'C I 145.9': 1459.,
                 'C I 148.0': 1480.,
                 'C I 151.1': 1511.,
                 'C I 160.2': 1602.,
                 'H I 102.6': 1025.73,
                 'CH4': [[1025.73, 1215.67, 1657.9], [6.837, 56.73, 5.47]]  # From AURIC run column emission rates
                 }
        self.add_sources(lines)
        self.namevec.extend(list(lines.keys()))

        if add_LyA:
            if add_LyA == 1:
                calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
                wave, cal = np.genfromtxt(calfile, unpack=1)
                self.add_X_rows_offgrid(wave, cal)
                self.namevec.append('Cal Wings')

            if add_LyA == 2:
                calfile = os.path.join(get_conf_val('calibration_path'), 'pa_aeff_007.tab')
                gcalfile = os.path.join(get_conf_val('calibration_path'), '20040824_1642.csv')
                wave, cal = np.genfromtxt(calfile, unpack=1)
                wave_gc, gc = np.genfromtxt(gcalfile, unpack=1, delimiter=',')
                cal_gc = spectres(wave_gc, wave, cal)
                gc *= cal_gc
                gc[np.where(cal < 0.0)] = 0.0
                gc[np.where((wave_gc > 1178) & (wave_gc < 1260))] = 0.
                self.add_X_rows_offgrid(wave_gc, gc)
                self.namevec.append('LyA GC Wings')

            if add_LyA == 3:
                lyacalfile = os.path.join(get_conf_val('calibration_path'), 'lya_ipm.npz')
                lya_ipm = np.load(lyacalfile)
                lya_ipm_wavelength = lya_ipm['wavelength']
                lya_ipm_counts = lya_ipm['counts']
                self.add_X_rows_offgrid(lya_ipm_wavelength[16, :], lya_ipm_counts[15, :])
                self.namevec.append('LyA IPM')

        if add_constant:
            self.add_constant_term()
            self.namevec.extend(['Constant'])

        # mymlr.add_poly_term()
        # namevec.extend(['Poly Background'])

    def plot_comp_results(self, title=None):
        if title is None:
            title = ''
            if hasattr(self, 'sza_filter'):
                title = ' '.join((title, f'SZA: {self.sza_filter[0]:0.0f}-{self.sza_filter[1]:0.0f}'))
            if hasattr(self, 'alt_filter'):
                title = ' '.join((title, f'Alt: {self.alt_filter[0]:0.0f}-{self.alt_filter[1]:0.0f}'))
            if hasattr(self, 'row_filter'):
                title = ' '.join((title, f'Rows: {self.row_filter[0]:0.0f}-{self.row_filter[1]:0.0f}'))
        plot_fit_comp(self.wavefit, self.spectfit, self.wavefit, self.fit, self.X, self.coef, self.namevec, labels=['Data', 'Fit'],
                      legendargs={'bbox_to_anchor': (1.04, 1), 'loc': 'upper left'}, title=title, #title='{} - {} obs'.format(obstype, len(ispectra[0])),
                      xrange=self.mask_in)


    def print_usage(self):

        values, counts = np.unique(self.data['obstypes'][self.ispectra], return_counts=True)
        order = np.argsort(-counts, kind='stable')
        self.logger.info('Obstypes:')
        for orderedindex in order:
            self.logger.info(f'|{values[orderedindex]:30}|{counts[orderedindex]:4}|')

        rows = self.ispectra[1]
        values, counts = np.unique(rows, return_counts=True)
        order = np.argsort(-counts, kind='stable')
        self.logger.info('Detector Rows:')
        for orderedindex in order:
            self.logger.info(f'|{values[orderedindex]:^5}|{counts[orderedindex]:4}|')

        self.logger.info(f'SZA: {np.nanmin(self.data["SZA"][self.ispectra])}-{np.nanmax(self.data["INC"][self.ispectra])}')
        self.logger.info(f'Alt: {np.nanmin(self.data["ALT"][self.ispectra])}-{np.nanmax(self.data["ALT"][self.ispectra])}')