import numpy as np
import matplotlib.pyplot as plt

def get_ch4_spectrum(debug=False):
    ''' Obsolete, gets absorption spectrum for CH4 '''
    wave_chen, spect_chen = np.genfromtxt('Chen2004-CH4e-17.csv', skip_header=1, unpack=1, delimiter=',')
    wave_kam, spect_kam = np.genfromtxt('Kameta 2002 CH4 eV cross e-18.csv', skip_header=1, unpack=1,
                                        delimiter=',')
    wave_lee, spect_lee = np.genfromtxt('Lee 2001 CH4.csv', skip_header=1, unpack=1, delimiter=',')

    spect_chen *= 1e-17
    spect_kam *= 1e-18

    wave_kam = 1239.8 / wave_kam  # eV to nm
    wave_kam = np.flip(wave_kam)
    spect_kam = np.flip(spect_kam)

    new_wave = np.concatenate([wave_kam[np.where(wave_kam <= 120.)], wave_chen[np.where(((wave_chen > 120.) & (wave_chen <= 142)))],
                               wave_lee[np.where(wave_lee > 142.)]])

    new_wave *= 10.  # nm to A

    scale_kam_at = np.argmin(np.abs(wave_kam - 120.))
    scale_chen_at_low = np.argmin(np.abs(wave_chen - 120.))
    scale_chen_at_hi = np.argmin(np.abs(wave_chen - 142.))
    scale_lee_at = np.argmin(np.abs(wave_lee - 142.))

    new_spect = np.concatenate([spect_kam[np.where(wave_kam <= 120.)] * spect_chen[scale_chen_at_low] / spect_kam[scale_kam_at],
                                spect_chen[np.where(((wave_chen > 120.) & (wave_chen <= 142)))],
                                spect_lee[np.where(wave_lee > 142.)] * spect_chen[scale_chen_at_hi] / spect_lee[scale_lee_at]])

    if debug:
        plt.plot(wave_chen, spect_chen, label='Chen')
        plt.plot(wave_kam, spect_kam, label='Kameta')
        plt.plot(wave_lee, spect_lee, label='Lee')
        plt.plot(new_wave / 10., new_spect * 0.9, label='Full*0.9')
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Absorption Cross Section (cm$^{-2}$)')
        plt.legend()
        plt.title('CH$_4$')

        plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'CH4_Template.png'))
        plt.show()

    return [new_wave, new_spect]


def get_c2h6_spectrum(debug=False):
    ''' Obsolete, gets absorption spectrum for C2H6 '''
    wave_chen, spect_chen = np.genfromtxt('Chen2004-C2H6.csv', skip_header=1, unpack=1, delimiter=',')
    wave_kam, spect_kam = np.genfromtxt('Kameta 2002 C2H6 eV cross e-18.csv', skip_header=1, unpack=1,
                                        delimiter=',')
    wave_lee, spect_lee = np.genfromtxt('Lee 2001 C2H6.csv', skip_header=1, unpack=1, delimiter=',')

    # spect_chen *= 1e-17
    spect_kam *= 1e-18

    wave_kam = 1239.8 / wave_kam  # eV to nm
    wave_kam = np.flip(wave_kam)
    spect_kam = np.flip(spect_kam)

    new_wave = np.concatenate([wave_kam[np.where(wave_kam <= 120.)], wave_chen[np.where(((wave_chen > 120.) & (wave_chen <= 150)))],
                               wave_lee[np.where(wave_lee > 150.)]])

    scale_kam_at = np.argmin(np.abs(wave_kam - 120.))
    scale_chen_at_low = np.argmin(np.abs(wave_chen - 120.))
    scale_chen_at_hi = np.argmin(np.abs(wave_chen - 150.))
    scale_lee_at = np.argmin(np.abs(wave_lee - 150.))

    new_wave *= 10.  # nm to A
    new_spect = np.concatenate([spect_kam[np.where(wave_kam <= 120.)] * spect_chen[scale_chen_at_low] / spect_kam[scale_kam_at],
                                spect_chen[np.where(((wave_chen > 120.) & (wave_chen <= 150)))],
                                spect_lee[np.where(wave_lee > 150.)] * spect_chen[scale_chen_at_hi] / spect_lee[scale_lee_at]])

    if debug:
        plt.plot(wave_chen, spect_chen, label='Chen')
        plt.plot(wave_kam, spect_kam, label='Kameta')
        plt.plot(wave_lee, spect_lee, label='Lee')
        plt.plot(new_wave / 10., new_spect * 0.9, label='Full*0.9')
        plt.xlabel('Wavelength (nm)')
        plt.ylabel('Absorption Cross Section (cm$^{-2}$)')
        plt.legend()
        plt.title('C$_2$H$_6$')
        plt.savefig(os.path.join(get_conf_val("plot_path"), 'Misc', 'C2H6_Template.png'))
        plt.show()

    return [new_wave, new_spect]





def make_mission_variables_per_obstype(regen=None, regenobs=None):
    ''' Make shelf files per obstype '''
    logging.info('Making full mission shelf files per obstype')
    obs_file = 'obstype_shelf/file_obs.shelf'

    if regenobs or not path.exists(obs_file):
        filebase = 'nh-p-alice-3-pluto-v3.0/data/'
        files = glob(filebase + '*2015*/*.fit')

        nfile = len(files)
        filename_map = np.array([])
        obstype_map = np.array([])

        for i in tqdm(range(len(files))):
            [wavelength, spectra, count, error, time, obstype] = analyze_alice.read_alice(files[i])
            filename_map = np.append(filename_map, files[i])
            obstype_map = np.append(obstype_map, obstype)

        with shelve.open(obs_file) as obs_data:
            obs_data['filename_map'] = filename_map
            obs_data['obstype_map'] = obstype_map

    else:
        with shelve.open(obs_file) as obs_data:
            filename_map = obs_data['filename_map']
            obstype_map = obs_data['obstype_map']

    for obs in np.unique(obstype_map):
        w = np.where(np.isin(obstype_map, obs))
        files = filename_map[w[0]]
        nfile = len(files)
        wavelengths = np.zeros((nfile, 32, 1024))
        spectras = np.zeros((nfile, 32, 1024))
        counts = np.zeros((nfile, 32, 1024))
        errors = np.zeros((nfile, 32, 1024))
        times = []
        obstypes = []
        FOV_GEOMs = [dict() for j in range(nfile)]

        i = 0
        for i in tqdm(range(len(files))):
            [wavelength, spectra, count, error, time, obstype] = analyze_alice.read_alice(files[i])
            FOV_GEOMs[i] = analyze_alice.fov_geom(time)

            wavelengths[i, :, :] = wavelength
            spectras[i, :, :] = spectra
            counts[i, :, :] = count
            errors[i, :, :] = error
            times.append(time)
            obstypes.append(obstype)

        nbin = np.shape(spectra)[0]
        shelf_file = 'obstype_shelf/' + obs + '.shelf'
        if regen or not path.exists(shelf_file + '.dat'):
            if path.exists(shelf_file + '.dat'):
                remove(shelf_file + '.dat')
            if path.exists(shelf_file + '.bak'):
                remove(shelf_file + '.bak')
            if path.exists(shelf_file + '.dir'):
                remove(shelf_file + '.dir')

        with shelve.open(shelf_file) as alice_data:
            alice_data['wavelength'] = wavelengths
            alice_data['spectra'] = spectras
            alice_data['counts'] = counts
            alice_data['error'] = errors
            alice_data['time'] = np.transpose(np.tile(times, (nbin, 1)))
            alice_data['time_et'] = np.transpose(np.tile(spice.str2et(times), (nbin, 1)))
            alice_data['obstypes'] = np.transpose(np.tile(obstypes, (nbin, 1)))
            for key, val in FOV_GEOMs[0].items():
                for i in range(len(FOV_GEOMs)):
                    if key in alice_data.keys():
                        alice_data[key] = np.vstack((alice_data[key], FOV_GEOMs[i][key]))
                    else:
                        alice_data[key] = [FOV_GEOMs[i][key]]

                    # Sometimes an array comes out with a singular list element containing an array. Flatten it
                    if len(alice_data[key]) == 1:
                        alice_data[key] = (alice_data[key])[0]