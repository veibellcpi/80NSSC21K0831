import configparser
import logging
import os
import alice_logging

logger = logging.getLogger(__name__)

class InputError(Exception):
    """
    For catching problems in inputs. Primarily used for unit tests
    """
    pass


def read_alice_config(config_file):
    """
    Helper function to read in configuration key/value pairs from config file
    :param config_file: Path to configuration ini file
    :return: Dictionary of key value pairs for everything in config file
    """
    if not os.path.exists(config_file):
        raise InputError(f"Config file {config_file} does not exist")
    logger.debug(f'Reading in configuration from {config_file}')
    config = configparser.ConfigParser()
    config.read(config_file)
    config_dict = {}
    for section in config.sections():
        config_dict[section] = dict(config.items(section))
        for option in config.options(section):
            config_dict[(section, option)] = config.get(section, option)

    return config_dict


def get_conf_val(name, file='config.ini'):
    """
    Function to read in configuration key/value pairs from config file. Assumes unique variable name (ignores section)
    :param name: name of variable
    :param file: configuration ini file if not using default config.ini
    :return:
    """
    config_dict = read_alice_config(file)
    for section in config_dict.keys():
        if name in config_dict[section]:
            return config_dict[section][name]
    raise InputError(f"'{name}' is not a valid config key")


