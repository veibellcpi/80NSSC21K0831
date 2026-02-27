import logging
from logging.handlers import TimedRotatingFileHandler
import sys

# Routines for handling logging of ALICE codebase
def initialize_logging_handlers(loglevel='INFO'):
    if loglevel not in ['DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL']:
        raise ValueError(f'Invalid loglevel: {loglevel}')

    log_levels = {
        'CRITICAL': logging.CRITICAL,
        'ERROR': logging.ERROR,
        'WARNING': logging.WARNING,
        'INFO': logging.INFO,
        'DEBUG': logging.DEBUG,
        'NOTSET': logging.NOTSET
    }

    logger = logging.getLogger()
    logger.setLevel(log_levels[loglevel])

    # Create handlers
    stdout_handler = logging.StreamHandler(sys.stdout)
    stderr_handler = logging.StreamHandler(sys.stderr)
    debug_file_handler = TimedRotatingFileHandler('debug.log', when='D', interval=1, backupCount=3)

    # Set levels for handlers
    stdout_handler.setLevel(log_levels[loglevel])
    stderr_handler.setLevel(logging.ERROR)
    debug_file_handler.setLevel(logging.DEBUG)

    # Create formatters and add them to handlers
    formatter = logging.Formatter('%(asctime)s : %(name)s - %(levelname)s - %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    stdout_handler.setFormatter(formatter)
    stderr_handler.setFormatter(formatter)
    debug_file_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(stdout_handler)
    logger.addHandler(stderr_handler)
    logger.addHandler(debug_file_handler)

    logger.debug('Logger initialized')


def _handle_exception(exc_type, exc_value, exc_traceback):
    """
    Function to capture uncaught exceptions for logging. Can capture and print entire traceback
    """
    logger = logging.getLogger('Exceptions')
    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    logger.error("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))


# When this file is imported, it should initialize the loggers and
# capture the exception hook for logging
initialize_logging_handlers()

sys.excepthook = _handle_exception
