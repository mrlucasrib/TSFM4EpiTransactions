import warnings
import sys

from utils_exp.cli import Args, get_parser
from utils_exp.experiment_facade import MLExperimentFacade
import logging
import os
import stackprinter
stackprinter.set_excepthook(show_vals="all", truncate_vals=3000)
# from traceback_with_variables import activate_by_import

activate_by_import = None

# Configure logging
for handler in logging.root.handlers[:]:
    logging.root.removeHandler(handler)

stdout_handler = logging.StreamHandler(sys.stdout)
stdout_handler.setLevel(logging.DEBUG)
stdout_handler.addFilter(lambda record: record.levelno <= logging.INFO)

# Handler for stderr (WARNING and above, which includes tracebacks)
stderr_handler = logging.StreamHandler(sys.stderr)
stderr_handler.setLevel(logging.WARNING)


log_level = os.getenv('LOG_LEVEL', 'DEBUG').upper()
logging.basicConfig(level=getattr(logging, log_level, logging.DEBUG), handlers=[stdout_handler, stderr_handler], force=True)


warnings.filterwarnings("ignore",
                        message="'M' is deprecated and will be removed in a future version, please use 'ME' instead.")

warnings.filterwarnings("ignore",
                        message="The mean prediction is not stored in the forecast data; the median is being returned instead. This behaviour may change in the future.")

__all__ = ["MLExperimentFacade", "get_parser", "Args"]
