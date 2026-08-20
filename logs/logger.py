import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Log OUTPUT defaults to this package's own directory, which is fine on a
# host checkout. It is not fine in a container: /app/logs is where the log
# volume mounts, and a volume mounted over a source directory is seeded from
# the image ONCE, then keeps that snapshot forever -- so this very module
# goes stale and shadows every later image build. APP_LOG_DIR lets the
# deployment point output at a directory that holds nothing but output.
LOG_DIR = Path(os.environ.get("APP_LOG_DIR") or Path(__file__).resolve().parent)
LOG_DIR.mkdir(parents=True, exist_ok=True)

_FORMATTER = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str = "app", filename: str | None = None):
    if name in _loggers:
        return _loggers[name]
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        _loggers[name] = logger
        return logger
    file_handler = RotatingFileHandler(
        str(LOG_DIR / (filename or f"{name}.log")),
        maxBytes=1000000,
        backupCount=5,
    )
    file_handler.setFormatter(_FORMATTER)
    logger.addHandler(file_handler)
    _loggers[name] = logger
    return logger
