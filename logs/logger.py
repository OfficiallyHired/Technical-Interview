import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent.parent / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

_FORMATTER = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")

_loggers: dict[str, logging.Logger] = {}


def get_logger(name: str = "app", filename: str | None = None):
    if name in _loggers:
        return _loggers[name]

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    # `logging` keeps its own global registry, so under uvicorn --reload this module
    # is re-imported with an empty _loggers while getLogger() hands back the same
    # Logger that already has a handler. Without this guard each reload attaches
    # another one and every record is written once per reload.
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
