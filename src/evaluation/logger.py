"""Logging wrapper for eval_engine to provide clean, structured log statements."""

import logging
import sys
from pathlib import Path
from typing import Any

# src/evaluation/logger.py -> repo root is two parents up; all logs go to <root>/logs/
REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LOG_FILE = REPO_ROOT / "logs" / "eval_engine.log"

_BASE_LOGGER_NAME = "eval_engine"


def _configure_shared_logger(
    log_file: Path, console: bool = True, level: int = logging.INFO
) -> logging.Logger:
    """Configure shared base logger with FileHandler and StreamHandler."""
    base_logger = logging.getLogger(_BASE_LOGGER_NAME)
    base_logger.setLevel(level)

    if not base_logger.handlers:
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            base_logger.addHandler(console_handler)

        if log_file:
            log_file.parent.mkdir(parents=True, exist_ok=True)
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setFormatter(formatter)
            base_logger.addHandler(file_handler)

    return base_logger


class Logger:
    """Wrapper around Python standard logger for simplified, structured logging."""

    def __init__(
        self,
        name: str = _BASE_LOGGER_NAME,
        level: int = logging.INFO,
        log_file: str | Path | None = DEFAULT_LOG_FILE,
        console: bool = True,
    ):
        target_log_file = Path(log_file) if log_file else DEFAULT_LOG_FILE
        _configure_shared_logger(target_log_file, console=console, level=level)

        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

    def debug(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log debug level message."""
        self.logger.debug(msg, *args, **kwargs)

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log info level message."""
        self.logger.info(msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log warning level message."""
        self.logger.warning(msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log error level message."""
        self.logger.error(msg, *args, **kwargs)

    def critical(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log critical level message."""
        self.logger.critical(msg, *args, **kwargs)

    def step(self, name: str, details: str | None = None) -> None:
        """Log a pipeline execution step."""
        if details:
            self.logger.info(f"▶ STEP [{name}] - {details}")
        else:
            self.logger.info(f"▶ STEP [{name}]")

    def result(self, key: str, value: Any) -> None:
        """Log a result metric or key-value summary."""
        self.logger.info(f"✔ RESULT [{key}] = {value}")

    def eval(self, criterion: str, score: float, reasoning: str | None = None) -> None:
        """Log an evaluation score and reasoning snippet."""
        msg = f"★ EVAL [{criterion}] Score: {score:.2f}/5.0"
        if reasoning:
            snippet = reasoning.replace("\n", " ")[:80]
            msg += f" | {snippet}"
        self.logger.info(msg)


def get_logger(name: str = _BASE_LOGGER_NAME) -> Logger:
    """Get a Logger wrapper instance for the specified module name."""
    return Logger(name=name)


# Default module logger instance
logger = get_logger(_BASE_LOGGER_NAME)
