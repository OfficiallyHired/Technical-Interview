"""Logging wrapper for eval_engine to provide clean, structured log statements."""

import logging
import sys
from pathlib import Path
from typing import Any

# Default log file location
DEFAULT_LOG_FILE = Path("eval_engine.log")


class Logger:
    """Wrapper around Python standard logger for simplified, structured logging."""

    def __init__(
        self,
        name: str = "eval_engine",
        level: int = logging.INFO,
        log_file: str | Path | None = DEFAULT_LOG_FILE,
        console: bool = True,
    ):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)

        # Avoid adding duplicate handlers if re-initialized
        if not self.logger.handlers:
            formatter = logging.Formatter(
                "[%(asctime)s] [%(levelname)s] [%(name)s] - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )

            if console:
                console_handler = logging.StreamHandler(sys.stdout)
                console_handler.setFormatter(formatter)
                self.logger.addHandler(console_handler)

            if log_file:
                log_path = Path(log_file)
                if log_path.parent:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                file_handler = logging.FileHandler(log_path, encoding="utf-8")
                file_handler.setFormatter(formatter)
                self.logger.addHandler(file_handler)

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


def get_logger(name: str = "eval_engine") -> Logger:
    """Get a Logger wrapper instance for the specified module name."""
    return Logger(name=name)


# Default module logger instance
logger = get_logger("eval_engine")
