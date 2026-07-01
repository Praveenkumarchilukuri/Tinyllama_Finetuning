"""
Logging utility for the TinyLlama fine-tuning pipeline.

Provides a configured logger with both console and file output,
colored formatting for terminal readability, and structured output
for log files.
"""

import os
import sys
import logging
from datetime import datetime


# ─── Color Codes for Terminal Output ────────────────────────────────────────

class Colors:
    """ANSI color codes for terminal output."""
    RESET = "\033[0m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    BOLD = "\033[1m"
    DIM = "\033[2m"


# ─── Colored Formatter ─────────────────────────────────────────────────────

class ColoredFormatter(logging.Formatter):
    """Custom formatter that adds colors based on log level."""

    LEVEL_COLORS = {
        logging.DEBUG: Colors.DIM,
        logging.INFO: Colors.GREEN,
        logging.WARNING: Colors.YELLOW,
        logging.ERROR: Colors.RED,
        logging.CRITICAL: Colors.RED + Colors.BOLD,
    }

    def format(self, record):
        # Add color to the level name
        color = self.LEVEL_COLORS.get(record.levelno, Colors.RESET)
        record.levelname = f"{color}{record.levelname:>8}{Colors.RESET}"

        # Add color to the logger name
        record.name = f"{Colors.CYAN}{record.name}{Colors.RESET}"

        return super().format(record)


# ─── Logger Setup ───────────────────────────────────────────────────────────

def get_logger(
    name: str,
    log_level: int = logging.INFO,
    log_to_file: bool = True,
    log_dir: str = None,
) -> logging.Logger:
    """Create and configure a logger instance.

    Args:
        name: Logger name (typically __name__ of the calling module).
        log_level: Minimum log level to capture (default: INFO).
        log_to_file: Whether to also write logs to a file.
        log_dir: Directory for log files. Defaults to project outputs/logs.

    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)

    # Prevent duplicate handlers if logger already exists
    if logger.handlers:
        return logger

    logger.setLevel(log_level)

    # ─── Console Handler (with colors) ──────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_format = ColoredFormatter(
        fmt="%(asctime)s │ %(levelname)s │ %(name)s │ %(message)s",
        datefmt="%H:%M:%S",
    )
    console_handler.setFormatter(console_format)
    logger.addHandler(console_handler)

    # ─── File Handler (plain text) ──────────────────────────────────────
    if log_to_file:
        if log_dir is None:
            # Default to project outputs/logs directory
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            log_dir = os.path.join(project_root, "outputs", "logs")

        os.makedirs(log_dir, exist_ok=True)

        log_filename = f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        file_handler = logging.FileHandler(
            os.path.join(log_dir, log_filename),
            encoding="utf-8",
        )
        file_handler.setLevel(logging.DEBUG)  # Capture everything in file
        file_format = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        file_handler.setFormatter(file_format)
        logger.addHandler(file_handler)

    return logger


# ─── Quick Test ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    log = get_logger("test_logger", log_to_file=False)
    log.debug("This is a debug message")
    log.info("This is an info message")
    log.warning("This is a warning message")
    log.error("This is an error message")
    log.critical("This is a critical message")
