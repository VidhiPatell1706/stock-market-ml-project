"""
Logging setup for the Stock Market ML Analytics Project.
-------------------------------------------------------
Configures synchronized console and file logging with standard timestamps,
log levels, and module origins for reproducible audit trails.
"""

import logging
import sys
from pathlib import Path
from src.config import BASE_DIR

LOG_FILE = BASE_DIR / "stock_market_ml.log"

def setup_logger(name: str = "stock_market_ml") -> logging.Logger:
    """
    Creates and configures a Python standard logger.

    Parameters:
    -----------
    name : str
        The logger hierarchy name.

    Returns:
    --------
    logging.Logger
        Configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid duplicate handlers if setup_logger is invoked multiple times
    if logger.hasHandlers():
        return logger

    logger.setLevel(logging.INFO)

    # Detailed formatter: Timestamp | Level | Module:Line | Message
    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s:%(funcName)s:%(lineno)d - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # Console Handler (Standard Output)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File Handler (Audit log file)
    try:
        file_handler = logging.FileHandler(LOG_FILE, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except Exception as e:
        print(f"Warning: Could not configure file logger to {LOG_FILE}: {e}")

    return logger

# Default logger instance
logger = setup_logger()
