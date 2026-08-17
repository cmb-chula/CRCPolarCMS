"""Centralized Loguru logging configuration."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from loguru import logger

logger.remove()

_level = os.environ.get("CRCPOLAR_LOG_LEVEL", "INFO").upper()
logger.add(
    sys.stderr,
    level=_level,
    format="<green>{time:HH:mm:ss}</green> | <level>{level:<7}</level> | "
    "<cyan>{module}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
    "<level>{message}</level>",
    colorize=True,
)

_file_sink_id = None


def configure_file_sink(output_dir: str | Path) -> None:
    """Add a rotating file sink writing to ``output_dir/pipeline.log``."""
    global _file_sink_id
    if _file_sink_id is not None:
        logger.remove(_file_sink_id)
    log_path = Path(output_dir) / "pipeline.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    _file_sink_id = logger.add(
        str(log_path),
        level="DEBUG",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level:<7} | {module}:{function}:{line} | {message}",
        rotation="50 MB",
    )
