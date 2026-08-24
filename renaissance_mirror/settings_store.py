"""Persists the curated subset of `AppConfig` the Settings screen edits, to a local `settings.json`.

Only the fields listed in `CURATED_FIELDS` round-trip through here - fine-grained thresholds and
weights stay CLI/config-only, to keep the Settings screen small and usable. `settings.json` lives
next to the project and is not meant to be committed (it's user/machine-specific).
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import AppConfig

logger = logging.getLogger(__name__)

SETTINGS_PATH = Path("settings.json")

# (field_name, value_type) - value_type is used to coerce values loaded back from JSON, since
# JSON round-trips Path as plain str and doesn't distinguish int/float as cleanly as Python.
CURATED_FIELDS: tuple[tuple[str, type], ...] = (
    ("camera_index", int),
    ("references_dir", Path),
    ("output_dir", Path),
    ("analysis_interval_seconds", float),
    ("mirror_preview", bool),
    ("collage_layout", str),
    ("refine_person_crops", bool),
    ("match_gender", bool),
    ("match_facial_expression", bool),
    ("match_face_similarity", bool),
    ("match_color", bool),
    ("device", str),
)


def config_to_settings(config: AppConfig) -> dict[str, Any]:
    """Extracts only the curated fields from `config`, JSON-friendly (Path -> str)."""
    values: dict[str, Any] = {}
    for name, field_type in CURATED_FIELDS:
        value = getattr(config, name)
        values[name] = str(value) if field_type is Path else value
    return values


def apply_settings(config: AppConfig, settings: dict[str, Any]) -> AppConfig:
    """Returns a copy of `config` with any recognized fields from `settings` applied."""
    from dataclasses import replace

    updates: dict[str, Any] = {}
    for name, field_type in CURATED_FIELDS:
        if name not in settings:
            continue
        raw = settings[name]
        try:
            updates[name] = field_type(raw) if field_type is not bool else bool(raw)
        except (TypeError, ValueError):
            logger.warning("Ignoring invalid setting %s=%r", name, raw)
    return replace(config, **updates)


def load_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    """Returns the previously saved settings dict, or {} if none exist / the file is unreadable."""
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError):
        logger.warning("Could not read %s; using defaults.", path, exc_info=True)
        return {}
    return data if isinstance(data, dict) else {}


def save_settings(values: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    try:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(values, handle, indent=2, ensure_ascii=False)
    except OSError:
        logger.warning("Could not write %s.", path, exc_info=True)
