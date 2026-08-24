"""Persistent LRU cache for precomputed reference-image data (keypoints, pose features, and
optional gender/emotion/face-similarity/color attributes) - loading ~100+ reference paintings
means running YOLO pose+segmentation (and optionally DeepFace) on every one of them, which is
slow. Caching that to disk means only genuinely new or changed images pay that cost again.

Cache keys fold in the file's path, size, and mtime (so an edited or replaced image is treated
as new, never served stale) plus a signature of every `AppConfig` field that affects what gets
precomputed (so changing detection thresholds or toggling gender/emotion/face/color matching
also correctly invalidates old entries instead of silently reusing incompatible ones).
"""
from __future__ import annotations

import hashlib
import logging
import pickle
from collections import OrderedDict
from dataclasses import replace as dataclass_replace
from pathlib import Path

import cv2
import numpy as np

from .config import AppConfig
from .pose_similarity import PersonPose

logger = logging.getLogger(__name__)

DEFAULT_CACHE_DIR = Path(".cache") / "references"
DEFAULT_CAPACITY = 500

_INDEX_NAME = "index.pkl"


def _detection_signature(config: AppConfig) -> str:
    """Fingerprints every config field that affects precomputed per-image data."""
    parts = (
        config.pose_model_path,
        config.seg_model_path,
        config.detection_confidence_threshold,
        config.keypoint_confidence_threshold,
        config.mask_iou_threshold,
        config.match_gender,
        config.match_facial_expression,
        config.match_face_similarity,
        config.match_color,
        config.face_crop_margin_ratio,
        config.color_palette_size,
    )
    return hashlib.sha1(repr(parts).encode("utf-8")).hexdigest()[:12]


def _cache_key(path: Path, signature: str) -> str:
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{signature}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _compress_mask(mask: np.ndarray | None) -> bytes | None:
    """Segmentation masks are mostly-uniform regions, so PNG compresses them ~100x smaller than
    a raw boolean array - meaningful when caching hundreds of multi-person reference images."""
    if mask is None:
        return None
    encoded, buffer = cv2.imencode(".png", (mask.astype(np.uint8) * 255))
    return buffer.tobytes() if encoded else None


def _decompress_mask(data: bytes | None) -> np.ndarray | None:
    if data is None:
        return None
    decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    return decoded > 127 if decoded is not None else None


def _for_storage(poses: list[PersonPose]) -> list[PersonPose]:
    """A shallow copy of `poses` with each mask swapped for its compressed PNG bytes - only for
    the duration of pickling to disk, never exposed outside this module's get()/put() boundary."""
    return [dataclass_replace(pose, person=dataclass_replace(pose.person, mask=_compress_mask(pose.person.mask))) for pose in poses]


def _from_storage(poses: list[PersonPose]) -> list[PersonPose]:
    return [dataclass_replace(pose, person=dataclass_replace(pose.person, mask=_decompress_mask(pose.person.mask))) for pose in poses]


class ReferenceCache:
    """A disk-backed LRU cache: reference image path -> its precomputed `list[PersonPose]`.

    One small pickle file per cached image under `directory`, plus a lightweight index file
    tracking LRU order. `flush()` should be called once after a batch of `get`/`put` calls
    (e.g. at the end of `ReferenceLibrary.load`) to persist the index; it isn't written on every
    single access to avoid needless disk I/O per image.
    """

    def __init__(self, config: AppConfig, directory: Path = DEFAULT_CACHE_DIR, capacity: int = DEFAULT_CAPACITY):
        self._directory = directory
        self._capacity = capacity
        self._signature = _detection_signature(config)
        self._directory.mkdir(parents=True, exist_ok=True)
        self._order: OrderedDict[str, None] = self._load_index()
        self._dirty = False
        self.hits = 0
        self.misses = 0

    def get(self, path: Path) -> list[PersonPose] | None:
        key = _cache_key(path, self._signature)
        entry_path = self._entry_path(key)
        if not entry_path.exists():
            self.misses += 1
            return None
        try:
            with entry_path.open("rb") as handle:
                stored: list[PersonPose] = pickle.load(handle)
        except (OSError, pickle.PickleError, EOFError, AttributeError):
            logger.debug("Reference cache entry unreadable for %s; recomputing.", path, exc_info=True)
            self.misses += 1
            return None

        self._touch(key)
        self.hits += 1
        return _from_storage(stored)

    def put(self, path: Path, poses: list[PersonPose]) -> None:
        key = _cache_key(path, self._signature)
        try:
            with self._entry_path(key).open("wb") as handle:
                pickle.dump(_for_storage(poses), handle, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError:
            logger.debug("Could not write reference cache entry for %s.", path, exc_info=True)
            return

        self._touch(key)
        self._evict_if_needed()

    def flush(self) -> None:
        if self._dirty:
            self._save_index()
            self._dirty = False

    def _entry_path(self, key: str) -> Path:
        return self._directory / f"{key}.pkl"

    def _touch(self, key: str) -> None:
        self._order.pop(key, None)
        self._order[key] = None  # OrderedDict: re-inserting moves it to the most-recently-used end
        self._dirty = True

    def _evict_if_needed(self) -> None:
        while len(self._order) > self._capacity:
            oldest_key, _ = self._order.popitem(last=False)
            self._entry_path(oldest_key).unlink(missing_ok=True)

    def _load_index(self) -> "OrderedDict[str, None]":
        index_path = self._directory / _INDEX_NAME
        if not index_path.exists():
            return OrderedDict()
        try:
            with index_path.open("rb") as handle:
                data = pickle.load(handle)
        except (OSError, pickle.PickleError, EOFError):
            return OrderedDict()
        return data if isinstance(data, OrderedDict) else OrderedDict()

    def _save_index(self) -> None:
        try:
            with (self._directory / _INDEX_NAME).open("wb") as handle:
                pickle.dump(self._order, handle, protocol=pickle.HIGHEST_PROTOCOL)
        except OSError:
            logger.debug("Could not persist reference cache index.", exc_info=True)
