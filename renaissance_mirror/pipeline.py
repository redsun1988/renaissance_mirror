"""Builds the full detect -> match -> collage component graph from an `AppConfig`.

Shared by the live camera app (`app.RenaissanceMirrorApp`, which additionally wraps a
`BackgroundAnalyzer` around it for threaded real-time use) and batch photo processing
(`batch_processor.BatchProcessor`, which calls these components directly since there's no
camera-loop cadence to manage).
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass

from .collage import CollageBuilder
from .color_palette import ColorPaletteExtractor
from .config import AppConfig
from .contour_painter import ContourPainter
from .face_attributes import FaceAttributeExtractor
from .person_attributes import PersonAttributeExtractor
from .person_refiner import PersonRefiner
from .pose_model import InstanceSegmenter, PersonDetector, PoseEstimator
from .pose_similarity import PoseComparator, PoseFeatureExtractor
from .reference_cache import ReferenceCache
from .reference_library import ReferenceLibrary

logger = logging.getLogger(__name__)


@dataclass
class Pipeline:
    """Every component needed to detect people, match them to a reference, and build a collage."""

    detector: PersonDetector
    feature_extractor: PoseFeatureExtractor
    attribute_extractor: PersonAttributeExtractor
    comparator: PoseComparator
    reference_library: ReferenceLibrary
    refiner: PersonRefiner | None
    contour_painter: ContourPainter
    collage_builder: CollageBuilder


def build_pipeline(config: AppConfig, log: Callable[[str], None] | None = None) -> Pipeline:
    """Constructs the full pipeline. `log` (if given) receives human-readable progress lines,
    in addition to the usual `logging` calls - handy for a UI that wants to show live status
    (e.g. a Textual worker updating a loading screen) without needing a logging handler.
    """

    def announce(message: str, *args: object) -> None:
        logger.info(message, *args)
        if log is not None:
            log(message % args if args else message)

    device = config.resolve_device()
    announce("Using inference device: %s", device)

    pose_estimator = PoseEstimator(config.pose_model_path, device, config.detection_confidence_threshold)
    segmenter = InstanceSegmenter(config.seg_model_path, device, config.detection_confidence_threshold)
    detector = PersonDetector(pose_estimator, segmenter, config.mask_iou_threshold)
    feature_extractor = PoseFeatureExtractor(config.keypoint_confidence_threshold)

    face_attribute_extractor = FaceAttributeExtractor(
        compute_gender=config.match_gender,
        compute_emotion=config.match_facial_expression,
        compute_face_similarity=config.match_face_similarity,
        confidence_threshold=config.keypoint_confidence_threshold,
        face_margin_ratio=config.face_crop_margin_ratio,
    )
    if config.match_gender or config.match_facial_expression or config.match_face_similarity:
        if face_attribute_extractor.enabled:
            announce(
                "Gender/emotion/face-similarity matching enabled (gender=%s, emotion=%s, face=%s).",
                config.match_gender,
                config.match_facial_expression,
                config.match_face_similarity,
            )
        else:
            announce(
                "Gender/emotion/face-similarity matching requested but the 'deepface' package isn't "
                "installed; running pose-only. Install with: pip install deepface"
            )

    color_extractor = ColorPaletteExtractor(palette_size=config.color_palette_size) if config.match_color else None
    attribute_extractor = PersonAttributeExtractor(face_attribute_extractor, color_extractor)

    comparator = PoseComparator(
        config.max_angle_difference_deg,
        config.reference_count_penalty_weight,
        match_gender=config.match_gender,
        match_facial_expression=config.match_facial_expression,
        match_face_similarity=config.match_face_similarity,
        match_color=config.match_color,
        pose_weight=config.pose_match_weight,
        gender_weight=config.gender_match_weight,
        emotion_weight=config.emotion_match_weight,
        face_similarity_weight=config.face_similarity_match_weight,
        color_weight=config.color_match_weight,
    )

    announce("Loading reference images from %s ...", config.references_dir)
    cache = ReferenceCache(config, directory=config.reference_cache_dir, capacity=config.reference_cache_capacity)
    reference_library = ReferenceLibrary.load(
        config.references_dir, detector, feature_extractor, attribute_extractor, cache=cache
    )
    announce("Reference cache: %d hit(s), %d miss(es).", cache.hits, cache.misses)
    if reference_library.is_empty:
        announce(
            "No usable reference images found in %s - add Renaissance-era images there and restart.",
            config.references_dir,
        )
    else:
        announce("Loaded %d reference image(s).", len(reference_library))

    refiner = None
    if config.refine_person_crops:
        refiner = PersonRefiner(
            detector,
            margin_ratio=config.crop_refine_margin_ratio,
            target_size=config.crop_refine_target_size,
            min_match_iou=config.crop_refine_min_match_iou,
        )

    return Pipeline(
        detector=detector,
        feature_extractor=feature_extractor,
        attribute_extractor=attribute_extractor,
        comparator=comparator,
        reference_library=reference_library,
        refiner=refiner,
        contour_painter=ContourPainter(config),
        collage_builder=CollageBuilder(config),
    )
