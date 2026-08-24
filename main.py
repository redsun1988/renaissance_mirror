"""Direct CLI entry point: `python main.py [flags]` starts the live camera app immediately.

For an interactive start menu (camera picker, batch photo processing, settings), use
`python menu.py` instead - this script stays a plain scriptable entry point.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from renaissance_mirror.app import RenaissanceMirrorApp
from renaissance_mirror.config import AppConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Renaissance Pose Mirror")

    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--frame-width", type=int, default=1280)
    parser.add_argument("--frame-height", type=int, default=720)
    parser.add_argument("--no-mirror", action="store_true", help="Disable the mirrored preview.")

    parser.add_argument("--pose-model", default="yolo11n-pose.pt")
    parser.add_argument("--seg-model", default="yolo11n-seg.pt")
    parser.add_argument("--device", default="auto", help="'auto', 'cpu', or a CUDA device string.")

    parser.add_argument("--detection-confidence", type=float, default=0.4)
    parser.add_argument("--keypoint-confidence", type=float, default=0.5)
    parser.add_argument("--analysis-interval", type=float, default=1.0)

    parser.add_argument("--no-match-gender", action="store_true")
    parser.add_argument("--no-match-emotion", action="store_true")
    parser.add_argument("--no-match-face", action="store_true")
    parser.add_argument("--no-match-color", action="store_true")

    parser.add_argument("--no-refine-crops", action="store_true", help="Disable zoom-and-refine person crops.")

    parser.add_argument("--collage-layout", choices=["horizontal", "vertical"], default="horizontal")
    parser.add_argument("--no-fit-preview", action="store_true", help="Never downscale the collage preview window.")

    parser.add_argument("--references-dir", type=Path, default=Path("references"))
    parser.add_argument("--output-dir", type=Path, default=Path("output"))

    parser.add_argument("--log-level", default="INFO")

    return parser.parse_args()


def build_config(args: argparse.Namespace) -> AppConfig:
    return AppConfig(
        camera_index=args.camera_index,
        frame_width=args.frame_width,
        frame_height=args.frame_height,
        mirror_preview=not args.no_mirror,
        pose_model_path=args.pose_model,
        seg_model_path=args.seg_model,
        device=args.device,
        detection_confidence_threshold=args.detection_confidence,
        keypoint_confidence_threshold=args.keypoint_confidence,
        analysis_interval_seconds=args.analysis_interval,
        match_gender=not args.no_match_gender,
        match_facial_expression=not args.no_match_emotion,
        match_face_similarity=not args.no_match_face,
        match_color=not args.no_match_color,
        refine_person_crops=not args.no_refine_crops,
        collage_layout=args.collage_layout,
        collage_fit_preview_to_screen=not args.no_fit_preview,
        references_dir=args.references_dir,
        output_dir=args.output_dir,
    )


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log_level, format="%(asctime)s %(levelname)-8s %(name)s: %(message)s")

    config = build_config(args)
    RenaissanceMirrorApp(config).run()


if __name__ == "__main__":
    main()
