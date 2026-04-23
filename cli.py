from __future__ import annotations

import argparse
import sys
from pathlib import Path


def _resize_scale(value: str) -> float:
    parsed = float(value)
    if parsed <= 0.0 or parsed > 1.0:
        raise argparse.ArgumentTypeError("--resize-scale must be between 0 and 1")
    return parsed


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be >= 1")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def _non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0.0:
        raise argparse.ArgumentTypeError("value must be >= 0")
    return parsed


def _bool_flag(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("value must be true/false")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Parking monitor MVP")
    parser.add_argument("--input", required=True, help="Video file path, RTSP URL, or camera index")
    parser.add_argument("--spot-config", required=True, help="Path to parking spots JSON")
    parser.add_argument("--draw-spots", action="store_true", help="Open an interactive spot drawing tool and save JSON")
    parser.add_argument(
        "--draw-frame-index",
        type=_non_negative_int,
        default=0,
        help="Frame index to use as the background when drawing spots",
    )
    parser.add_argument(
        "--event-log",
        default="output/occupancy_events.jsonl",
        help="JSONL log for spot occupancy events",
    )
    parser.add_argument(
        "--occupancy-snapshot-dir",
        default="output/spot_snapshots",
        help="Directory for occupancy event snapshots",
    )
    parser.add_argument(
        "--occupancy-confirm-seconds",
        type=_non_negative_float,
        default=3.0,
        help="How long a spot-state change must persist before it is treated as occupied or free",
    )
    parser.add_argument(
        "--occupancy-event-gap-seconds",
        type=_non_negative_float,
        default=2.0,
        help="Minimum gap between repeated occupancy events for the same spot",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Stop after this many frames")
    parser.add_argument(
        "--frame-stride",
        type=_positive_int,
        default=1,
        help="Run detection only on every N-th frame, for example 2 or 3",
    )
    parser.add_argument("--det-threshold", type=float, default=0.45, help="Detection threshold")
    parser.add_argument("--occupancy-threshold", type=float, default=0.20, help="Spot overlap threshold")
    parser.add_argument("--min-box-area", type=int, default=900, help="Ignore smaller detections")
    parser.add_argument(
        "--resize-scale",
        type=_resize_scale,
        default=1.0,
        help="Downscale frames before detection and motion analysis, for example 0.5",
    )
    parser.add_argument(
        "--torch-threads",
        type=_positive_int,
        default=None,
        help="Limit PyTorch CPU threads, for example 1 or 2",
    )
    parser.add_argument(
        "--undistort-config",
        default=None,
        help="Optional camera calibration JSON for lens distortion correction",
    )
    parser.add_argument(
        "--bmw-classifier",
        type=_bool_flag,
        default=False,
        help="Enable a second-stage BMW model classifier on stable vehicle tracks",
    )
    parser.add_argument(
        "--bmw-classifier-model",
        default="runs/bmw_classify/baseline_yolo11n_cls/weights/best.pt",
        help="Path to the trained BMW classification checkpoint",
    )
    parser.add_argument(
        "--bmw-classifier-threshold",
        type=_non_negative_float,
        default=0.60,
        help="Minimum classifier confidence before a BMW model label is accepted",
    )
    parser.add_argument(
        "--bmw-classifier-interval",
        type=_positive_int,
        default=15,
        help="Run BMW classification at most once every N processed frames for the same track",
    )
    parser.add_argument("--device", default="cpu", help="Torch device, for example cpu or mps")
    parser.add_argument("--display", action="store_true", help="Show live preview window")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    # Import the full pipeline lazily so --help works even before CV deps are installed.
    # Support both package execution (`python -m vision_monitor.cli`) and
    # direct script execution from the project directory (`python cli.py`).
    try:
        from vision_monitor.pipeline import PipelineConfig, run_pipeline
        from vision_monitor.spot_editor import SpotEditorConfig, edit_spots
    except ModuleNotFoundError as exc:
        if exc.name != "vision_monitor":
            raise
        project_parent = Path(__file__).resolve().parent.parent
        if str(project_parent) not in sys.path:
            sys.path.insert(0, str(project_parent))
        from vision_monitor.pipeline import PipelineConfig, run_pipeline
        from vision_monitor.spot_editor import SpotEditorConfig, edit_spots

    if args.draw_spots:
        edit_spots(
            SpotEditorConfig(
                input_source=args.input,
                output_path=args.spot_config,
                frame_index=args.draw_frame_index,
                undistort_config_path=args.undistort_config,
            )
        )
        return

    config = PipelineConfig(
        input_source=args.input,
        spot_config_path=args.spot_config,
        event_log_path=args.event_log,
        occupancy_snapshot_dir=args.occupancy_snapshot_dir,
        occupancy_confirm_seconds=args.occupancy_confirm_seconds,
        occupancy_event_gap_seconds=args.occupancy_event_gap_seconds,
        max_frames=args.max_frames,
        frame_stride=args.frame_stride,
        detector_threshold=args.det_threshold,
        occupancy_threshold=args.occupancy_threshold,
        min_box_area=args.min_box_area,
        resize_scale=args.resize_scale,
        torch_threads=args.torch_threads,
        undistort_config_path=args.undistort_config,
        bmw_classifier_enabled=args.bmw_classifier,
        bmw_classifier_model_path=args.bmw_classifier_model,
        bmw_classifier_threshold=args.bmw_classifier_threshold,
        bmw_classifier_interval=args.bmw_classifier_interval,
        display=args.display,
        device=args.device,
    )
    run_pipeline(config)


if __name__ == "__main__":
    main()
