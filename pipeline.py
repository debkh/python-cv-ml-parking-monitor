from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from vision_monitor.anomaly import compute_anomaly
from vision_monitor.classifier import BMWClassifier, BMWClassifierConfig
from vision_monitor.detector import DetectorConfig, YOLODetector
from vision_monitor.events import OccupancyEventRecorder
from vision_monitor.models import Detection, FrameResult
from vision_monitor.parking import infer_parking_statuses, load_parking_spots
from vision_monitor.tracking import CentroidTracker, TrackerConfig
from vision_monitor.undistort import FrameUndistorter, load_undistort_config
from vision_monitor.utils import parse_input_source


@dataclass
class PipelineConfig:
    input_source: str
    spot_config_path: str
    event_log_path: str = "output/occupancy_events.jsonl"
    occupancy_snapshot_dir: str = "output/spot_snapshots"
    occupancy_confirm_seconds: float = 3.0
    occupancy_event_gap_seconds: float = 2.0
    max_frames: int | None = None
    frame_stride: int = 1
    detector_threshold: float = 0.45
    occupancy_threshold: float = 0.20
    min_box_area: int = 900
    resize_scale: float = 1.0
    torch_threads: int | None = None
    undistort_config_path: str | None = None
    bmw_classifier_enabled: bool = False
    bmw_classifier_model_path: str = "runs/bmw_classify/baseline_yolo11n_cls/weights/best.pt"
    bmw_classifier_threshold: float = 0.60
    bmw_classifier_interval: int = 15
    display: bool = False
    device: str = "cpu"


def _annotate_frame(
    frame: np.ndarray,
    frame_result: FrameResult,
    parking_spots,
    display_fps: float,
    stage_timings_ms: dict[str, float],
) -> np.ndarray:
    annotated = frame.copy()
    active_blue = (255, 120, 40)

    def draw_text_badge(
        image: np.ndarray,
        text: str,
        origin: tuple[int, int],
        accent_color: tuple[int, int, int],
        background_color: tuple[int, int, int] = (18, 18, 18),
        font_scale: float = 0.9,
        thickness: int = 2,
    ) -> None:
        font = cv2.FONT_HERSHEY_SIMPLEX
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        x, y = origin
        box_x1 = max(0, x - 8)
        box_y1 = max(0, y - text_height - baseline - 8)
        box_x2 = min(image.shape[1] - 1, x + text_width + 8)
        box_y2 = min(image.shape[0] - 1, y + baseline + 6)
        cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), background_color, -1)
        cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), accent_color, 1)
        cv2.putText(
            image,
            text,
            (x, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness + 2,
            cv2.LINE_AA,
        )
        cv2.putText(
            image,
            text,
            (x, y),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )

    for spot, status in zip(parking_spots, frame_result.parking_statuses):
        color = active_blue if status.occupied else (0, 180, 255)
        cv2.polylines(annotated, [spot.polygon], isClosed=True, color=color, thickness=2)
        label = f"{status.name}: {'occupied' if status.occupied else 'free'}"
        draw_text_badge(
            annotated,
            label,
            (int(spot.polygon[0][0]), int(spot.polygon[0][1])),
            color,
        )

    for track in frame_result.tracks:
        x1, y1, x2, y2 = track.box
        color = active_blue if track.stable else (0, 180, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        text = f"#{track.track_id} {track.label} {track.score:.2f}"
        if track.classified_label is not None and track.classified_score is not None:
            text += f" | {track.classified_label} {track.classified_score:.2f}"
        draw_text_badge(
            annotated,
            text,
            (x1, max(24, y1 - 8)),
            color,
        )

    anomaly_text = f"anomaly={frame_result.anomaly.score:.2f}"
    if frame_result.anomaly.reasons:
        anomaly_text += f" ({', '.join(frame_result.anomaly.reasons)})"
    cv2.putText(
        annotated,
        anomaly_text,
        (20, 32),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 255) if frame_result.anomaly.score >= 0.65 else (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        f"fps={display_fps:.1f}",
        (20, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    timing_text = " ".join(f"{name}={value:.1f}ms" for name, value in stage_timings_ms.items())
    cv2.putText(
        annotated,
        timing_text,
        (20, max(40, frame.shape[0] - 24)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 0, 0),
        2,
        cv2.LINE_AA,
    )
    return annotated


def _resize_frame(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return frame
    height, width = frame.shape[:2]
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_AREA)


def _scale_detections(
    detections: list[Detection],
    scale_x: float,
    scale_y: float,
    frame_shape: tuple[int, int, int],
) -> list[Detection]:
    height, width = frame_shape[:2]
    scaled_detections: list[Detection] = []
    for detection in detections:
        x1, y1, x2, y2 = detection.box
        scaled_box = (
            max(0, min(width - 1, int(round(x1 * scale_x)))),
            max(0, min(height - 1, int(round(y1 * scale_y)))),
            max(0, min(width - 1, int(round(x2 * scale_x)))),
            max(0, min(height - 1, int(round(y2 * scale_y)))),
        )
        if scaled_box[2] <= scaled_box[0] or scaled_box[3] <= scaled_box[1]:
            continue
        scaled_detections.append(
            Detection(
                label=detection.label,
                score=detection.score,
                box=scaled_box,
            )
        )
    return scaled_detections


def run_pipeline(config: PipelineConfig) -> None:
    if config.torch_threads is not None:
        import torch

        torch.set_num_threads(config.torch_threads)

    parking_spots = load_parking_spots(config.spot_config_path)
    detector = YOLODetector(
        DetectorConfig(
            threshold=config.detector_threshold,
            min_box_area=config.min_box_area,
            device=config.device,
        )
    )
    tracker = CentroidTracker(TrackerConfig())
    undistorter = None
    if config.undistort_config_path:
        undistorter = FrameUndistorter(load_undistort_config(config.undistort_config_path))
    bmw_classifier = None
    if config.bmw_classifier_enabled:
        bmw_classifier = BMWClassifier(
            BMWClassifierConfig(
                model_path=config.bmw_classifier_model_path,
                device=config.device,
                confidence_threshold=config.bmw_classifier_threshold,
            )
        )

    capture = cv2.VideoCapture(parse_input_source(config.input_source))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open input source: {config.input_source}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    if fps <= 1.0 or np.isnan(fps):
        fps = 15.0
    processed_fps = fps / max(config.frame_stride, 1)
    occupancy_confirm_frames = max(1, int(round(config.occupancy_confirm_seconds * processed_fps)))

    occupancy_event_recorder = OccupancyEventRecorder(
        event_log_path=config.event_log_path,
        snapshot_dir=config.occupancy_snapshot_dir,
        confirm_frames=occupancy_confirm_frames,
        min_event_gap_frames=int(round(config.occupancy_event_gap_seconds * fps)),
    )

    frame_index = 0
    last_annotated: np.ndarray | None = None
    smoothed_fps = 0.0
    try:
        while True:
            frame_started_at = time.perf_counter()
            ok, frame = capture.read()
            if not ok:
                break
            if undistorter is not None:
                frame = undistorter.apply(frame)

            should_process = frame_index % config.frame_stride == 0
            if not should_process:
                annotated = last_annotated if last_annotated is not None else frame
                if config.display:
                    cv2.imshow("Parking Monitor", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_index += 1
                if config.max_frames is not None and frame_index >= config.max_frames:
                    break
                continue

            processing_frame = _resize_frame(frame, config.resize_scale)

            # Keep the per-frame flow explicit: detect -> track -> parking -> anomaly -> log.
            detect_started_at = time.perf_counter()
            detections = detector.detect(processing_frame)
            detect_elapsed_ms = (time.perf_counter() - detect_started_at) * 1000.0

            resize_elapsed_ms = 0.0
            if processing_frame is not frame:
                resize_started_at = time.perf_counter()
                scale_x = frame.shape[1] / processing_frame.shape[1]
                scale_y = frame.shape[0] / processing_frame.shape[0]
                detections = _scale_detections(detections, scale_x, scale_y, frame.shape)
                resize_elapsed_ms = (time.perf_counter() - resize_started_at) * 1000.0

            track_started_at = time.perf_counter()
            tracks = tracker.update(detections)
            track_elapsed_ms = (time.perf_counter() - track_started_at) * 1000.0

            parking_started_at = time.perf_counter()
            parking_statuses = infer_parking_statuses(
                parking_spots,
                tracks,
                occupancy_threshold=config.occupancy_threshold,
            )
            parking_elapsed_ms = (time.perf_counter() - parking_started_at) * 1000.0

            classify_elapsed_ms = 0.0
            if bmw_classifier is not None:
                classify_started_at = time.perf_counter()
                tracks_by_id = {track.track_id: track for track in tracks}
                spot_track_ids = {
                    status.occupant_track_id
                    for status in parking_statuses
                    if status.occupied and status.occupant_track_id is not None
                }
                for track_id in spot_track_ids:
                    track = tracks_by_id.get(track_id)
                    if track is None or track.label != "car":
                        continue
                    if (
                        track.classified_label is not None
                        and track.last_classified_frame >= 0
                        and frame_index - track.last_classified_frame < config.bmw_classifier_interval
                    ):
                        continue

                    predicted_label, predicted_score = bmw_classifier.predict(frame, track.box)
                    track.last_classified_frame = frame_index
                    if predicted_label is not None:
                        track.classified_label = predicted_label
                        track.classified_score = predicted_score
                classify_elapsed_ms = (time.perf_counter() - classify_started_at) * 1000.0

            anomaly_started_at = time.perf_counter()
            anomaly = compute_anomaly(detections)
            anomaly_elapsed_ms = (time.perf_counter() - anomaly_started_at) * 1000.0
            frame_result = FrameResult(
                frame_index=frame_index,
                detections=detections,
                tracks=tracks,
                parking_statuses=parking_statuses,
                anomaly=anomaly,
            )

            elapsed = max(time.perf_counter() - frame_started_at, 1e-6)
            instant_fps = 1.0 / elapsed
            if smoothed_fps <= 0.0:
                smoothed_fps = instant_fps
            else:
                smoothed_fps = (smoothed_fps * 0.85) + (instant_fps * 0.15)

            stage_timings_ms = {
                "detect": detect_elapsed_ms,
                "scale": resize_elapsed_ms,
                "track": track_elapsed_ms,
                "cls": classify_elapsed_ms,
                "park": parking_elapsed_ms,
                "anom": anomaly_elapsed_ms,
                "frame": elapsed * 1000.0,
            }
            annotated = _annotate_frame(
                frame,
                frame_result,
                parking_spots,
                smoothed_fps,
                stage_timings_ms,
            )
            last_annotated = annotated
            occupancy_event_recorder.process_frame(
                frame_index=frame_index,
                parking_statuses=parking_statuses,
                annotated_frame=annotated,
            )

            if config.display:
                cv2.imshow("Parking Monitor", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_index += 1
            if config.max_frames is not None and frame_index >= config.max_frames:
                break
    finally:
        capture.release()
        occupancy_event_recorder.close()
        if config.display:
            cv2.destroyAllWindows()
