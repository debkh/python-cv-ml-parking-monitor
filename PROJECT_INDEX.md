# Vision Monitor Project Index

## Purpose

`vision_monitor` is a Python MVP for fixed-camera parking monitoring. It processes a video stream, detects objects with an Ultralytics YOLO detector, tracks them across frames, infers parking spot occupancy, computes anomaly scores, logs spot-occupancy events, and can export annotated occupancy clips.

## Entry Point

- `cli.py`: CLI for configuring and starting the pipeline.
- Main runtime path:
  1. Parse CLI args.
  2. Build `PipelineConfig`.
  3. Call `vision_monitor.pipeline.run_pipeline`.

## Runtime Flow

Per frame, the system runs this sequence:

1. `detector.detect(frame)`
2. `tracker.update(detections)`
3. `infer_parking_statuses(spots, tracks)`
4. `compute_anomaly(...)`
5. `event_logger.log_frame(frame_result)`
6. Draw overlays, optionally write video, optionally export anomaly clips

This orchestration lives in `pipeline.py`.

## Module Map

- `pipeline.py`
  Coordinates the full application loop, overlay rendering, occupancy event logging, and snapshot export.

- `cli.py`
  Defines the CLI surface:
  `--input`, `--spot-config`, `--draw-spots`, `--draw-frame-index`, `--event-log`, `--occupancy-snapshot-dir`, `--max-frames`, `--frame-stride`, `--det-threshold`, `--occupancy-threshold`, `--min-box-area`, `--resize-scale`, `--torch-threads`, `--device`, `--display`.

- `detector.py`
  Wraps Ultralytics YOLO object detection and converts predictions to the local `Detection` dataclass.

  Produces `Detection` objects after score filtering, bounding-box clipping, and minimum-area filtering.

- `tracking.py`
  Implements a simple centroid tracker with greedy distance matching per label.
  Tracks maintain:
  - identity
  - hit/miss counters
  - instantaneous velocity
  - `stable` state after a minimum number of hits

- `parking.py`
  Loads and saves parking polygons as JSON and infers occupancy by intersecting each spot polygon with tracked vehicle boxes.
  Occupancy is based on the best overlap above `occupancy_threshold`.

- `spot_editor.py`
  Interactive OpenCV-based spot drawing tool for creating `spots.json` directly on top of a video frame.

- `anomaly.py`
  Computes anomaly score only from unknown object labels.

- `events.py`
  Detects `free -> occupied` and `occupied -> free` transitions, logs JSONL occupancy events, and saves one annotated snapshot per confirmed state change.

- `models.py`
  Shared dataclasses:
  - `Detection`
  - `TrackedObject`
  - `ParkingSpot`
  - `ParkingStatus`
  - `FrameAnomaly`
  - `FrameResult`

- `__init__.py`
  Package marker and short package description.

## External Dependencies

The code expects these major libraries to be available:

- `opencv-python` / `cv2`
- `numpy`
- `torch`
- `ultralytics`
- `Pillow`

No dependency manifest is present in the current folder.

## Input / Output Contracts

- Input video source:
  - local video path
  - RTSP URL
  - camera index as a digit string

- Parking spot config:
  JSON file with a top-level `spots` array. Each item is expected to have:
  - `id`
  - `name`
  - `polygon` as point coordinates

- Event log output:
  JSONL file containing spot occupancy/deoccupancy events with the frame index and exported snapshot path.

- Optional outputs:
  - occupancy event JPG snapshots

## Current Heuristics

- Detector model defaults to `yolo11s.pt`
- Detector threshold defaults to `0.45`
- Parking occupancy threshold defaults to `0.20`
- Minimum box area defaults to `900`
- Track becomes stable after `3` hits
- Track is dropped after `12` misses

## Notable Gaps

- No tests found in this workspace
- No README or setup file found in this workspace
- No sample parking spot config or sample media found in this workspace
- This folder is not currently a git repository

## Quick Start Sketch

Typical execution shape:

```bash
python -m vision_monitor.cli \
  --input path/to/video.mp4 \
  --spot-config path/to/spots.json \
  --event-log output/events.jsonl
```