# Vision Monitor

Vision Monitor is a fixed-camera parking monitoring project written in Python.  
It was built as a practical computer vision prototype for detecting vehicles, tracking them across frames, monitoring parking spot occupancy, and logging confirmed occupancy events with visual evidence.

The current version focuses on a single-camera workflow and is designed to be easy to inspect, modify, and extend. In addition to parking occupancy detection, the project also supports an optional second-stage BMW model classifier trained on a separate image classification dataset.

## Project Goal

The main objective of the project is to process a parking video stream and answer three practical questions:

- Which objects are visible in the scene?
- Which parking spots are occupied or free?
- When did a parking spot change its state?

To support this, the pipeline combines object detection, lightweight tracking, parking spot geometry, event confirmation logic, and visual overlays in a single runtime flow.

## Main Features

- vehicle detection using Ultralytics YOLO
- centroid-based object tracking for fixed-camera scenes
- polygon-based parking spot occupancy inference
- event logging for `free -> occupied` and `occupied -> free` transitions
- snapshot export for confirmed occupancy events
- interactive parking spot editor
- optional BMW model classification for vehicles that occupy a parking spot
- optional lens distortion correction using OpenCV calibration parameters

## System Overview

The processing pipeline follows this sequence:

1. Read a frame from a video file, RTSP stream, or camera.
2. Optionally apply lens undistortion.
3. Detect objects in the frame.
4. Track detections across frames.
5. Infer parking spot occupancy from polygon-box overlap.
6. Optionally classify the BMW model of a parked car.
7. Compute a lightweight anomaly score from unknown labels.
8. Confirm occupancy changes over time and write JSONL event logs.
9. Save an annotated snapshot for each confirmed event.
10. Display the annotated frame in a live preview window.

## Current Model Choices

- Detector: `YOLO11s`
- Optional BMW classifier: `YOLO11n-cls` fine-tuned on a cleaned BMW image dataset

The detector is used for localizing vehicles in the scene.  
The classifier is only applied to cars that actually occupy a parking spot, which keeps the additional runtime overhead relatively small.

## Installation

### 1. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Optional notebook dependencies

If you want to inspect datasets in Jupyter notebooks:

```bash
pip install pandas matplotlib notebook ipykernel
```

## Input Data

The project expects three main inputs:

### 1. Video source

This can be:

- a local video file
- an RTSP stream
- a camera index such as `0`

### 2. Parking spot configuration

Parking spots are stored in a JSON file with this structure:

```json
{
  "spots": [
    {
      "id": "spot_001",
      "name": "Spot 1",
      "polygon": [[100, 200], [220, 200], [220, 320], [100, 320]]
    }
  ]
}
```

A template file is provided in [spots.template.json](/Users/dmytro/Projects/python/vision_monitor/spots.template.json).

### 3. Optional camera calibration

If the camera has visible wide-angle distortion, the pipeline can apply undistortion using a calibration JSON file.

Two files are included:

- [camera_calibration.template.json](/Users/dmytro/Projects/python/vision_monitor/camera_calibration.template.json)
- [camera_calibration.8mp_102deg.heuristic.json](/Users/dmytro/Projects/python/vision_monitor/camera_calibration.8mp_102deg.heuristic.json)

The heuristic file is only a starting point. For accurate geometry, the camera should be calibrated properly.

## Running the Project

### Basic live preview

```bash
source .venv/bin/activate
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --display \
  --device mps
```

### With occupancy event snapshots

```bash
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --display \
  --device mps \
  --occupancy-confirm-seconds 3.0 \
  --occupancy-event-gap-seconds 2.0
```

### With lens undistortion

```bash
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --display \
  --device mps \
  --undistort-config ./camera_calibration.8mp_102deg.heuristic.json
```

### With BMW model classification

```bash
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --display \
  --device mps \
  --bmw-classifier true \
  --bmw-classifier-model runs/bmw_classify/baseline_yolo11n_cls/weights/best.pt \
  --bmw-classifier-threshold 0.70 \
  --bmw-classifier-interval 20
```

## Drawing Parking Spots

The project includes an interactive spot editor:

```bash
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --draw-spots
```

Useful controls:

- left mouse button: add point
- `n`: save current spot
- `u`: undo last point
- `d`: clear current spot or delete last saved spot
- `s`: save and exit
- `q`: exit without saving

If you use lens undistortion in the main pipeline, it is recommended to draw spots on the undistorted frame as well:

```bash
python cli.py \
  --input ./data/x3_in.MP4 \
  --spot-config ./spots.json \
  --draw-spots \
  --undistort-config ./camera_calibration.8mp_102deg.heuristic.json
```

## Event Logging

Confirmed occupancy changes are written to a JSONL log.  
Each line represents one event and includes information such as:

- event type
- frame index
- spot identifier
- track identifier
- detected vehicle label
- optional BMW model label
- overlap ratio
- snapshot path

Snapshots are saved into the output directory specified by `--occupancy-snapshot-dir`.

## BMW Classification Workflow

The BMW model classifier is a separate stage and is not used for every object in the frame.

The logic is:

1. Detect all objects.
2. Track them over time.
3. Find which tracks actually occupy a parking spot.
4. If the occupant is a stable `car`, crop that vehicle and run the classifier.

This makes the classification stage cheaper and more relevant, because it only runs on parked cars instead of every passing vehicle.

## Dataset Preparation and Training

The repository also contains helper scripts for preparing and training a BMW classification model.

### Dataset audit notebook

[bmw_dataset_audit.ipynb](/Users/dmytro/Projects/python/vision_monitor/notebooks/bmw_dataset_audit.ipynb)

This notebook helps inspect:

- class distribution
- image sizes and formats
- broken files
- exact duplicates
- possible near-duplicates

### Dataset cleaning and split

[prepare_bmw_classification_dataset.py](/Users/dmytro/Projects/python/vision_monitor/tools/prepare_bmw_classification_dataset.py)

This script:

- removes broken files
- removes exact duplicates
- creates a cleaned `train / val / test` split
- writes a manifest and a report

Example:

```bash
python tools/prepare_bmw_classification_dataset.py
```

### Baseline classifier training

[train_bmw_classifier.py](/Users/dmytro/Projects/python/vision_monitor/tools/train_bmw_classifier.py)

Example:

```bash
python tools/train_bmw_classifier.py \
  --data data/bmw_image_dataset_v2/processed/classification \
  --model yolo11n-cls.pt \
  --epochs 40 \
  --imgsz 224 \
  --batch 32 \
  --device mps \
  --test-after-train
```

## Project Structure

```text
vision_monitor/
├── cli.py
├── pipeline.py
├── detector.py
├── tracking.py
├── parking.py
├── events.py
├── classifier.py
├── undistort.py
├── spot_editor.py
├── models.py
├── tools/
├── notebooks/
├── requirements.txt
└── start.sh
```

## Limitations

This is still a project prototype, so several limitations should be kept in mind:

- the tracker is intentionally simple and may struggle with heavy occlusion
- occupancy depends on polygon-box overlap, so spot geometry matters a lot
- the BMW classifier was trained on image data that may differ from real parking camera footage
- wide-angle correction is only as accurate as the calibration file
- the anomaly module is currently minimal and based only on unknown labels

## Notes for Reproducibility

- local datasets, outputs, checkpoints, and virtual environments are ignored by Git
- `spots.json` and `camera_calibration.json` are treated as local configuration files
- template files are kept in the repository to make the project reproducible

## Author's Note

This project was developed as a practical computer vision coursework-style system rather than as a polished production product.  
The emphasis was placed on clear pipeline logic, inspectable intermediate results, and the ability to extend the system step by step.
