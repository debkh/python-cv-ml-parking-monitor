python cli.py \
  --input ./data/x3_out.MP4 \
  --spot-config ./spots.json \
  --display \
  --device mps \
  --occupancy-confirm-seconds 3.0 \
  --occupancy-event-gap-seconds 2.0 \
  --bmw-classifier true \
  --bmw-classifier-model runs/bmw_classify/baseline_yolo11n_cls/weights/best.pt \
  --bmw-classifier-threshold 0.70 \
  --bmw-classifier-interval 20 
  # --undistort-config ./camera_calibration.8mp_102deg.heuristic.json