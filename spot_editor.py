from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from vision_monitor.models import ParkingSpot
from vision_monitor.parking import save_parking_spots
from vision_monitor.undistort import FrameUndistorter, load_undistort_config
from vision_monitor.utils import parse_input_source


@dataclass
class SpotEditorConfig:
    input_source: str
    output_path: str
    frame_index: int = 0
    window_name: str = "Spot Editor"
    undistort_config_path: str | None = None


class SpotEditor:
    def __init__(self, config: SpotEditorConfig) -> None:
        self.config = config
        self.points: list[tuple[int, int]] = []
        self.spots: list[ParkingSpot] = []
        self.frame: np.ndarray | None = None
        self.undistorter = None
        if config.undistort_config_path:
            self.undistorter = FrameUndistorter(load_undistort_config(config.undistort_config_path))

    def run(self) -> None:
        self.frame = self._load_frame()
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(self.config.window_name, self._handle_mouse)

        try:
            while True:
                canvas = self._render()
                cv2.imshow(self.config.window_name, canvas)
                key = cv2.waitKey(20) & 0xFF
                if key == 255:
                    continue
                if key in {ord("q"), 27}:
                    break
                if key == ord("u"):
                    if self.points:
                        self.points.pop()
                    continue
                if key == ord("d"):
                    if self.points:
                        self.points.clear()
                    elif self.spots:
                        self.spots.pop()
                    continue
                if key == ord("n"):
                    self._commit_current_spot()
                    continue
                if key == ord("s"):
                    self._commit_current_spot()
                    save_parking_spots(self.config.output_path, self.spots)
                    break
        finally:
            cv2.destroyWindow(self.config.window_name)

    def _load_frame(self) -> np.ndarray:
        capture = cv2.VideoCapture(parse_input_source(self.config.input_source))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open input source: {self.config.input_source}")

        try:
            target_index = max(0, self.config.frame_index)
            for _ in range(target_index):
                ok, _ = capture.read()
                if not ok:
                    raise RuntimeError(f"Could not read frame {self.config.frame_index} from input source")
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"Could not read frame {self.config.frame_index} from input source")
            if self.undistorter is not None:
                frame = self.undistorter.apply(frame)
            return frame
        finally:
            capture.release()

    def _handle_mouse(self, event: int, x: int, y: int, _flags: int, _userdata: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))

    def _commit_current_spot(self) -> None:
        if len(self.points) < 3:
            return
        spot_number = len(self.spots) + 1
        polygon = np.asarray(self.points, dtype=np.int32)
        self.spots.append(
            ParkingSpot(
                spot_id=f"spot_{spot_number:03d}",
                name=f"Spot {spot_number}",
                polygon=polygon,
            )
        )
        self.points.clear()

    def _render(self) -> np.ndarray:
        assert self.frame is not None
        canvas = self.frame.copy()

        for index, spot in enumerate(self.spots, start=1):
            cv2.polylines(canvas, [spot.polygon], isClosed=True, color=(0, 200, 0), thickness=2)
            cv2.putText(
                canvas,
                spot.name,
                tuple(spot.polygon[0]),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 200, 0),
                2,
                cv2.LINE_AA,
            )

        if self.points:
            current_polygon = np.asarray(self.points, dtype=np.int32)
            cv2.polylines(canvas, [current_polygon], isClosed=False, color=(0, 180, 255), thickness=2)
            for point in self.points:
                cv2.circle(canvas, point, 4, (0, 180, 255), thickness=-1)

        self._draw_help(canvas)
        return canvas

    def _draw_help(self, canvas: np.ndarray) -> None:
        instructions = [
            "LMB: add point",
            "n: save current spot",
            "u: undo point",
            "d: clear current / delete last spot",
            "s: save JSON and exit",
            "q: quit without saving",
        ]
        y = 24
        for line in instructions:
            cv2.putText(
                canvas,
                line,
                (16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            y += 24


def edit_spots(config: SpotEditorConfig) -> None:
    SpotEditor(config).run()
