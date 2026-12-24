#!/usr/bin/env python3
"""
Detect ArUco 4x4 marker boards with the laptop camera.

Every frame is searched for markers from a 4x4 ArUco dictionary.  Markers are
then grouped into boards (from a JSON board file or from --grid), and when a
board is visible its pose (position + orientation relative to the camera) is
estimated with solvePnP.

Examples
--------
  # Just show every 4x4 marker the camera sees
  ./detect_boards.py

  # A series of 3 boards, each a 2x2 grid with consecutive IDs
  # (board 0 = IDs 0-3, board 1 = IDs 4-7, board 2 = IDs 8-11)
  ./detect_boards.py --grid 2x2 --num-boards 3 --marker-length 0.05 --marker-sep 0.01

  # Board layouts from a JSON file (see boards_example.json)
  ./detect_boards.py --boards boards_example.json --calib camera_calib.npz

  # Run on a still image instead of the camera
  ./detect_boards.py --image photo.jpg --grid 2x2 --num-boards 3

Keys in the window:  q / Esc = quit,  s = save snapshot,  p = toggle pose axes
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

aruco = cv2.aruco

DICTS = {
    "4X4_50": aruco.DICT_4X4_50,
    "4X4_100": aruco.DICT_4X4_100,
    "4X4_250": aruco.DICT_4X4_250,
    "4X4_1000": aruco.DICT_4X4_1000,
}


# --------------------------------------------------------------------------
# OpenCV version compatibility (the ArUco API changed in OpenCV 4.7)
# --------------------------------------------------------------------------
class MarkerDetector:
    def __init__(self, dict_name: str, refine: bool = True):
        self.dictionary = aruco.getPredefinedDictionary(DICTS[dict_name])
        if hasattr(aruco, "DetectorParameters_create"):  # OpenCV <= 4.6
            params = aruco.DetectorParameters_create()
        else:
            params = aruco.DetectorParameters()
        if refine:
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
        self.params = params
        self._detector = None
        if hasattr(aruco, "ArucoDetector"):  # OpenCV >= 4.7
            self._detector = aruco.ArucoDetector(self.dictionary, params)

    def detect(self, gray):
        if self._detector is not None:
            corners, ids, rejected = self._detector.detectMarkers(gray)
        else:
            corners, ids, rejected = aruco.detectMarkers(
                gray, self.dictionary, parameters=self.params)
        return corners, ids, rejected


# --------------------------------------------------------------------------
# Board model
# --------------------------------------------------------------------------
@dataclass
class Board:
    """A planar grid of markers.

    Marker IDs are laid out row-major starting at the top-left marker
    (the same layout OpenCV's GridBoard uses).  Board coordinates: origin at
    the bottom-left corner of the bottom-left marker, X to the right, Y up,
    Z out of the board toward the viewer.  Units are whatever marker_length
    is given in (e.g. metres).
    """
    name: str
    rows: int
    cols: int
    ids: list
    marker_length: float = 1.0
    marker_sep: float = 0.2
    obj_points: dict = field(default_factory=dict)  # id -> (4,3) corners

    def __post_init__(self):
        if len(self.ids) != self.rows * self.cols:
            raise ValueError(
                f"board {self.name}: {len(self.ids)} ids given but grid is "
                f"{self.rows}x{self.cols}")
        L, S = self.marker_length, self.marker_sep
        for k, mid in enumerate(self.ids):
            r, c = divmod(k, self.cols)
            x0 = c * (L + S)
            y_top = (self.rows - 1 - r) * (L + S) + L
            # Same corner order ArUco reports: TL, TR, BR, BL
            self.obj_points[int(mid)] = np.array([
                [x0, y_top, 0.0],
                [x0 + L, y_top, 0.0],
                [x0 + L, y_top - L, 0.0],
                [x0, y_top - L, 0.0],
            ], dtype=np.float32)

    @property
    def width(self):
        return self.cols * self.marker_length + (self.cols - 1) * self.marker_sep

    @property
    def height(self):
        return self.rows * self.marker_length + (self.rows - 1) * self.marker_sep


def boards_from_grid(spec: str, num_boards: int, first_id: int,
                     length: float, sep: float):
    rows, cols = (int(v) for v in spec.lower().split("x"))
    n = rows * cols
    return [Board(name=f"board{b}", rows=rows, cols=cols,
                  ids=list(range(first_id + b * n, first_id + (b + 1) * n)),
                  marker_length=length, marker_sep=sep)
            for b in range(num_boards)]


def boards_from_json(path: str, default_length: float, default_sep: float):
    with open(path) as f:
        data = json.load(f)
    boards = []
    for i, b in enumerate(data["boards"]):
        rows, cols = int(b["rows"]), int(b["cols"])
        if "ids" in b:
            ids = [int(x) for x in b["ids"]]
        else:
            first = int(b.get("first_id", 0))
            ids = list(range(first, first + rows * cols))
        boards.append(Board(
            name=b.get("name", f"board{i}"), rows=rows, cols=cols, ids=ids,
            marker_length=float(b.get("marker_length", default_length)),
            marker_sep=float(b.get("marker_sep", default_sep))))
    return boards, data.get("dictionary")


# --------------------------------------------------------------------------
# Camera calibration
# --------------------------------------------------------------------------
def load_calibration(path: str):
    """Load camera matrix + distortion from .npz or OpenCV .yml/.yaml/.xml."""
    if path.endswith(".npz"):
        d = np.load(path)
        K = d["camera_matrix"] if "camera_matrix" in d else d["mtx"]
        D = d["dist_coeffs"] if "dist_coeffs" in d else d["dist"]
        return K.astype(np.float64), D.astype(np.float64)
    fs = cv2.FileStorage(path, cv2.FILE_STORAGE_READ)
    K = fs.getNode("camera_matrix").mat()
    D = fs.getNode("distortion_coefficients").mat()
    if D is None:
        D = fs.getNode("dist_coeffs").mat()
    fs.release()
    if K is None:
        raise ValueError(f"no camera_matrix in {path}")
    return K.astype(np.float64), (D if D is not None else np.zeros(5)).astype(np.float64)


def approximate_calibration(width: int, height: int):
    """Rough pinhole guess (~55 deg horizontal FOV, no distortion).

    Good enough to draw axes and get a ballpark distance; calibrate the camera
    for real measurements.
    """
    f = float(width)
    K = np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1]],
                 dtype=np.float64)
    return K, np.zeros(5, dtype=np.float64)


# --------------------------------------------------------------------------
# Detection + pose
# --------------------------------------------------------------------------
@dataclass
class BoardResult:
    board: Board
    seen_ids: list
    rvec: np.ndarray = None
    tvec: np.ndarray = None
    reproj_err: float = None


def estimate_boards(boards, corners, ids, K, D):
    results = []
    if ids is None:
        return results
    id_list = [int(i) for i in ids.flatten()]
    for board in boards:
        obj, img, seen = [], [], []
        for c, mid in zip(corners, id_list):
            if mid in board.obj_points:
                obj.append(board.obj_points[mid])
                img.append(c.reshape(4, 2))
                seen.append(mid)
        if not seen:
            continue
        res = BoardResult(board=board, seen_ids=sorted(seen))
        if K is not None:
            obj = np.concatenate(obj).astype(np.float32)
            img = np.concatenate(img).astype(np.float32)
            method = cv2.SOLVEPNP_IPPE if hasattr(cv2, "SOLVEPNP_IPPE") \
                else cv2.SOLVEPNP_ITERATIVE
            ok, rvec, tvec = cv2.solvePnP(obj, img, K, D, flags=method)
            if ok:
                proj, _ = cv2.projectPoints(obj, rvec, tvec, K, D)
                res.reproj_err = float(np.sqrt(np.mean(
                    np.sum((proj.reshape(-1, 2) - img) ** 2, axis=1))))
                res.rvec, res.tvec = rvec, tvec
        results.append(res)
    return results


def euler_deg(rvec):
    """Roll/pitch/yaw (deg) of the board relative to the camera."""
    R, _ = cv2.Rodrigues(rvec)
    sy = np.hypot(R[0, 0], R[1, 0])
    if sy > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = np.arctan2(-R[1, 2], R[1, 1])
        pitch = np.arctan2(-R[2, 0], sy)
        yaw = 0.0
    return np.degrees([roll, pitch, yaw])


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
COLORS = [(0, 255, 0), (255, 128, 0), (0, 128, 255), (255, 0, 255),
          (0, 255, 255), (255, 255, 0), (128, 0, 255), (0, 0, 255)]


def draw_axes(img, K, D, rvec, tvec, length):
    if hasattr(cv2, "drawFrameAxes"):
        cv2.drawFrameAxes(img, K, D, rvec, tvec, length, 2)
    else:
        aruco.drawAxis(img, K, D, rvec, tvec, length)


def annotate(frame, corners, ids, results, boards, K, D, show_pose, fps,
             approx_calib):
    if ids is not None and len(ids):
        aruco.drawDetectedMarkers(frame, corners, ids)

    y = 24
    for res in results:
        b = res.board
        color = COLORS[boards.index(b) % len(COLORS)]
        # Outline the visible part of the board
        pts = np.concatenate([corners[i].reshape(4, 2)
                              for i, mid in enumerate(ids.flatten())
                              if int(mid) in b.obj_points]).astype(np.int32)
        hull = cv2.convexHull(pts)
        cv2.polylines(frame, [hull], True, color, 2)
        cx, cy = hull.reshape(-1, 2).mean(axis=0).astype(int)
        cv2.putText(frame, b.name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, color, 2, cv2.LINE_AA)

        line = f"{b.name}: {len(res.seen_ids)}/{len(b.ids)} markers"
        if res.tvec is not None:
            t = res.tvec.flatten()
            dist = float(np.linalg.norm(t))
            line += f"  dist={dist:.3f}  err={res.reproj_err:.1f}px"
            if show_pose:
                draw_axes(frame, K, D, res.rvec, res.tvec,
                          0.75 * min(b.width, b.height))
        cv2.putText(frame, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    color, 2, cv2.LINE_AA)
        y += 22

    n = 0 if ids is None else len(ids)
    status = f"{n} markers  {fps:5.1f} fps"
    if approx_calib and boards:
        status += "  (approx. calibration)"
    cv2.putText(frame, status, (10, frame.shape[0] - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def describe(results, ids):
    """One-line text summary used for console output."""
    if ids is None or not len(ids):
        return "no markers"
    all_ids = sorted(int(i) for i in ids.flatten())
    parts = [f"markers {all_ids}"]
    for res in results:
        s = f"{res.board.name} ({len(res.seen_ids)}/{len(res.board.ids)})"
        if res.tvec is not None:
            t = res.tvec.flatten()
            r, p, yw = euler_deg(res.rvec)
            s += (f" t=[{t[0]:+.3f} {t[1]:+.3f} {t[2]:+.3f}]"
                  f" rpy=[{r:+.1f} {p:+.1f} {yw:+.1f}]")
        parts.append(s)
    return " | ".join(parts)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(
        description="Detect ArUco 4x4 marker boards with a camera.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--camera", type=int, default=0, help="camera index (default 0)")
    ap.add_argument("--width", type=int, default=0, help="requested capture width")
    ap.add_argument("--height", type=int, default=0, help="requested capture height")
    ap.add_argument("--image", help="process a still image instead of the camera")
    ap.add_argument("--dict", default="4X4_50", choices=sorted(DICTS),
                    help="ArUco dictionary (default 4X4_50)")
    ap.add_argument("--boards", help="JSON file describing the boards")
    ap.add_argument("--grid", help="board grid size ROWSxCOLS, e.g. 2x2")
    ap.add_argument("--num-boards", type=int, default=1,
                    help="number of boards in the series when using --grid")
    ap.add_argument("--first-id", type=int, default=0,
                    help="first marker ID of the first board (with --grid)")
    ap.add_argument("--marker-length", type=float, default=1.0,
                    help="marker side length (sets pose units, e.g. metres)")
    ap.add_argument("--marker-sep", type=float, default=None,
                    help="gap between markers (default 0.2 * marker length)")
    ap.add_argument("--calib", help="camera calibration (.npz or OpenCV .yml)")
    ap.add_argument("--headless", action="store_true",
                    help="no window, print detections to the console only")
    ap.add_argument("--print-every", type=float, default=1.0,
                    help="seconds between console reports (default 1)")
    return ap.parse_args()


def main():
    args = parse_args()
    sep = args.marker_sep if args.marker_sep is not None else 0.2 * args.marker_length

    boards, dict_name = [], args.dict
    if args.boards:
        boards, json_dict = boards_from_json(args.boards, args.marker_length, sep)
        if json_dict:
            dict_name = json_dict.upper().replace("DICT_", "")
    elif args.grid:
        boards = boards_from_grid(args.grid, args.num_boards, args.first_id,
                                  args.marker_length, sep)
    if dict_name not in DICTS:
        sys.exit(f"unsupported dictionary {dict_name}; use one of {sorted(DICTS)}")

    detector = MarkerDetector(dict_name)
    print(f"OpenCV {cv2.__version__}, dictionary DICT_{dict_name}")
    for b in boards:
        print(f"  {b.name}: {b.rows}x{b.cols}, ids {b.ids[0]}..{b.ids[-1]}"
              if b.ids == list(range(b.ids[0], b.ids[0] + len(b.ids)))
              else f"  {b.name}: {b.rows}x{b.cols}, ids {b.ids}")

    K = D = None
    if args.calib:
        K, D = load_calibration(args.calib)
        print(f"Loaded calibration from {args.calib}")

    # ---- still image mode -------------------------------------------------
    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"cannot read {args.image}")
        approx = K is None
        if approx:
            K, D = approximate_calibration(frame.shape[1], frame.shape[0])
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = detector.detect(gray)
        results = estimate_boards(boards, corners, ids, K, D)
        print(describe(results, ids))
        if not args.headless:
            cv2.namedWindow("Output", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Output", 800, 600)
            annotate(frame, corners, ids, results, boards, K, D, True, 0.0, approx)
            cv2.imshow("Output", frame)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
            
        return

    # ---- live camera mode -------------------------------------------------
    cap = cv2.VideoCapture(args.camera, cv2.CAP_V4L2)
    if not cap.isOpened():
        cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        sys.exit(f"cannot open camera {args.camera}")
    if args.width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    if args.height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)

    ok, frame = cap.read()
    if not ok:
        sys.exit("camera opened but returned no frame")
    h, w = frame.shape[:2]
    print(f"Camera {args.camera}: {w}x{h}")
    approx = K is None
    if approx:
        K, D = approximate_calibration(w, h)
        if boards:
            print("No --calib given: using an approximate camera model "
                  "(distances are rough).")

    show_pose = True
    last_print = 0.0
    fps, t_prev = 0.0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("frame grab failed", file=sys.stderr)
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            corners, ids, _ = detector.detect(gray)
            results = estimate_boards(boards, corners, ids, K, D)

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - t_prev, 1e-6))
            t_prev = now

            if now - last_print >= args.print_every:
                print(time.strftime("%H:%M:%S"), describe(results, ids), flush=True)
                last_print = now

            if args.headless:
                continue
            annotate(frame, corners, ids, results, boards, K, D, show_pose,
                     fps, approx)
            cv2.imshow("ArUco boards", frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                fn = time.strftime("snapshot_%Y%m%d_%H%M%S.png")
                cv2.imwrite(fn, frame)
                print(f"saved {fn}")
            if key == ord("p"):
                show_pose = not show_pose
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
