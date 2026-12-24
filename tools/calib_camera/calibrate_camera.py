#!/usr/bin/env python3
"""
Calibrate a camera from ChArUco board images (as captured with calib_capture.py).

The default board matches the one in calib_images_laptop: 6 x 8 squares
(6 across, 8 down when the sheet is upright), DICT_5X5_50 markers, each
marker 0.7 of a square.  A board turned sideways in the photos is fine.

The output is an .npz (camera_matrix, dist_coeffs, image_size, rms) plus an
OpenCV .yml with the same contents; detect_boards.py --calib reads either.

Examples
--------
  ./calibrate_camera.py calib_images_laptop
  ./calibrate_camera.py calib_images_usb --square-mm 30
  ./calibrate_camera.py calib_images_usb --annotate calib_debug_usb

--square-mm (the printed square size) only sets the units of the per-image
board poses.  The camera matrix and distortion do not depend on it.
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

aruco = cv2.aruco
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MIN_CORNERS = 8          # fewer than this and an image is skipped


def make_board(squares, square, ratio, dict_name):
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, "DICT_" + dict_name))
    board = aruco.CharucoBoard(squares, square, square * ratio, dictionary)
    return board, aruco.CharucoDetector(board)


def detect(detector, gray):
    corners, ids, mcorners, mids = detector.detectBoard(gray)
    n = 0 if ids is None else len(ids)
    return corners, ids, mcorners, mids, n


def coverage(points, size, grid=4):
    """Fraction of a grid x grid split of the image that holds any corner."""
    w, h = size
    cells = {(min(int(x * grid / w), grid - 1), min(int(y * grid / h), grid - 1))
             for x, y in points}
    return len(cells) / grid ** 2


def main():
    ap = argparse.ArgumentParser(
        description="Calibrate a camera from ChArUco board images.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("images", help="folder of images (or a glob pattern)")
    ap.add_argument("--squares", default="6x8",
                    help="board squares ACROSSxDOWN, sheet upright (default 6x8)")
    ap.add_argument("--square-mm", type=float, default=None,
                    help="printed square size in mm (poses in metres); "
                         "default: poses in square units")
    ap.add_argument("--marker-ratio", type=float, default=0.7,
                    help="marker size / square size (default 0.7)")
    ap.add_argument("--dict", default="5X5_50",
                    help="ArUco dictionary, e.g. 5X5_50, 4X4_50 (default 5X5_50)")
    ap.add_argument("--out", help="output .npz (default: camera_calib_<camera>.npz "
                    "next to this script, named after the image folder)")
    ap.add_argument("--annotate", metavar="DIR",
                    help="write each image with detected corners drawn to DIR")
    ap.add_argument("--max-error", type=float, default=1.0,
                    help="drop images whose reprojection error exceeds this "
                         "many pixels and recalibrate (default 1.0; 0 = keep all)")
    args = ap.parse_args()

    # ---- find images -----------------------------------------------------
    if os.path.isdir(args.images):
        files = sorted(f for ext in ("png", "jpg", "jpeg", "tif", "tiff")
                       for f in glob.glob(os.path.join(args.images, "*." + ext)))
    else:
        files = sorted(glob.glob(args.images))
    if not files:
        sys.exit(f"no images found in {args.images}")

    try:
        sx, sy = (int(v) for v in args.squares.lower().split("x"))
    except ValueError:
        sys.exit("--squares must look like 6x8")
    square = args.square_mm / 1000.0 if args.square_mm else 1.0
    board, detector = make_board((sx, sy), square, args.marker_ratio, args.dict)
    max_corners = (sx - 1) * (sy - 1)

    # ---- detect corners in every image ----------------------------------
    print(f"Board {sx}x{sy} squares, DICT_{args.dict}, "
          f"{max_corners} inner corners; {len(files)} images")
    obj_pts, img_pts, used, all_corners = [], [], [], []
    size = None
    for f in files:
        img = cv2.imread(f)
        if img is None:
            print(f"  {os.path.basename(f)}: unreadable, skipped")
            continue
        h, w = img.shape[:2]
        if size is None:
            size = (w, h)
        elif size != (w, h):
            print(f"  {os.path.basename(f)}: {w}x{h} differs from {size}, skipped")
            continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        corners, ids, mcorners, mids, n = detect(detector, gray)
        if n == 0 and mids is not None and len(mids) >= 4 and not used:
            # markers seen but no corners: board layout is probably transposed
            alt_board, alt_det = make_board((sy, sx), square, args.marker_ratio,
                                            args.dict)
            if detect(alt_det, gray)[4] > 0:
                sys.exit(f"markers found but no corners with --squares {sx}x{sy}; "
                         f"try --squares {sy}x{sx}")
        note = ""
        if n >= MIN_CORNERS:
            op, ip = board.matchImagePoints(corners, ids)
            obj_pts.append(op)
            img_pts.append(ip)
            used.append(f)
            all_corners.extend(ip.reshape(-1, 2).tolist())
        else:
            note = "  (too few, skipped)"
        nm = 0 if mids is None else len(mids)
        print(f"  {os.path.basename(f)}: {nm} markers, {n}/{max_corners} corners{note}")
        if args.annotate:
            os.makedirs(args.annotate, exist_ok=True)
            if mids is not None:
                aruco.drawDetectedMarkers(img, mcorners, mids)
            if n:
                aruco.drawDetectedCornersCharuco(img, corners, ids, (0, 0, 255))
            cv2.imwrite(os.path.join(args.annotate, os.path.basename(f)), img)

    if len(used) < 4:
        sys.exit(f"only {len(used)} usable images; need at least 4 (10-20 is better)")

    # ---- calibrate, then drop outlier images and repeat ------------------
    flags = 0
    while True:
        rms, K, D, rvecs, tvecs, _, _, per_view = cv2.calibrateCameraExtended(
            obj_pts, img_pts, size, None, None, flags=flags)
        per_view = per_view.flatten()
        worst = int(np.argmax(per_view))
        if (args.max_error <= 0 or per_view[worst] <= args.max_error
                or len(used) <= 4):
            break
        print(f"  dropping {os.path.basename(used[worst])} "
              f"(error {per_view[worst]:.2f} px) and recalibrating")
        for lst in (obj_pts, img_pts, used):
            del lst[worst]
        all_corners = [p for ip in img_pts for p in ip.reshape(-1, 2).tolist()]

    # ---- report ----------------------------------------------------------
    w, h = size
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    hfov = 2 * np.degrees(np.arctan(w / (2 * fx)))
    vfov = 2 * np.degrees(np.arctan(h / (2 * fy)))
    print(f"\nUsed {len(used)} images, image size {w}x{h}")
    print(f"RMS reprojection error: {rms:.3f} px")
    print("Per-image error (px):")
    for f, e in zip(used, per_view):
        print(f"  {os.path.basename(f)}: {e:.3f}")
    print(f"\nfx={fx:.1f}  fy={fy:.1f}  cx={cx:.1f}  cy={cy:.1f}")
    print(f"field of view: {hfov:.1f} x {vfov:.1f} deg")
    print("distortion (k1 k2 p1 p2 k3):", " ".join(f"{v:+.4f}" for v in D.flatten()))
    cov = coverage(all_corners, size)
    print(f"corner coverage of the image: {cov:.0%} of a 4x4 grid")

    warnings = []
    if rms > 1.0:
        warnings.append("RMS error above 1 px: check for blur or a non-flat board")
    if cov < 0.75:
        warnings.append("board did not reach much of the frame edges/corners; "
                        "distortion may be poorly constrained")
    if len(used) < 10:
        warnings.append(f"only {len(used)} images; 15-20 at varied tilts is better")
    for wmsg in warnings:
        print("WARNING:", wmsg)

    # ---- save ------------------------------------------------------------
    if args.out:
        out = args.out
    else:
        folder = os.path.basename(os.path.normpath(
            args.images if os.path.isdir(args.images) else os.path.dirname(args.images)))
        label = folder.replace("calib_images_", "") or "camera"
        out = os.path.join(SCRIPT_DIR, f"camera_calib_{label}.npz")
    np.savez(out, camera_matrix=K, dist_coeffs=D,
             image_size=np.array(size), rms=rms)
    yml = os.path.splitext(out)[0] + ".yml"
    fs = cv2.FileStorage(yml, cv2.FILE_STORAGE_WRITE)
    fs.write("image_width", w)
    fs.write("image_height", h)
    fs.write("camera_matrix", K)
    fs.write("distortion_coefficients", D)
    fs.write("rms", rms)
    fs.release()
    print(f"\nSaved {out}\n  and {yml}")


if __name__ == "__main__":
    main()
