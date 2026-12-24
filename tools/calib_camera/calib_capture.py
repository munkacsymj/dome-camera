#!/usr/bin/env python3
"""
Live camera view with a "Grab frame" button, for collecting camera
calibration images.

Each grab saves the newest full-resolution frame as a lossless PNG.

Examples
--------
  ./calib_capture.py                      # USB camera (default)
  ./calib_capture.py --camera laptop      # built-in laptop webcam
  ./calib_capture.py --out calib_usb      # choose the output folder
  ./calib_capture.py --list               # show detected cameras and exit

Controls:  "Grab frame" button or Space = save a frame,  q / Esc = quit
"""

import argparse
import datetime
import glob
import os
import sys
import threading
import time
import tkinter as tk

import cv2
from PIL import Image, ImageTk

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Camera discovery
# --------------------------------------------------------------------------
def list_cameras():
    """Return [(dev_number, name, kind)] for each V4L2 capture node.

    A USB camera usually exposes two /dev/video nodes; only the one with
    index 0 delivers images, so the metadata node is skipped.
    """
    cams = []
    for path in sorted(glob.glob("/sys/class/video4linux/video*"),
                       key=lambda p: int(p.rsplit("video", 1)[1])):
        try:
            name = open(os.path.join(path, "name")).read().strip()
            index = int(open(os.path.join(path, "index")).read().strip())
        except (OSError, ValueError):
            continue
        if index != 0:
            continue
        kind = "laptop" if "integrated" in name.lower() else "usb"
        cams.append((int(path.rsplit("video", 1)[1]), name, kind))
    return cams


def pick_camera(kind, device):
    if device is not None:
        return device, f"/dev/video{device}"
    cams = list_cameras()
    for dev, name, k in cams:
        if k == kind:
            return dev, name
    found = ", ".join(f"/dev/video{d} ({n})" for d, n, _ in cams) or "none"
    sys.exit(f"no {kind} camera found (cameras present: {found})")


# --------------------------------------------------------------------------
# Capture thread: always holds the newest frame
# --------------------------------------------------------------------------
class Camera:
    def __init__(self, dev, width, height):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            sys.exit(f"cannot open /dev/video{dev}")
        # MJPG lets USB 2.0 cameras run at full resolution
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # Asking for a huge size makes the driver pick its largest mode
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width or 10000)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height or 10000)
        ok, frame = self.cap.read()
        if not ok:
            sys.exit("camera opened but returned no frame")
        self.frame = frame
        self.frame_id = 0
        self.lock = threading.Lock()
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if not ok:
                time.sleep(0.01)
                continue
            with self.lock:
                self.frame = frame
                self.frame_id += 1

    def latest(self):
        with self.lock:
            return self.frame.copy(), self.frame_id

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.cap.release()


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
class App:
    def __init__(self, root, cam, cam_label, out_dir, prefix):
        self.root, self.cam, self.out_dir, self.prefix = root, cam, out_dir, prefix
        self.count = len(glob.glob(os.path.join(out_dir, f"{prefix}_*.png")))
        self.last_shown = -1
        self.flash_until = 0.0

        h, w = cam.frame.shape[:2]
        self.full_size = (w, h)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        scale = min(1.0, (sw * 0.9) / w, (sh * 0.8) / h)
        self.view_size = (int(w * scale), int(h * scale))

        root.title(f"Calibration capture: {cam_label} {w}x{h}")
        self.view = tk.Label(root, bg="black")
        self.view.pack()

        bar = tk.Frame(root)
        bar.pack(fill="x", pady=6)
        self.button = tk.Button(bar, text="Grab frame", font=("Sans", 14, "bold"),
                                width=14, command=self.grab)
        self.button.pack(side="left", padx=10)
        self.status = tk.Label(bar, font=("Sans", 11), anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.set_status(f"{self.count} image(s) in {out_dir}")

        root.bind("<space>", lambda e: self.grab())
        root.bind("<q>", lambda e: self.quit())
        root.bind("<Escape>", lambda e: self.quit())
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.update_view()

    def set_status(self, text):
        self.status.config(text=text)

    def grab(self):
        frame, _ = self.cam.latest()
        os.makedirs(self.out_dir, exist_ok=True)
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.count += 1
        path = os.path.join(self.out_dir,
                            f"{self.prefix}_{self.count:03d}_{stamp}.png")
        if cv2.imwrite(path, frame):
            self.set_status(f"Saved {os.path.basename(path)}   "
                            f"({self.count} image(s) in {self.out_dir})")
            self.flash_until = time.time() + 0.15
        else:
            self.count -= 1
            self.set_status(f"FAILED to write {path}")

    def update_view(self):
        frame, fid = self.cam.latest()
        if fid != self.last_shown or time.time() < self.flash_until + 0.05:
            self.last_shown = fid
            if time.time() < self.flash_until:
                frame = cv2.bitwise_not(frame)  # brief flash to confirm a grab
            small = cv2.resize(frame, self.view_size, interpolation=cv2.INTER_AREA)
            img = ImageTk.PhotoImage(Image.fromarray(
                cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
            self.view.config(image=img)
            self.view.image = img
        self.root.after(30, self.update_view)

    def quit(self):
        self.cam.close()
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser(
        description="Live camera view with a button to grab calibration frames.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--camera", choices=["usb", "laptop"], default="usb",
                    help="which camera to use (default usb)")
    ap.add_argument("--device", type=int,
                    help="use /dev/videoN directly instead of --camera")
    ap.add_argument("--width", type=int, default=0,
                    help="capture width (default: camera's largest)")
    ap.add_argument("--height", type=int, default=0,
                    help="capture height (default: camera's largest)")
    ap.add_argument("--out", help="output folder "
                    "(default: calib_images_<camera> next to this script)")
    ap.add_argument("--list", action="store_true",
                    help="list detected cameras and exit")
    args = ap.parse_args()

    if args.list:
        for dev, name, kind in list_cameras():
            print(f"/dev/video{dev}  {kind:6s}  {name}")
        return

    dev, name = pick_camera(args.camera, args.device)
    label = args.camera if args.device is None else f"video{dev}"
    out_dir = args.out or os.path.join(SCRIPT_DIR, f"calib_images_{label}")
    cam = Camera(dev, args.width, args.height)
    h, w = cam.frame.shape[:2]
    print(f"Using /dev/video{dev} ({name}) at {w}x{h}; saving to {out_dir}")

    root = tk.Tk()
    App(root, cam, label, out_dir, f"calib_{label}")
    root.mainloop()


if __name__ == "__main__":
    main()
