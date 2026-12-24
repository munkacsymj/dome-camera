#!/usr/bin/env python3
"""
Dome calibration capture: live USB-camera view with a "Capture" button.

Pressing Capture (or Space):
  1. grabs the newest full-resolution frame and the current date/time,
  2. asks for the dome position (a floating point number) in a box at the
     bottom of the window -- type it and press Enter or click Save,
  3. saves the frame as a lossless PNG in ~/ASTRO/DOME/CAL_IMAGES/,
  4. appends  date/time, image filename, dome position  to
     ~/ASTRO/DOME/CAL_DATA/dome_cal.csv  (created with a header if new).

Cancel (or Esc) at the dome-position prompt discards that capture.

Examples
--------
  ./dome_cal_capture.py                   # USB camera, default folders
  ./dome_cal_capture.py --device 2        # use /dev/video2 directly
  ./dome_cal_capture.py --csv run2.csv    # different CSV name in CAL_DATA
  ./dome_cal_capture.py --list            # show detected cameras and exit

Controls:  "Capture" button or Space = capture,  "Quit" button / q / Esc = quit
"""

import argparse
import csv
import datetime
import glob
import os
import sys
import threading
import time
import tkinter as tk
from tkinter import messagebox

import cv2
from PIL import Image, ImageTk

IMAGE_DIR = os.path.expanduser("~/ASTRO/DOME/CAL_IMAGES")
DATA_DIR = os.path.expanduser("~/ASTRO/DOME/CAL_DATA")
DEFAULT_CSV = "dome_cal.csv"
CSV_HEADER = ["datetime", "image_file", "dome_position"]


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


def pick_usb_camera(device):
    if device is not None:
        return device, f"/dev/video{device}"
    cams = list_cameras()
    for dev, name, kind in cams:
        if kind == "usb":
            return dev, name
    found = ", ".join(f"/dev/video{d} ({n})" for d, n, _ in cams) or "none"
    sys.exit(f"no USB camera found (cameras present: {found})\n"
             "Plug it in, or use --device N to pick /dev/videoN.")


# --------------------------------------------------------------------------
# Capture thread: always holds the newest frame
# --------------------------------------------------------------------------
class Camera:
    def __init__(self, dev):
        self.cap = cv2.VideoCapture(dev, cv2.CAP_V4L2)
        if not self.cap.isOpened():
            sys.exit(f"cannot open /dev/video{dev}")
        # MJPG lets USB 2.0 cameras run at full resolution
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # Asking for a huge size makes the driver pick its largest mode
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 10000)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 10000)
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
# Saving
# --------------------------------------------------------------------------
def unique_image_path(when):
    """dome_cal_YYYYMMDD_HHMMSS_mmm.png, with a suffix if it already exists."""
    base = "dome_cal_" + when.strftime("%Y%m%d_%H%M%S_") + f"{when.microsecond // 1000:03d}"
    path = os.path.join(IMAGE_DIR, base + ".png")
    n = 1
    while os.path.exists(path):
        path = os.path.join(IMAGE_DIR, f"{base}_{n}.png")
        n += 1
    return path


def append_csv_row(csv_path, when, filename, position):
    new_file = not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0
    with open(csv_path, "a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(CSV_HEADER)
        # "YYYY-MM-DD HH:MM:SS" is recognised as a date/time by spreadsheets
        w.writerow([when.strftime("%Y-%m-%d %H:%M:%S"), filename, repr(position)])


# --------------------------------------------------------------------------
# GUI
# --------------------------------------------------------------------------
class App:
    def __init__(self, root, cam, cam_name, csv_path):
        self.root, self.cam, self.csv_path = root, cam, csv_path
        self.last_shown = -1
        self.flash_until = 0.0
        self.pending = None  # (frame, when) while waiting for a dome position
        self.count = 0

        h, w = cam.frame.shape[:2]
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        scale = min(1.0, (sw * 0.9) / w, (sh * 0.75) / h)
        self.view_size = (int(w * scale), int(h * scale))

        root.title(f"Dome calibration capture: {cam_name} {w}x{h}")
        self.view = tk.Label(root, bg="black")
        self.view.pack()

        bar = tk.Frame(root)
        bar.pack(fill="x", pady=6)
        self.capture_btn = tk.Button(bar, text="Capture", font=("Sans", 14, "bold"),
                                     width=12, command=self.capture)
        self.capture_btn.pack(side="left", padx=10)
        tk.Button(bar, text="Quit", font=("Sans", 14), width=8,
                  command=self.quit).pack(side="right", padx=10)

        # Dome-position prompt, built into the main window so it can never be
        # hidden behind it.  Shown only while a capture is waiting for input.
        self.prompt = tk.Frame(bar)
        self.prompt_label = tk.Label(self.prompt, font=("Sans", 12, "bold"), fg="#b00000")
        self.prompt_label.pack(side="left")
        self.entry = tk.Entry(self.prompt, font=("Sans", 14), width=12)
        self.entry.pack(side="left", padx=6)
        tk.Button(self.prompt, text="Save", font=("Sans", 12, "bold"),
                  command=self.save_pending).pack(side="left", padx=4)
        tk.Button(self.prompt, text="Cancel", font=("Sans", 12),
                  command=self.cancel_pending).pack(side="left", padx=4)
        self.entry.bind("<Return>", lambda e: self.save_pending())
        self.entry.bind("<KP_Enter>", lambda e: self.save_pending())
        self.entry.bind("<Escape>", lambda e: self.cancel_pending())

        self.status = tk.Label(bar, font=("Sans", 11), anchor="w")
        self.status.pack(side="left", fill="x", expand=True)
        self.status.config(text=f"Images -> {IMAGE_DIR}    Log -> {csv_path}")

        root.bind("<space>", self.on_space)
        root.bind("<q>", self.on_quit_key)
        root.bind("<Escape>", self.on_quit_key)
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.update_view()

    # ---- keyboard shortcuts (ignored while typing a position) -------------
    def on_space(self, event):
        if self.pending is None:
            self.capture()

    def on_quit_key(self, event):
        if self.pending is None:
            self.quit()

    # ---- capture / save ---------------------------------------------------
    def capture(self):
        if self.pending is not None:  # already waiting for a position
            self.entry.focus_set()
            return
        frame, _ = self.cam.latest()
        when = datetime.datetime.now()
        self.pending = (frame, when)
        self.flash_until = time.time() + 0.15
        self.capture_btn.config(state="disabled")
        self.status.pack_forget()
        self.prompt_label.config(text=f"Captured {when:%H:%M:%S}.  Dome position:")
        self.prompt.pack(side="left", fill="x", expand=True)
        self.entry.delete(0, "end")
        self.entry.config(bg="white")
        self.entry.focus_set()

    def end_prompt(self, message):
        self.pending = None
        self.prompt.pack_forget()
        self.status.pack(side="left", fill="x", expand=True)
        self.status.config(text=message)
        self.capture_btn.config(state="normal")
        self.root.focus_set()

    def cancel_pending(self):
        self.end_prompt("Capture cancelled (nothing saved)")

    def save_pending(self):
        if self.pending is None:
            return
        try:
            position = float(self.entry.get().strip())
        except ValueError:
            self.entry.config(bg="#ffc0c0")  # not a number: let them retype
            self.entry.select_range(0, "end")
            return
        frame, when = self.pending

        os.makedirs(IMAGE_DIR, exist_ok=True)
        os.makedirs(DATA_DIR, exist_ok=True)
        path = unique_image_path(when)
        if not cv2.imwrite(path, frame):
            messagebox.showerror("Save failed", f"Could not write {path}",
                                 parent=self.root)
            self.end_prompt(f"FAILED to write {path}")
            return
        try:
            append_csv_row(self.csv_path, when, os.path.basename(path), position)
        except OSError as e:
            messagebox.showerror("CSV write failed",
                                 f"Image saved as {path}\nbut the CSV row "
                                 f"could not be written:\n{e}", parent=self.root)
            self.end_prompt(f"CSV write FAILED for {os.path.basename(path)}")
            return
        self.count += 1
        self.end_prompt(f"#{self.count}: {os.path.basename(path)}  "
                        f"position {position:g}")

    # ---- live view --------------------------------------------------------
    def update_view(self):
        if self.pending is not None:
            # Hold the captured frame on screen while the position is entered
            frame, fid = self.pending[0], ("held", id(self.pending))
        else:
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
        description="Live USB-camera view; capture images tagged with dome position.",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--device", type=int,
                    help="use /dev/videoN directly instead of auto-detecting the USB camera")
    ap.add_argument("--csv", default=DEFAULT_CSV,
                    help=f"CSV file name inside {DATA_DIR} (default {DEFAULT_CSV})")
    ap.add_argument("--list", action="store_true",
                    help="list detected cameras and exit")
    args = ap.parse_args()

    if args.list:
        for dev, name, kind in list_cameras():
            print(f"/dev/video{dev}  {kind:6s}  {name}")
        return

    dev, name = pick_usb_camera(args.device)
    csv_path = os.path.join(DATA_DIR, os.path.basename(args.csv))
    cam = Camera(dev)
    h, w = cam.frame.shape[:2]
    print(f"Using /dev/video{dev} ({name}) at {w}x{h}")
    print(f"Images -> {IMAGE_DIR}\nCSV    -> {csv_path}")

    root = tk.Tk()
    App(root, cam, name, csv_path)
    root.mainloop()


if __name__ == "__main__":
    main()
