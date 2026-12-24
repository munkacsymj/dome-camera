# dome-camera

Software and data for the **Dome Camera** project: using a camera and ArUco
fiducial markers to measure and calibrate an observatory dome's position.

## Contents

| Folder                | What goes there                                                                                          |
| --------------------- | -------------------------------------------------------------------------------------------------------- |
| `tools/`              | Python scripts (capture, camera calibration, marker detection)                                           |
| `tools/calib-camera/` | Python tools for generating the camera calibration data that goes into `camera-calibration`              |
| `tools/calib-dome`    | Python tools for generating the dome rotation calibration data that goes into `dome-calibration/`        |
| `tools/test-camera`   | Python tools for testing the camera itself, getting proper exposure time, resolution, illumination, etc. |
| `config/`             | Marker / board layout files (JSON)                                                                       |
| `camera-calibration/` | Camera calibration results (`.npz` / `.yml` from OpenCV)                                                 |
| `dome-calibration/`   | System calibration results (transforming images into dome rotation angle)                                |
| `docs/`               | Notes and documentation                                                                                  |

Raw images (captures, calibration frames) are **not** stored in this repo; they
are kept locally under `~/ASTRO/DOME/CAL_IMAGES` and similar folders.

## Requirements

Python 3 with OpenCV (including the `aruco` module), NumPy, and Pillow:

```
pip install -r requirements.txt
```

`tkinter` is also needed for the GUI capture tools (on Debian/Ubuntu:
`sudo apt install python3-tk`).

## License

MIT — see [LICENSE](LICENSE).
