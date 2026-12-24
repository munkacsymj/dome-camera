# dome-camera

Software and data for the **Dome Camera** project: using a camera and ArUco
fiducial markers to measure and calibrate an observatory dome's position.

## Contents

| Folder         | What goes there                                                   |
|----------------|-------------------------------------------------------------------|
| `tools/`       | Python scripts (capture, camera calibration, marker detection)    |
| `config/`      | Marker / board layout files (JSON)                                |
| `calibration/` | Camera calibration results (`.npz` / `.yml` from OpenCV)          |
| `docs/`        | Notes and documentation                                           |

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
