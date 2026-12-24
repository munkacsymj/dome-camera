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

## Making changes

The `main` branch is protected. Nobody can push to it directly, force-push
it, or delete it. Every change goes in through a pull request:

1. Create a branch from an up-to-date `main`:

   ```
   git switch main && git pull
   git switch -c my-change
   ```

2. Commit your changes on the branch and push it:

   ```
   git push -u origin my-change
   ```

3. Open a pull request against `main`, either on GitHub or with
   `gh pr create --fill`.

4. Wait for review. Every file is owned by @munkacsymj (see
   [`.github/CODEOWNERS`](.github/CODEOWNERS)), and a PR can't be merged until
   the code owner approves it. If you push new commits after the approval,
   the approval is dismissed and the PR has to be reviewed again.

5. Once approved, merge the PR and delete the branch.

The repository owner can merge their own PRs without an approval, since GitHub
doesn't let PR authors approve their own work. The owner still can't push to
`main` directly.

## License

MIT — see [LICENSE](LICENSE).
