# vision-guided-pick-place

A simulated SCARA cell that picks die-cut pads off a tray and places them with two cameras: one looking down to find the part, one looking up to measure how the gripper is really holding it. Calibration, part finding and placement correction are all here, along with experiments on what happens when something goes wrong.

![The two camera views and the placement error](docs/cell.png)

## Results

`python3 run_bench.py`: 200 parts per row, across 5 cells with different camera mounting and calibration. The error is the distance of the **worst corner** of the part from where it should be, so it counts angle as well as position.

| Setup | Median error (mm) | 95th percentile (mm) | Worst (mm) | Within 0.1 mm |
|---|---|---|---|---|
| No camera (taught position) | 58.311 | 89.307 | 101.742 | 0.0% |
| Tray camera only | 0.601 | 1.080 | 1.698 | 0.0% |
| Tray + upward camera | 0.018 | 0.041 | 0.049 | 100.0% |
| Both, calibrated without the 180 degree flip | 0.729 | 0.752 | 0.765 | 0.0% |
| Both, tray calibrated 3 mm too low | 0.019 | 0.039 | 0.054 | 100.0% |
| Both, gripper slip 3x larger | 0.018 | 0.039 | 0.050 | 100.0% |

The "no camera" row is large because parts land anywhere on the tray at any angle. It shows why the cell needs vision, not how a fixture would do.

### What the numbers say

- **The tray camera is not the limit. The grab is.** The tray camera finds the part to within a few hundredths of a millimetre, but the part shifts when the vacuum cup takes it. Only a look after the grab can see that.
- **The 180 degree flip matters.** The calibration target is never exactly on the gripper's rotation axis. Here it is 0.72 mm off, and without the flip that whole offset ends up in every placement. Looking at the target at 0 and 180 degrees and taking the midpoint removes it.

### Reading a fault from its pattern

| Fault | Average offset x, y (mm) | Spread x, y (mm) |
|---|---|---|
| Healthy | +0.000, -0.000 | 0.014, 0.014 |
| Upward camera bumped 1 mm in x | +0.866, +0.500 | 0.016, 0.019 |
| Tray camera bumped 1 mm in x | +0.000, -0.000 | 0.014, 0.014 |
| Robot repeatability 10x worse | -0.007, -0.001 | 0.141, 0.133 |

- **A constant offset means something moved. Scatter means something is loose or worn.**
- The bumped upward camera moved along x, but the parts land off in x and y. The offset turns with the gripper: this target is at 30 degrees, and (0.866, 0.500) is 1 mm at 30 degrees.
- The bumped tray camera does not show up in placement at all, because the upward camera corrects for it. In a real cell it would show up later, as missed or weak picks. Good placement does not prove that both cameras are healthy.

## How it works

| Step | What happens | Code |
|---|---|---|
| Calibrate | The gripper carries a dot to 9 known positions. A homography maps pixels to robot millimetres, including a tilted camera. | `cell/calibrate.py` |
| Find | Threshold, then move each edge point to where the brightness is halfway between the two sides, then fit the known outline by Gauss-Newton. | `cell/locate.py` |
| Refuse | No contrast, part cut off by the image edge, wrong size, upside down, or touching another part: the result is `found=False` with a reason, and the robot does not move. | `cell/locate.py` |
| Correct | `held = inverse(gripper) * seen`, then `gripper_target = place_target * inverse(held)`. | `cell/station.py` |
| Reach | SCARA inverse kinematics checks every move against reach and joint limits. | `cell/scara.py` |

## Quick start

Python 3.9+, NumPy and OpenCV. Matplotlib is only needed for the figure.

```bash
pip install -r requirements.txt
python3 -m unittest discover -s tests -t .    # 23 tests, under a minute
python3 run_bench.py                          # both tables and the figure, about 7 minutes
python3 run_bench.py --trials 25              # a quick look
```

## Limits

- **Simulated.** The images are drawn, with uneven light, blur and noise. Real parts bring glare, dirt, curl and shadows, and real errors would be larger than these.
- The lenses have no distortion. A real cell would remove it first.
- Parts are flat, rigid and dark on a bright background, and lie separately on the tray. Touching parts are refused, not separated.
- Gripper slip is random with sizes I chose, not measured on a machine.
- This is not robot controller code. There is no cycle time, motion profile, PLC or safety circuit.

## Where the numbers come from

Every number in this README comes from running the code in this repository.

## License

MIT. See [LICENSE](LICENSE).
