| Setup | Median error (mm) | 95th percentile (mm) | Worst (mm) | Within 0.1 mm |
|---|---|---|---|---|
| No camera (taught position) | 58.311 | 89.307 | 101.742 | 0.0% |
| Tray camera only | 0.601 | 1.080 | 1.698 | 0.0% |
| Tray + upward camera | 0.018 | 0.041 | 0.049 | 100.0% |
| Both, calibrated without the 180 degree flip | 0.729 | 0.752 | 0.765 | 0.0% |
| Both, tray calibrated 3 mm too low | 0.019 | 0.039 | 0.054 | 100.0% |
| Both, gripper slip 3x larger | 0.018 | 0.039 | 0.050 | 100.0% |

| Fault | Average offset x, y (mm) | Spread x, y (mm) |
|---|---|---|
| Healthy | +0.000, -0.000 | 0.014, 0.014 |
| Upward camera bumped 1 mm in x | +0.866, +0.500 | 0.016, 0.019 |
| Tray camera bumped 1 mm in x | +0.000, -0.000 | 0.014, 0.014 |
| Robot repeatability 10x worse | -0.007, -0.001 | 0.141, 0.133 |
