"""Benchmark the cell and draw the figure: python3 run_bench.py [--trials 200]"""
import argparse
import json
import pathlib

import numpy as np

from cell.calibrate import apply_homography
from cell.geometry import transform
from cell.locate import locate
from cell.station import PART_THICKNESS, TARGET, Noise, Station

HERE = pathlib.Path(__file__).parent


def run(trials, bump=None, cycle=None, **kw):
    """Spread the trials over 5 stations, each with its own cameras and calibration."""
    errors, offsets, refused = [], [], 0
    for seed in range(5):
        s = Station(seed, **kw)
        if bump is not None:
            getattr(s, bump[0]).position[:2] += bump[1]
        for _ in range(trials // 5):
            e = s.cycle(s.drop_part(), **(cycle or {}))
            if e is None:
                refused += 1
            else:
                errors.append(e)
                offsets.append(s.last_offset)
    e, o = np.array(errors), np.array(offsets)
    return {"trials": trials, "refused": refused, "median": float(np.median(e)), "p95": float(np.percentile(e, 95)),
            "max": float(e.max()), "within_0.1mm": float((e <= 0.1).mean()),
            "mean_offset": o.mean(0).tolist(), "spread": o.std(0).tolist()}


def figure(path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    s = Station(3)
    pose = s.drop_part()
    down = s.look_down(pose)
    seen = locate(down, s.H_down, s.part)
    held = np.array([0.45, -0.35, np.radians(1.5)])
    from cell.geometry import compose
    from cell.station import UP_CAMERA
    up_pose = compose(np.array([*UP_CAMERA, 0.0]), held)
    up = s.look_up(up_pose)
    seen_up = locate(up, s.H_up, s.part)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for a, img, H, p, t in ((ax[0], down, s.H_down, seen.pose, "1. Find the part on the tray"),
                            (ax[1], up, s.H_up, seen_up.pose, "2. Measure how it sits in the gripper")):
        a.imshow(img, cmap="gray", vmin=0, vmax=255)
        back = np.linalg.inv(H)
        for o in s.part:
            q = apply_homography(back, transform(p, o))
            a.plot(*np.vstack([q, q[:1]]).T, color="#ff7a00", lw=2)
        a.plot(*apply_homography(back, p[None, :2])[0], "+", color="#ff7a00", ms=14, mew=2)
        a.set_title(t)
        a.set_axis_off()
    one, two = [], []
    for seed in range(5):
        s = Station(seed)
        one += [s.cycle(s.drop_part(), use_up=False) for _ in range(30)]
        two += [s.cycle(s.drop_part()) for _ in range(30)]
    bins = np.logspace(-2.6, 0.6, 33)
    ax[2].hist(two, bins, color="#1f77b4", label="both cameras")
    ax[2].hist(one, bins, color="#bbbbbb", label="tray camera only")
    ax[2].set_xscale("log")
    ax[2].set_xlabel("worst corner error (mm)")
    ax[2].set_ylabel("parts")
    ax[2].set_title("3. Placement error, 150 parts each")
    ax[2].set_ylim(0, ax[2].get_ylim()[1] * 1.25)
    ax[2].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=200)
    n = ap.parse_args().trials
    rows = {
        "No camera (taught position)": run(n, cycle=dict(use_down=False, use_up=False)),
        "Tray camera only": run(n, cycle=dict(use_up=False)),
        "Tray + upward camera": run(n),
        "Both, calibrated without the 180 degree flip": run(n, flip=False),
        "Both, tray calibrated 3 mm too low": run(n, calibration_height=0.0),
        "Both, gripper slip 3x larger": run(n, noise=Noise(slip_mm=0.9, slip_rad=np.radians(2.4))),
    }
    faults = {
        "Healthy": rows["Tray + upward camera"],
        "Upward camera bumped 1 mm in x": run(n, bump=("up", np.array([1.0, 0.0]))),
        "Tray camera bumped 1 mm in x": run(n, bump=("down", np.array([1.0, 0.0]))),
        "Robot repeatability 10x worse": run(n, noise=Noise(robot_mm=0.1, robot_rad=np.radians(0.05))),
    }
    lines = ["| Setup | Median error (mm) | 95th percentile (mm) | Worst (mm) | Within 0.1 mm |", "|---|---|---|---|---|"]
    for k, r in rows.items():
        lines.append(f"| {k} | {r['median']:.3f} | {r['p95']:.3f} | {r['max']:.3f} | {r['within_0.1mm']:.1%} |")
    lines += ["", "| Fault | Average offset x, y (mm) | Spread x, y (mm) |", "|---|---|---|"]
    for k, r in faults.items():
        lines.append(f"| {k} | {r['mean_offset'][0]:+.3f}, {r['mean_offset'][1]:+.3f} | {r['spread'][0]:.3f}, {r['spread'][1]:.3f} |")
    text = "\n".join(lines)
    print(text)
    print("refused:", {k: r["refused"] for k, r in {**rows, **faults}.items()})
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "bench.md").write_text(text + "\n")
    (HERE / "results" / "bench.json").write_text(json.dumps({"setups": rows, "faults": faults}, indent=1) + "\n")
    (HERE / "docs").mkdir(exist_ok=True)
    figure(HERE / "docs" / "cell.png")


if __name__ == "__main__":
    main()
