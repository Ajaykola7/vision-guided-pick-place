"""The whole cell: feeder camera, SCARA, upward camera, and the pick-and-place cycle."""
from dataclasses import dataclass

import numpy as np

from .calibrate import calibrate, nine_points
from .camera import Camera
from .geometry import bracket, compose, inverse, rot, transform, worst_corner_error
from .locate import locate
from .scara import Scara


@dataclass
class Noise:
    """What goes wrong in a real cell, as standard deviations."""
    robot_mm: float = 0.01                 # repeatability of each move
    robot_rad: float = np.radians(0.005)
    slip_mm: float = 0.30                  # the part shifts when the vacuum cup grabs it
    slip_rad: float = np.radians(0.8)
    pixels: float = 2.0                    # grey levels


TRAY = np.array([260.0, 60.0])
UP_CAMERA = np.array([250.0, -90.0])
TARGET = np.array([180.0, -200.0, np.radians(30)])
PART_THICKNESS = 3.0


class Station:
    def __init__(self, seed=0, noise=Noise(), calibration_height=PART_THICKNESS, flip=True):
        self.rng = np.random.default_rng(seed)
        self.noise = noise
        self.part = bracket()
        self.robot = Scara()
        r = self.rng
        self.down = Camera(TRAY, 400, 3000, yaw=r.uniform(-.1, .1), tilt=r.uniform(-.01, .01, 2))
        self.up = Camera(UP_CAMERA, 250, 3000, yaw=r.uniform(-.1, .1), tilt=r.uniform(-.01, .01, 2), looking_up=True)
        self.dot_offset = np.array([0.6, -0.4])            # the target is not centred on the tool axis
        self.H_down, self.rms_down = self._calibrate(self.down, TRAY, calibration_height, 60, 45, flip)
        self.H_up, self.rms_up = self._calibrate(self.up, UP_CAMERA, 0.0, 35, 25, flip)

    def move(self, pose):
        """Where the gripper really ends up. Raises if the SCARA cannot reach."""
        self.robot.inverse(pose)
        n = self.noise
        return np.asarray(pose, float) + self.rng.normal(0, [n.robot_mm, n.robot_mm, n.robot_rad])

    def _calibrate(self, camera, centre, z, half_w, half_h, flip):
        a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        disc = 3.0 * np.column_stack([np.cos(a), np.sin(a)])

        def show_dot(position, u):
            g = self.move([*position, u])
            return camera.image([disc + g[:2] + rot(g[2]) @ self.dot_offset], z, self.rng, self.noise.pixels)

        return calibrate(show_dot, nine_points(centre, half_w, half_h), flip)

    def drop_part(self, spread=(40, 25)):
        """A part lands somewhere on the tray, at any angle."""
        return np.array([*(TRAY + self.rng.uniform(-1, 1, 2) * spread), self.rng.uniform(-np.pi, np.pi)])

    def look_down(self, pose):
        return self.down.image([transform(pose, p) for p in self.part], PART_THICKNESS, self.rng, self.noise.pixels)

    def look_up(self, pose):
        return self.up.image([transform(pose, p) for p in self.part], 0.0, self.rng, self.noise.pixels)

    def cycle(self, true_pose, use_down=True, use_up=True):
        """Pick one part and place it. Returns the worst corner error in mm, or None if it refused to pick."""
        seen = np.array([*TRAY, 0.0])                       # without a camera: the taught position
        if use_down:
            result = locate(self.look_down(true_pose), self.H_down, self.part)
            if not result.found:
                return None
            seen = result.pose
        gripper = self.move(seen)
        n = self.noise
        slip = self.rng.normal(0, [n.slip_mm, n.slip_mm, n.slip_rad])
        held = compose(compose(inverse(gripper), true_pose), slip)      # the part, as the gripper really holds it
        believed = np.zeros(3)                                          # assumed: held exactly at the pick point
        if use_up:
            command = np.array([*UP_CAMERA, 0.0])
            result = locate(self.look_up(compose(self.move(command), held)), self.H_up, self.part)
            if not result.found:
                return None
            believed = compose(inverse(command), result.pose)
        placed = compose(self.move(compose(TARGET, inverse(believed))), held)
        self.last_offset = (placed - TARGET)[:2]
        return worst_corner_error(placed, TARGET, self.part)
