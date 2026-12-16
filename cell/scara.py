"""Kinematics of a 4-axis SCARA: two arm joints, vertical Z and tool rotation U."""
from dataclasses import dataclass

import numpy as np

from .geometry import wrap


@dataclass(frozen=True)
class Scara:
    l1: float = 225.0                      # mm
    l2: float = 175.0
    j1_limit: float = np.radians(132)
    j2_limit: float = np.radians(141)

    def forward(self, j1, j2, j4):
        """Tool pose (x, y, u) from the joint angles."""
        return np.array([self.l1 * np.cos(j1) + self.l2 * np.cos(j1 + j2),
                         self.l1 * np.sin(j1) + self.l2 * np.sin(j1 + j2), wrap(j1 + j2 + j4)])

    def inverse(self, pose, righty=True):
        """Joint angles for a tool pose. Raises ValueError if it is out of reach or past a joint limit."""
        x, y, u = pose
        c2 = (x * x + y * y - self.l1 ** 2 - self.l2 ** 2) / (2 * self.l1 * self.l2)
        if abs(c2) > 1:
            raise ValueError("out of reach")
        j2 = np.arccos(c2) * (1 if righty else -1)
        j1 = wrap(np.arctan2(y, x) - np.arctan2(self.l2 * np.sin(j2), self.l1 + self.l2 * np.cos(j2)))
        if abs(j1) > self.j1_limit or abs(j2) > self.j2_limit:
            raise ValueError("joint limit")
        return np.array([j1, j2, wrap(u - j1 - j2)])
