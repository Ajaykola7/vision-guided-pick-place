"""Planar poses (x mm, y mm, theta rad) and the part's outline."""
import numpy as np


def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s], [s, c]])


def compose(a, b):
    """Pose b, given in frame a, expressed in a's parent frame."""
    x, y = rot(a[2]) @ np.asarray(b[:2], float) + np.asarray(a[:2], float)
    return np.array([x, y, wrap(a[2] + b[2])])


def inverse(p):
    x, y = -rot(p[2]).T @ np.asarray(p[:2], float)
    return np.array([x, y, wrap(-p[2])])


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def transform(pose, points):
    return np.asarray(points) @ rot(pose[2]).T + np.asarray(pose[:2])


def bracket():
    """Outline of an L-shaped die-cut pad, 44 x 28 mm, with one 8 mm hole. Origin at the pick point."""
    outer = np.array([[0, 0], [44, 0], [44, 12], [18, 12], [18, 28], [0, 28]], float)
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    hole = np.array([9.0, 19.0]) + 4.0 * np.column_stack([np.cos(a), np.sin(a)])
    pick = np.array([14.0, 9.0])
    return [outer - pick, hole - pick]


def worst_corner_error(actual, wanted, part):
    """Largest distance between any outline corner and where it should be.

    One number that counts both position and angle error, which is what decides if a part fits.
    """
    return float(np.linalg.norm(transform(actual, part[0]) - transform(wanted, part[0]), axis=1).max())
