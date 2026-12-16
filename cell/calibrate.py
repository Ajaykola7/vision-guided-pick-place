"""Pixel to robot calibration from a target the robot carries to known positions."""
import cv2
import numpy as np


def find_dot(img):
    """Sub-pixel centre of one dark dot: the darkness-weighted mean over the dot and its soft edge."""
    # Not Otsu: the dot is so small that Otsu splits the uneven background instead of finding it.
    smooth = cv2.GaussianBlur(img, (5, 5), 0)
    darkest, background = float(smooth.min()), float(np.median(smooth))
    if background - darkest < 60:
        raise ValueError("no calibration dot in the image")
    mask = (smooth < (darkest + background) / 2).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    x, y, w, h, _ = stats[1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])]
    m = 6
    x0, y0 = max(x - m, 0), max(y - m, 0)
    crop = img[y0:y + h + m, x0:x + w + m].astype(float)
    edge = np.concatenate([crop[0], crop[-1], crop[:, 0], crop[:, -1]])
    dark = np.clip(np.median(edge) - crop, 0, None)
    dark[dark < 0.15 * dark.max()] = 0
    yy, xx = np.mgrid[0:crop.shape[0], 0:crop.shape[1]]
    return np.array([x0 + (dark * xx).sum() / dark.sum(), y0 + (dark * yy).sum() / dark.sum()])


def fit_homography(src, dst):
    """Direct linear transform with the usual normalisation. Needs 4 or more points, not in a line."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    if len(src) < 4:
        raise ValueError("need at least 4 points")

    def normaliser(p):
        c, s = p.mean(0), np.sqrt(2) / np.linalg.norm(p - p.mean(0), axis=1).mean()
        return np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1]])

    A, B = normaliser(src), normaliser(dst)
    a, b = apply_homography(A, src), apply_homography(B, dst)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y, -u], [0, 0, 0, x, y, 1, -v * x, -v * y, -v]]
    _, s, vt = np.linalg.svd(np.array(rows))
    if s[7] < 1e-9 * s[0]:
        raise ValueError("degenerate calibration points")
    H = np.linalg.inv(B) @ vt[-1].reshape(3, 3) @ A
    return H / H[2, 2]


def apply_homography(H, points):
    p = np.column_stack([points, np.ones(len(points))]) @ H.T
    return p[:, :2] / p[:, 2:]


def nine_points(centre, half_width, half_height):
    return [np.array([centre[0] + i * half_width, centre[1] + j * half_height]) for j in (-1, 0, 1) for i in (-1, 0, 1)]


def calibrate(show_dot, positions, flip=True):
    """Return (pixel-to-mm homography, RMS residual in mm).

    show_dot(position, u) moves the gripper there with rotation u and returns an image of the dot it carries.
    The dot is never exactly on the gripper's rotation axis. With flip=True each position is seen at u = 0 and
    u = 180 degrees, and the midpoint of the two dots is the axis itself.
    """
    pixels = []
    for p in positions:
        seen = [find_dot(show_dot(p, u)) for u in ((0.0, np.pi) if flip else (0.0,))]
        pixels.append(np.mean(seen, axis=0))
    H = fit_homography(pixels, positions)
    residual = np.linalg.norm(apply_homography(H, pixels) - np.array(positions), axis=1)
    return H, float(np.sqrt((residual ** 2).mean()))
