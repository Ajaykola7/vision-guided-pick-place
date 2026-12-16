"""Find the part: threshold, sub-pixel edges, then fit the known outline to the edges."""
from dataclasses import dataclass

import cv2
import numpy as np

from .calibrate import apply_homography
from .geometry import rot, transform, wrap


@dataclass
class Result:
    found: bool
    pose: np.ndarray = None     # x mm, y mm, theta rad in robot coordinates
    rms: float = float("inf")   # distance from the edge points to the fitted outline, mm
    reason: str = ""


def subpixel_edges(img, contour, reach=4.0, samples=33):
    """Slide each contour point along its normal to where the brightness is halfway between the two sides."""
    c = contour.reshape(-1, 2).astype(float)
    if len(c) < 12:
        return np.empty((0, 2))
    tangent = np.roll(c, -4, 0) - np.roll(c, 4, 0)
    length = np.linalg.norm(tangent, axis=1)
    c, tangent = c[length > 0], tangent[length > 0] / length[length > 0, None]
    normal = np.column_stack([tangent[:, 1], -tangent[:, 0]])
    t = np.linspace(-reach, reach, samples)
    at = (c[:, None] + t[None, :, None] * normal[:, None]).astype(np.float32)
    g = cv2.remap(img, at[..., 0], at[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(float)
    lo, hi = g[:, :4].mean(1), g[:, -4:].mean(1)
    flip = lo > hi
    g[flip] = g[flip, ::-1]
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    above = g > ((lo + hi) / 2)[:, None]
    k = np.argmax(above, axis=1)
    ok = (hi - lo > 30) & (k > 0)
    i = np.flatnonzero(ok)
    g0, g1 = g[i, k[i] - 1], g[i, k[i]]
    frac = ((lo + hi)[i] / 2 - g0) / (g1 - g0)
    s = t[k[i] - 1] + frac * (t[1] - t[0])
    s = np.where(flip[i], -s, s)
    return c[i] + s[:, None] * normal[i]


def _segments(part):
    a = np.vstack(part)
    b = np.vstack([np.roll(p, -1, 0) for p in part])
    return a, b


def fit_outline(points, part, start, iterations=30):
    """Gauss-Newton on point-to-outline distance. Returns the pose and the RMS distance in mm."""
    a, b = _segments(part)
    d = b - a
    dd = (d ** 2).sum(1)
    pose = np.array(start, float)

    def nearest(pose):
        local = (points - pose[:2]) @ rot(pose[2])
        t = np.clip(((local[:, None] - a) * d).sum(2) / dd, 0, 1)
        gap = local[:, None] - (a + t[..., None] * d)
        dist = (gap ** 2).sum(2)
        j = dist.argmin(1)
        n = np.column_stack([d[j, 1], -d[j, 0]]) / np.sqrt(dd[j])[:, None]
        return local, gap[np.arange(len(points)), j], n, np.sqrt(dist[np.arange(len(points)), j])

    for _ in range(iterations):
        local, gap, n, dist = nearest(pose)
        r = (gap * n).sum(1)
        weight = 1 / np.maximum(1, dist / max(0.05, 2 * np.median(dist)))      # large misfits count less
        world_n = n @ rot(pose[2]).T
        J = np.column_stack([-world_n, n[:, 0] * local[:, 1] - n[:, 1] * local[:, 0]])
        step = np.linalg.lstsq(J * weight[:, None], -r * weight, rcond=None)[0]
        pose += step
        if np.abs(step).max() < 1e-9:
            break
    pose[2] = wrap(pose[2])
    return pose, float(np.sqrt((nearest(pose)[3] ** 2).mean()))


def locate(img, H, part, max_rms=0.15, max_area_error=0.06):
    """Pose of the part, or found=False with the reason. The caller must not move on found=False."""
    level, mask = cv2.threshold(cv2.GaussianBlur(img, (5, 5), 0), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if float(img[mask == 0].mean()) - float(img[mask > 0].mean()) < 60:
        return Result(False, reason="no contrast: nothing dark enough to be a part")
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    outer = max((i for i in range(len(contours)) if tree[0][i][3] < 0), key=lambda i: cv2.contourArea(contours[i]))
    x, y, w, h = cv2.boundingRect(contours[outer])
    if x <= 1 or y <= 1 or x + w >= img.shape[1] - 1 or y + h >= img.shape[0] - 1:
        return Result(False, reason="part touches the edge of the image")
    outline = apply_homography(H, subpixel_edges(img, contours[outer])).astype(np.float32)
    wanted = cv2.contourArea(part[0].astype(np.float32))
    area = cv2.contourArea(outline)
    if abs(area / wanted - 1) > max_area_error:
        return Result(False, reason=f"outline area is {area / wanted:.0%} of the part's")
    holes = [subpixel_edges(img, contours[i]) for i in range(len(contours)) if tree[0][i][3] == outer and len(contours[i]) > 30]
    points = np.vstack([outline, *(apply_homography(H, p) for p in holes if len(p))])
    m, r = cv2.moments(outline), cv2.moments(part[0].astype(np.float32))

    def axis(m):
        return 0.5 * np.arctan2(2 * m["mu11"], m["mu20"] - m["mu02"]), np.array([m["m10"], m["m01"]]) / m["m00"]

    (seen_angle, seen_c), (ref_angle, ref_c) = axis(m), axis(r)
    fits = []
    for turn in (0, np.pi):                       # the principal axis has no direction, so try both ends
        theta = seen_angle - ref_angle + turn
        fits.append(fit_outline(points, part, [*(seen_c - rot(theta) @ ref_c), theta]))
    pose, rms = min(fits, key=lambda f: f[1])
    if rms > max_rms:
        return Result(False, rms=rms, reason=f"outline does not match the part ({rms:.2f} mm RMS)")
    return Result(True, pose, rms)


__all__ = ["Result", "fit_outline", "locate", "subpixel_edges", "transform"]
