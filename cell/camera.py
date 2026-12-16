"""A simulated camera: pinhole projection, uneven light, blur and noise."""
import cv2
import numpy as np


class Camera:
    """Looks straight down (or up) at the plane z, with a small mounting tilt.

    The true parameters are used only to draw images. The rest of the code sees pixels.
    """

    def __init__(self, centre, distance, focal_px, size=(1280, 1024), yaw=0.0, tilt=(0.0, 0.0), looking_up=False):
        self.centre = np.array(centre, float)
        self.distance = distance          # mm from the lens to the plane z = 0
        self.focal_px = focal_px
        self.size = size
        self.looking_up = looking_up
        cz, sz = np.cos(yaw), np.sin(yaw)
        cx, sx, cy, sy = np.cos(tilt[0]), np.sin(tilt[0]), np.cos(tilt[1]), np.sin(tilt[1])
        base = np.diag([1.0, 1.0, 1.0]) if looking_up else np.diag([1.0, -1.0, -1.0])
        self.R = (np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]]) @ np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
                  @ np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]]) @ base)
        self.position = np.array([*self.centre, -distance if looking_up else distance], float)

    def project(self, points, z=0.0):
        p = np.column_stack([points, np.full(len(points), float(z))])
        c = (p - self.position) @ self.R.T
        return self.focal_px * c[:, :2] / c[:, 2:] + (np.array(self.size) - 1) / 2

    def image(self, polygons, z=0.0, rng=None, noise=2.0, background=205, foreground=60, shading=0.25):
        """Dark shapes on a bright background. Holes are handled by the even-odd rule."""
        w, h = self.size
        cover = coverage([self.project(p, z) for p in polygons], w, h) if polygons else np.zeros((h, w), np.float32)
        img = background + (foreground - background) * cover
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        img = img * (1 - shading * (((xx - 0.35 * w) / w) ** 2 + ((yy - 0.6 * h) / h) ** 2))
        img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), 1.0)
        if rng is not None:
            img = img + rng.normal(0, noise, img.shape)
        return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def coverage(polygons, w, h, scale=4):
    """Fraction of each pixel covered by the polygons, 0 to 1.

    cv2.fillPoly also paints the boundary pixels, which makes shapes slightly too big. Drawing the shape
    and its complement and averaging the two cancels that.
    """
    shift = 8
    fixed = [np.rint((p * scale + (scale - 1) / 2) * 2 ** shift).astype(np.int32) for p in polygons]
    frame = np.array([[-9, -9], [w * scale + 9, -9], [w * scale + 9, h * scale + 9], [-9, h * scale + 9]], np.int32) * 2 ** shift
    inside, outside = np.zeros((h * scale, w * scale), np.uint8), np.zeros((h * scale, w * scale), np.uint8)
    cv2.fillPoly(inside, fixed, 255, shift=shift)
    cv2.fillPoly(outside, [frame, *fixed], 255, shift=shift)
    small = [cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 255 for m in (inside, outside)]
    return (small[0] + 1 - small[1]) / 2
