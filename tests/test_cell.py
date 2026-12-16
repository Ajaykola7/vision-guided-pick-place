import unittest

import numpy as np

from cell.calibrate import apply_homography, calibrate, find_dot, fit_homography, nine_points
from cell.camera import Camera, coverage
from cell.geometry import bracket, compose, inverse, transform, worst_corner_error
from cell.locate import fit_outline, locate
from cell.scara import Scara
from cell.station import PART_THICKNESS, TRAY, Noise, Station


class Geometry(unittest.TestCase):
    def test_compose_with_inverse_is_identity(self):
        p = np.array([3.0, -2.0, 2.5])
        np.testing.assert_allclose(compose(p, inverse(p)), 0, atol=1e-12)

    def test_compose_matches_transforming_points(self):
        a, b, q = np.array([1.0, 2, 0.4]), np.array([-3.0, 1, 1.1]), np.array([[5.0, 6.0]])
        np.testing.assert_allclose(transform(compose(a, b), q), transform(a, transform(b, q)))

    def test_angle_error_grows_with_distance(self):
        part = bracket()
        reach = np.linalg.norm(part[0], axis=1).max()
        e = worst_corner_error([0, 0, np.radians(1)], [0, 0, 0], part)
        self.assertAlmostEqual(e, 2 * reach * np.sin(np.radians(0.5)), places=9)


class Drawing(unittest.TestCase):
    def test_coverage_has_the_exact_area(self):
        square = np.array([[10.3, 10.3], [60.8, 10.3], [60.8, 40.1], [10.3, 40.1]])
        self.assertAlmostEqual(coverage([square], 80, 60).sum() / (50.5 * 29.8), 1, delta=0.002)


class Calibration(unittest.TestCase):
    def test_homography_recovers_a_known_one(self):
        H = np.array([[1.1, 0.1, 5], [-0.2, 0.9, 3], [1e-4, -2e-4, 1]])
        src = np.random.default_rng(0).uniform(0, 100, (9, 2))
        np.testing.assert_allclose(fit_homography(src, apply_homography(H, src)), H, atol=1e-8)

    def test_points_in_a_line_are_rejected(self):
        src = np.column_stack([np.arange(6.0), np.arange(6.0)])
        with self.assertRaises(ValueError):
            fit_homography(src, src)

    def test_dot_centre_is_subpixel(self):
        cam = Camera([0, 0], 400, 3000)
        a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
        disc = np.array([12.34, -7.89]) + 3 * np.column_stack([np.cos(a), np.sin(a)])
        centre = cam.project(np.array([[12.34, -7.89]]))[0]
        found = find_dot(cam.image([disc], rng=np.random.default_rng(1)))
        self.assertLess(np.linalg.norm(found - centre), 0.1)

    def test_empty_image_has_no_dot(self):
        with self.assertRaises(ValueError):
            find_dot(Camera([0, 0], 400, 3000).image([], rng=np.random.default_rng(0)))

    def test_the_flip_removes_the_dot_offset(self):
        quiet = Noise(0, 0, 0, 0, 0)
        centre = TRAY[None]
        errors = []
        for flip in (True, False):
            s = Station(0, noise=quiet, flip=flip)
            pixel = s.down.project(centre, PART_THICKNESS)
            errors.append(np.linalg.norm(apply_homography(s.H_down, pixel) - centre))
        self.assertLess(errors[0], 0.02)
        self.assertAlmostEqual(errors[1], np.hypot(0.6, 0.4), delta=0.03)

    def test_nine_points_are_a_grid(self):
        self.assertEqual(len({tuple(p) for p in nine_points([0, 0], 10, 5)}), 9)


class Locate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s = Station(2)

    def test_finds_parts_at_any_angle(self):
        for deg in range(-180, 180, 30):
            pose = np.array([*TRAY, np.radians(deg + 7)])
            r = locate(self.s.look_down(pose), self.s.H_down, self.s.part)
            self.assertTrue(r.found, r.reason)
            self.assertLess(worst_corner_error(r.pose, pose, self.s.part), 0.06)

    def test_refuses_an_empty_tray(self):
        r = locate(self.s.down.image([], rng=self.s.rng), self.s.H_down, self.s.part)
        self.assertFalse(r.found)
        self.assertIn("no contrast", r.reason)

    def test_refuses_a_part_hanging_out_of_view(self):
        r = locate(self.s.look_down(np.array([TRAY[0] + 85, TRAY[1], 0.0])), self.s.H_down, self.s.part)
        self.assertFalse(r.found)
        self.assertIn("edge of the image", r.reason)

    def test_refuses_the_wrong_part(self):
        big = [p * 1.1 for p in self.s.part]
        img = self.s.down.image([transform([*TRAY, 0.3], p) for p in big], PART_THICKNESS, self.s.rng)
        self.assertFalse(locate(img, self.s.H_down, self.s.part).found)

    def test_refuses_a_part_turned_upside_down(self):
        mirrored = [p * [1, -1] for p in self.s.part]
        img = self.s.down.image([transform([*TRAY, 0.3], p) for p in mirrored], PART_THICKNESS, self.s.rng)
        r = locate(img, self.s.H_down, self.s.part)
        self.assertFalse(r.found)
        self.assertIn("does not match", r.reason)

    def test_refuses_two_touching_parts(self):
        img = self.s.down.image([transform([*TRAY, 0], self.s.part[0]), transform([TRAY[0] + 30, TRAY[1] + 12, 0], self.s.part[0])],
                                PART_THICKNESS, self.s.rng)
        self.assertFalse(locate(img, self.s.H_down, self.s.part).found)

    def test_fit_is_exact_on_perfect_points(self):
        pose = np.array([5.0, -3.0, 0.7])
        pts = transform(pose, np.vstack([np.linspace(a, b, 20) for a, b in zip(self.s.part[0], np.roll(self.s.part[0], -1, 0))]))
        fitted, rms = fit_outline(pts, self.s.part, pose + [0.5, -0.5, 0.03])
        np.testing.assert_allclose(fitted, pose, atol=1e-6)
        self.assertLess(rms, 1e-6)


class ScaraArm(unittest.TestCase):
    def test_inverse_then_forward(self):
        arm, rng = Scara(), np.random.default_rng(0)
        for _ in range(200):
            r, a = rng.uniform(160, 395), rng.uniform(-1.2, 1.2)
            pose = np.array([r * np.cos(a), r * np.sin(a), rng.uniform(-3, 3)])
            np.testing.assert_allclose(arm.forward(*arm.inverse(pose, righty=False)), pose, atol=1e-9)

    def test_out_of_reach_raises(self):
        with self.assertRaises(ValueError):
            Scara().inverse([500, 0, 0])


class Cycle(unittest.TestCase):
    def test_perfect_cell_places_almost_perfectly(self):
        s = Station(0, noise=Noise(0, 0, 0.3, np.radians(0.8), 0))
        self.assertLess(max(s.cycle(s.drop_part()) for _ in range(5)), 0.03)

    def test_upward_camera_beats_tray_camera_alone(self):
        s = Station(1)
        both = np.median([s.cycle(s.drop_part()) for _ in range(12)])
        one = np.median([s.cycle(s.drop_part(), use_up=False) for _ in range(12)])
        self.assertLess(both * 8, one)

    def test_does_not_move_when_it_cannot_see_the_part(self):
        s = Station(1)
        self.assertIsNone(s.cycle(np.array([TRAY[0] + 85, TRAY[1], 0.0])))

    def test_a_bumped_camera_is_a_constant_offset(self):
        s = Station(1)
        s.up.position[0] += 1.0
        offsets = []
        for _ in range(12):
            s.cycle(s.drop_part())
            offsets.append(s.last_offset)
        self.assertGreater(np.linalg.norm(np.mean(offsets, 0)), 0.9)
        self.assertLess(np.std(offsets, 0).max(), 0.05)


if __name__ == "__main__":
    unittest.main()
