"""Run with PYTHONPATH=src/ggcnn/src python3 -m unittest discover -s tests -p test_depth.py."""
import unittest

import numpy as np

from ggcnn.depth import best_grasp, process_depth_image


class TestDepth(unittest.TestCase):
    def test_invalid_values_do_not_propagate(self):
        image = np.full((6, 8), 0.4, dtype=np.float32)
        image[2, 2:6] = [np.nan, -1, 0, np.inf]
        depth, mask = process_depth_image(image, 4, 4, True)
        self.assertTrue(np.isfinite(depth).all())
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.sum(), 4)
        self.assertTrue(np.isnan(image[2, 2]))

    def test_reject_impossible_crop_and_empty_frame(self):
        for size, offset in ((5, 0), (4, 2), (0, 0), (4, 0)):
            with self.subTest(size=size, offset=offset), self.assertRaises(ValueError):
                process_depth_image(np.zeros((4, 6)), size, 4, True, offset)

    def project(self, focal=100, min_width=0.005):
        depth = np.full((2, 2), 0.5)
        invalid = np.array([[1, 0], [0, 0]], dtype=np.uint8)
        score = np.array([[1.0, 0.7], [np.nan, 0.5]])
        k = [focal, 0, 3.5, 0, 100, 3.5, 0, 0, 1]
        return best_grasp(depth, invalid, score, np.ones((2, 2)), k,
                          (8, 8), 4, 1, 0.15, 1, min_width)

    def test_mask_offset_and_scaled_projection(self):
        # (0,0) has the highest score but was invalid before inpainting.
        np.testing.assert_allclose(self.project(), (0.005, -0.010, 0.5, 0.010, 0.7))

    def test_reject_bad_intrinsics_and_no_candidate(self):
        with self.assertRaises(ValueError):
            self.project(focal=0)
        with self.assertRaises(ValueError):
            self.project(min_width=0.02)

    def test_block_center_and_background_rejection(self):
        depth = np.full((13, 13), 0.4)
        mask = np.zeros_like(depth, dtype=bool)
        score = np.full_like(depth, 0.6)
        score[3, 4] = 0.9
        k = [100, 0, 6, 0, 100, 6, 0, 0, 1]

        def project_center():
            return best_grasp(depth, mask, score, np.full_like(depth, 10), k,
                              depth.shape, 13, 0, 0.15, 1, 0.005, center_block=True)

        with self.assertRaises(ValueError):
            project_center()
        depth[3:10, 4:9] = 0.3
        np.testing.assert_allclose(project_center(), [0, 0, 0.3, 0.03, 0.6])
        mask[6, 6] = True
        with self.assertRaises(ValueError):
            project_center()
