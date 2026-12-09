"""Pruebas unitarias para preprocesamiento, vectorización y mapas de calor."""

from __future__ import annotations

import unittest

import cv2
import numpy as np

from src.heatmap import compute_reconstruction_error_map, generate_defect_heatmap
from src.preprocessing import (
    PreprocessConfig,
    apply_clahe,
    apply_gaussian_blur,
    extract_lbp_features,
    extract_sobel_edges,
    image_to_vector,
    images_to_matrix,
    preprocess_image,
    resize_image,
    to_grayscale,
    vector_to_image,
)


def _make_synthetic_piece(with_defect: bool = False) -> np.ndarray:
    img = np.full((200, 200, 3), 180, dtype=np.uint8)
    cv2.circle(img, (100, 100), 70, (95, 95, 95), -1)
    cv2.circle(img, (100, 100), 30, (220, 220, 220), -1)
    if with_defect:
        cv2.line(img, (115, 60), (155, 110), (20, 20, 20), 5)
    return img


class TestPreprocessingAndHeatmap(unittest.TestCase):
    def test_individual_filters_shapes_and_types(self) -> None:
        bgr = _make_synthetic_piece()
        gray = to_grayscale(bgr)
        self.assertEqual(gray.shape, (200, 200))
        self.assertEqual(gray.dtype, np.uint8)

        resized = resize_image(gray, (128, 128))
        self.assertEqual(resized.shape, (128, 128))

        blurred = apply_gaussian_blur(resized, kernel_size=5)
        self.assertEqual(blurred.shape, (128, 128))

        clahe = apply_clahe(blurred)
        self.assertEqual(clahe.shape, (128, 128))

        sobel = extract_sobel_edges(clahe)
        self.assertEqual(sobel.shape, (128, 128))
        self.assertEqual(sobel.dtype, np.uint8)

        lbp = extract_lbp_features(clahe)
        self.assertEqual(lbp.shape, (128, 128))
        self.assertEqual(lbp.dtype, np.uint8)

    def test_vectorization_roundtrip_and_matrix(self) -> None:
        cfg = PreprocessConfig(target_size=(64, 64), feature_mode="sobel+lbp")
        img1 = _make_synthetic_piece(with_defect=False)
        img2 = _make_synthetic_piece(with_defect=True)

        steps = preprocess_image(img1, cfg)
        self.assertIn("sobel", steps)
        self.assertIn("lbp", steps)
        self.assertEqual(steps["final"].shape, (64, 64))

        vec = image_to_vector(steps["final"], normalize=True)
        self.assertEqual(vec.shape, (64 * 64,))
        self.assertEqual(vec.dtype, np.float32)
        self.assertGreaterEqual(float(vec.min()), 0.0)
        self.assertLessEqual(float(vec.max()), 1.0)

        reconstructed = vector_to_image(vec, (64, 64), denormalize=True)
        self.assertTrue(np.array_equal(reconstructed, steps["final"]))

        matrix = images_to_matrix([img1, img2], cfg)
        self.assertEqual(matrix.shape, (2, 64 * 64))

    def test_heatmap_detects_higher_error_on_defect(self) -> None:
        cfg = PreprocessConfig(target_size=(128, 128), feature_mode="none")
        normal = preprocess_image(_make_synthetic_piece(with_defect=False), cfg)["final"]
        defective = preprocess_image(_make_synthetic_piece(with_defect=True), cfg)["final"]

        _, mse_same, _ = compute_reconstruction_error_map(normal, normal)
        self.assertAlmostEqual(mse_same, 0.0, places=6)

        hm = generate_defect_heatmap(defective, normal, threshold_mse=0.001)
        self.assertGreater(hm.mse, 0.001)
        self.assertTrue(hm.is_defective)
        self.assertEqual(hm.heatmap_rgb.shape, (128, 128, 3))
        self.assertEqual(hm.overlay_rgb.shape, (128, 128, 3))
        self.assertEqual(hm.defect_mask.shape, (128, 128))


if __name__ == "__main__":
    unittest.main()
