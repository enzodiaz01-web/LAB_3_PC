from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.inference import analyze_image
from src.metrics import best_threshold, classification_metrics, roc_auc, roc_curve
from src.pca_model import PCAAnomalyDetector, compute_threshold
from src.preprocessing import PreprocessConfig, images_to_matrix


def _synthetic_piece(rng: np.random.Generator, with_defect: bool = False) -> np.ndarray:
    img = np.full((96, 96, 3), 170, dtype=np.uint8)
    cx, cy = 48 + int(rng.integers(-2, 3)), 48 + int(rng.integers(-2, 3))
    cv2.circle(img, (cx, cy), 32 + int(rng.integers(-2, 3)), (90, 90, 90), -1)
    cv2.circle(img, (cx, cy), 12, (220, 220, 220), -1)
    noise = rng.normal(0, 3, img.shape)
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    if with_defect:
        cv2.line(img, (55, 22), (75, 50), (15, 15, 15), 3)
    return img


class TestPCAAnomalyDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rng = np.random.default_rng(0)
        cls.cfg = PreprocessConfig(target_size=(32, 32), use_clahe=False)
        cls.train = images_to_matrix([_synthetic_piece(rng) for _ in range(40)], cls.cfg)
        cls.val = images_to_matrix([_synthetic_piece(rng) for _ in range(10)], cls.cfg)
        cls.test_good = images_to_matrix([_synthetic_piece(rng) for _ in range(10)], cls.cfg)
        cls.test_bad = images_to_matrix([_synthetic_piece(rng, True) for _ in range(10)], cls.cfg)

    def test_matches_svd_and_orthonormal(self) -> None:
        model = PCAAnomalyDetector(n_components=10, preprocess_config=self.cfg).fit(self.train)
        Xc = self.train - self.train.mean(axis=0)
        s = np.linalg.svd(Xc, compute_uv=False)
        expected = (s**2 / (len(self.train) - 1))[:10]
        np.testing.assert_allclose(model.eigenvalues_, expected, rtol=1e-4)
        gram = model.components_ @ model.components_.T
        np.testing.assert_allclose(gram, np.eye(10), atol=1e-4)
        ratio = model.explained_variance_ratio_
        self.assertTrue(np.all(np.diff(ratio) <= 1e-12))
        self.assertLessEqual(model.cumulative_variance_ratio_[-1], 1.0 + 1e-9)

    def test_reconstruction_error_decreases_with_k(self) -> None:
        model = PCAAnomalyDetector(preprocess_config=self.cfg).fit(self.train)
        errs = model.reconstruction_errors_by_k(self.train, [0, 2, 5, 15, 30])
        means = [errs[k].mean() for k in (0, 2, 5, 15, 30)]
        self.assertTrue(all(a >= b - 1e-9 for a, b in zip(means, means[1:])))
        single = model.reconstruction_errors(self.train, 5)
        np.testing.assert_allclose(single, errs[5], rtol=1e-5)

    def test_defects_have_higher_error_and_auroc(self) -> None:
        for standardize in (False, True):
            model = PCAAnomalyDetector(n_components=15, standardize=standardize, preprocess_config=self.cfg).fit(self.train)
            tau = model.fit_threshold(model.reconstruction_errors(self.val, 10), 10)
            e_good = model.reconstruction_errors(self.test_good, 10)
            e_bad = model.reconstruction_errors(self.test_bad, 10)
            y = np.r_[np.zeros(10), np.ones(10)]
            self.assertGreater(roc_auc(y, np.r_[e_good, e_bad]), 0.9)
            self.assertGreater(e_bad.mean(), tau)

    def test_variance_target_and_threshold_methods(self) -> None:
        model = PCAAnomalyDetector(preprocess_config=self.cfg).fit(self.train)
        k90 = model.n_components_for_variance(0.90)
        self.assertGreaterEqual(model.cumulative_variance_ratio_[k90 - 1], 0.90)
        if k90 > 1:
            self.assertLess(model.cumulative_variance_ratio_[k90 - 2], 0.90)
        e = np.array([1.0, 2.0, 3.0, 4.0, 100.0])
        self.assertAlmostEqual(compute_threshold(e, "max"), 100.0)
        self.assertLess(compute_threshold(e, "p95"), 100.0)
        with self.assertRaises(ValueError):
            compute_threshold(e, "desconocido")

    def test_save_load_and_inference(self) -> None:
        model = PCAAnomalyDetector(n_components=10, preprocess_config=self.cfg).fit(self.train)
        model.fit_threshold(model.reconstruction_errors(self.val, 5), 5)
        model.default_k = 5
        with tempfile.TemporaryDirectory() as tmp:
            path = model.save(Path(tmp) / "m.pkl")
            loaded = PCAAnomalyDetector.load(path)
        np.testing.assert_allclose(loaded.components_, model.components_)
        result = analyze_image(loaded, _synthetic_piece(np.random.default_rng(1), True))
        self.assertEqual(result.k, 5)
        self.assertEqual(result.reconstructed.shape, (32, 32))
        self.assertEqual(result.heatmap.heatmap_rgb.shape, (32, 32, 3))
        self.assertIn(result.verdict, ("APROBADA", "DEFECTUOSA"))


class TestMetrics(unittest.TestCase):
    def test_auroc_known_values(self) -> None:
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)

    def test_roc_curve_and_best_threshold(self) -> None:
        y, s = [0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]
        curve = roc_curve(y, s)
        self.assertEqual(curve["fpr"].iloc[-1], 1.0)
        self.assertEqual(curve["tpr"].iloc[-1], 1.0)
        auc_trapz = float(np.sum(np.diff(curve["fpr"]) * (curve["tpr"].values[1:] + curve["tpr"].values[:-1]) / 2))
        self.assertAlmostEqual(auc_trapz, 0.75)
        tau, f1 = best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        self.assertAlmostEqual(f1, 1.0)
        self.assertTrue(0.2 < tau < 0.8)

    def test_classification_metrics(self) -> None:
        m = classification_metrics([1, 1, 0, 0], [1, 0, 0, 1])
        self.assertEqual((m["tp"], m["fn"], m["tn"], m["fp"]), (1, 1, 1, 1))
        self.assertAlmostEqual(m["f1"], 0.5)
        self.assertAlmostEqual(m["accuracy"], 0.5)


if __name__ == "__main__":
    unittest.main()
