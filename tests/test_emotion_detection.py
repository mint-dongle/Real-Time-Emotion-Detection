"""Cheap tests that run without TensorFlow or OpenCV installed.

Run from the repo root:  python -m unittest discover -s tests
"""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from emotion_detection import (  # noqa: E402
    EMOTION_LABELS,
    decode_prediction,
    load_model,
    main,
    preprocess_face,
)


class TestLabels(unittest.TestCase):
    def test_five_labels_in_training_order(self):
        # sklearn LabelEncoder order used in training (alphabetical).
        self.assertEqual(
            EMOTION_LABELS, ("Angry", "Happy", "Neutral", "Sad", "Surprised")
        )


class TestPreprocessFace(unittest.TestCase):
    def test_output_shape_and_range(self):
        face = np.full((100, 80), 255, dtype=np.uint8)
        batch = preprocess_face(face)
        self.assertEqual(batch.shape, (1, 48, 48, 1))
        self.assertEqual(batch.dtype, np.float32)
        self.assertAlmostEqual(float(batch.max()), 1.0)
        self.assertAlmostEqual(float(batch.min()), 1.0)

    def test_already_48x48_is_scaled(self):
        face = np.zeros((48, 48), dtype=np.uint8)
        face[0, 0] = 128
        batch = preprocess_face(face)
        self.assertAlmostEqual(float(batch[0, 0, 0, 0]), 128 / 255, places=5)

    def test_rejects_non_grayscale(self):
        with self.assertRaises(ValueError):
            preprocess_face(np.zeros((48, 48, 3), dtype=np.uint8))


class TestDecodePrediction(unittest.TestCase):
    def test_argmax_label_and_confidence(self):
        label, confidence = decode_prediction([[0.05, 0.8, 0.05, 0.05, 0.05]])
        self.assertEqual(label, "Happy")
        self.assertAlmostEqual(confidence, 0.8)

    def test_rejects_wrong_class_count(self):
        with self.assertRaises(ValueError):
            decode_prediction([0.5, 0.5])


class TestModelPathHandling(unittest.TestCase):
    def test_missing_model_raises_clear_error(self):
        with self.assertRaises(FileNotFoundError):
            load_model("does-not-exist.h5")

    def test_cli_missing_model_returns_2(self):
        self.assertEqual(main(["--model", "does-not-exist.h5"]), 2)


if __name__ == "__main__":
    unittest.main()
