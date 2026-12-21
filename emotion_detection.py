"""Real-time facial emotion detection.

Pipeline: Haar-cascade face detection (OpenCV) -> grayscale face crop
resized to 48x48 and scaled to [0, 1] -> CNN classifier (Keras .h5 model)
-> one of five emotion labels.

Usage:
    python emotion_detection.py                  # live webcam (press q to quit)
    python emotion_detection.py --image face.jpg # single image, prints result
    python emotion_detection.py --image face.jpg --output annotated.jpg
    python emotion_detection.py --model path/to/model.h5 --camera 1

TensorFlow/Keras and OpenCV are imported lazily, so the label list,
preprocessing and prediction-decoding helpers can be unit-tested without
the heavy dependencies installed.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# Order must match training: sklearn LabelEncoder sorts class names
# alphabetically (angry, happy, neutral, sad, surprised).
EMOTION_LABELS = ("Angry", "Happy", "Neutral", "Sad", "Surprised")

INPUT_SIZE = (48, 48)  # (width, height) the CNN was trained on

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "Emotion_detection_model_new.h5"
DEFAULT_CASCADE_PATH = BASE_DIR / "haarcascade_frontalface_default.xml"


def _resize_gray(face: np.ndarray, size: tuple[int, int] = INPUT_SIZE) -> np.ndarray:
    """Resize a 2-D grayscale array to ``size`` (width, height)."""
    width, height = size
    if face.shape == (height, width):
        return face
    try:
        import cv2

        return cv2.resize(face, size)
    except ImportError:
        # Nearest-neighbour fallback so preprocessing works (and is
        # testable) without OpenCV installed.
        rows = (np.arange(height) * face.shape[0] // height).astype(int)
        cols = (np.arange(width) * face.shape[1] // width).astype(int)
        return face[np.ix_(rows, cols)]


def preprocess_face(face_gray: np.ndarray) -> np.ndarray:
    """Turn a grayscale face crop into a model-ready batch.

    Returns a float32 array of shape (1, 48, 48, 1) with values in [0, 1],
    matching the training-time preprocessing (resize to 48x48, divide by 255).
    """
    face = np.asarray(face_gray)
    if face.ndim != 2:
        raise ValueError(f"expected a 2-D grayscale face crop, got shape {face.shape}")
    if face.size == 0:
        raise ValueError("face crop is empty")
    face = _resize_gray(face)
    face = face.astype(np.float32) / 255.0
    return face.reshape(1, INPUT_SIZE[1], INPUT_SIZE[0], 1)


def decode_prediction(probabilities) -> tuple[str, float]:
    """Map a 5-class softmax output to (label, confidence)."""
    probs = np.asarray(probabilities, dtype=float).ravel()
    if probs.shape != (len(EMOTION_LABELS),):
        raise ValueError(
            f"expected {len(EMOTION_LABELS)} class probabilities, got shape {probs.shape}"
        )
    index = int(np.argmax(probs))
    return EMOTION_LABELS[index], float(probs[index])


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH):
    """Load the trained Keras model, with a clear error if it is missing."""
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"model file not found: {path}\n"
            "Keep Emotion_detection_model_new.h5 next to emotion_detection.py, "
            "or pass --model <path>."
        )
    try:
        from keras.models import load_model as _load
    except ImportError:
        try:
            from tensorflow.keras.models import load_model as _load
        except ImportError as exc:
            raise RuntimeError(
                "TensorFlow/Keras is not installed. Run: pip install -r requirements.txt"
            ) from exc
    return _load(str(path))


def load_cascade(cascade_path: Path | str = DEFAULT_CASCADE_PATH):
    """Load the Haar face cascade, falling back to OpenCV's bundled copy."""
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError(
            "OpenCV is not installed. Run: pip install -r requirements.txt"
        ) from exc
    path = Path(cascade_path)
    if not path.is_file():
        bundled = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        if bundled.is_file():
            path = bundled
        else:
            raise FileNotFoundError(
                f"Haar cascade file not found: {cascade_path} "
                "(and no bundled OpenCV copy was found). Pass --cascade <path>."
            )
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise RuntimeError(f"could not load Haar cascade from {path}")
    return cascade


def predict_faces(frame, model, cascade):
    """Detect faces in a BGR frame and classify each one.

    Returns a list of ((x, y, w, h), label, confidence).
    """
    import cv2

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = cascade.detectMultiScale(gray, scaleFactor=1.3, minNeighbors=5)
    results = []
    for x, y, w, h in faces:
        crop = gray[y : y + h, x : x + w]
        if crop.size == 0:
            continue
        prediction = model.predict(preprocess_face(crop), verbose=0)
        label, confidence = decode_prediction(prediction)
        results.append(((int(x), int(y), int(w), int(h)), label, confidence))
    return results


def annotate(frame, results):
    """Draw bounding boxes and labels on a frame (in place)."""
    import cv2

    for (x, y, w, h), label, confidence in results:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(
            frame,
            f"{label} {confidence:.0%}",
            (x, max(y - 10, 0)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (0, 255, 0),
            2,
        )
    return frame


def run_image(image_path, model, cascade, output_path=None, show=False) -> int:
    import cv2

    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"error: could not read image: {image_path}", file=sys.stderr)
        return 2
    results = predict_faces(frame, model, cascade)
    if not results:
        print("No face detected in the image.")
    for (x, y, w, h), label, confidence in results:
        print(f"face at (x={x}, y={y}, w={w}, h={h}): {label} ({confidence:.1%} confidence)")
    if output_path:
        cv2.imwrite(str(output_path), annotate(frame, results))
        print(f"annotated image saved to {output_path}")
    if show:
        cv2.imshow("Real-Time Emotion Detection", annotate(frame, results))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_webcam(camera_index: int, model, cascade) -> int:
    import cv2

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(
            f"error: could not open camera {camera_index}. "
            "Check that a webcam is connected and not in use, "
            "or try --camera 1 / --image <path>.",
            file=sys.stderr,
        )
        return 2
    print("Webcam running — press 'q' to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("error: failed to read a frame from the camera.", file=sys.stderr)
                return 2
            annotate(frame, predict_faces(frame, model, cascade))
            cv2.imshow("Real-Time Emotion Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
    return 0


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", help="run on a single image instead of the webcam")
    parser.add_argument("--output", help="with --image: save the annotated image here")
    parser.add_argument("--show", action="store_true", help="with --image: display the result")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="path to the .h5 model")
    parser.add_argument(
        "--cascade", default=str(DEFAULT_CASCADE_PATH), help="path to the Haar cascade XML"
    )
    parser.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        model = load_model(args.model)
        cascade = load_cascade(args.cascade)
    except (FileNotFoundError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if args.image:
        return run_image(args.image, model, cascade, args.output, args.show)
    return run_webcam(args.camera, model, cascade)


if __name__ == "__main__":
    raise SystemExit(main())
