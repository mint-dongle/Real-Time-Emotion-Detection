# Real-Time Emotion Detection

A convolutional neural network that recognises five facial expressions —
**Angry, Happy, Neutral, Sad, Surprised** — from a live webcam feed or a
single image. Faces are found with an OpenCV Haar cascade, cropped to
48×48 grayscale, and classified by a Keras CNN.

![Training history: training accuracy climbs to 92% while validation accuracy stalls around 60–61%](docs/training-history.svg)

*Chart plotted from the training log saved in `Model_Training(Emotion).ipynb`.
No demo screenshot is included yet — see [Limitations](#limitations).*

## How it works

```
webcam / image ──► Haar-cascade face detection (OpenCV)
               ──► grayscale crop, resize 48×48, scale pixels to [0, 1]
               ──► CNN (Keras) ──► softmax over 5 emotions
               ──► bounding box + label + confidence drawn on the frame
```

## Tech stack

- Python 3.11/3.12
- TensorFlow / Keras — CNN training and inference
- OpenCV — Haar-cascade face detection and video capture
- NumPy, scikit-learn (label encoding, train/test split), Matplotlib

## Dataset

- 16,082 grayscale face images at 48×48, organised in one folder per class
  (`angry`, `happy`, `neutral`, `sad`, `surprised`) and pickled by
  `Emotion Zip.ipynb`. The original source of the images is not recorded in
  this repo, so it is not claimed to be any specific public dataset.
- Split 90/10 into 14,473 training and 1,609 held-out images
  (`train_test_split`, no fixed random seed and no stratification — noted as
  a reproducibility limitation below). The held-out split was also used as
  the validation set during training, so the "validation accuracy" below is
  really a single held-out estimate, not a separate test-set result.
- The dataset itself is not committed (see `.gitignore`); only the trained
  model is.

## Model architecture

| Layer | Output shape | Parameters |
|---|---|---:|
| Conv2D 50 filters, 3×3, ReLU | 46×46×50 | 500 |
| MaxPooling2D 2×2 | 23×23×50 | 0 |
| Conv2D 64 filters, 3×3, ReLU | 21×21×64 | 28,864 |
| MaxPooling2D 2×2 | 10×10×64 | 0 |
| Conv2D 64 filters, 3×3, ReLU | 8×8×64 | 36,928 |
| MaxPooling2D 2×2 | 4×4×64 | 0 |
| Flatten | 1,024 | 0 |
| Dense 256, ReLU | 256 | 262,400 |
| Dense 5, softmax | 5 | 1,285 |
| **Total** | | **329,977** |

Trained for 15 epochs with Adam (learning rate 0.001) and categorical
cross-entropy loss. No data augmentation, dropout, or early stopping was
used — which shows in the results.

## Results (honest numbers)

From the training log in `Model_Training(Emotion).ipynb`:

- **Validation accuracy peaked at 61.5%** (epoch 9) and ended at **60.4%**
  (epoch 15).
- Training accuracy reached **92.3%** by epoch 15, and validation loss rose
  from ~1.03 (epoch 8) to 1.74 (epoch 15).

That widening gap is textbook **overfitting**: after about epoch 8 the model
kept memorising the training set without generalising better. The saved
`Emotion_detection_model_new.h5` is the final-epoch model, so it corresponds
to the ~60% validation figure, not the 61.5% peak. There is no confusion
matrix or per-class breakdown yet, so which emotions get confused with each
other (likely Sad/Neutral/Angry) is still unmeasured.

What I would try next, in order:

1. **Early stopping / best-checkpoint saving** — keep the epoch-9 weights
   instead of the final ones (free ~1 point, and stops val-loss blow-up).
2. **Data augmentation** (small rotations, shifts, horizontal flips) and
   **dropout** before the dense layer to fight overfitting.
3. **A smaller dense head** — 262k of the 330k parameters sit in one dense
   layer; global average pooling would cut that drastically.
4. **Proper evaluation**: fixed seed, stratified split, a truly held-out
   test set, confusion matrix and per-class precision/recall.
5. **Transfer learning** from a pretrained face/image model if accuracy
   still plateaus around 60%.

## Setup

```bash
git clone https://github.com/mint-dongle/Real-Time-Emotion-Detection.git
cd Real-Time-Emotion-Detection
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

> TensorFlow/Keras versions are sensitive: the model is a legacy Keras `.h5`
> file. If it fails to load on a newer TensorFlow, pin
> `tensorflow==2.18.0` (see `requirements.txt`).

No API keys or `.env` file are needed — everything runs locally.

## Run

```bash
# Live webcam (press q to quit)
python emotion_detection.py

# Single image — prints each detected face, emotion and confidence
python emotion_detection.py --image path/to/face.jpg

# Single image with an annotated copy saved
python emotion_detection.py --image path/to/face.jpg --output annotated.jpg

# Non-default model / camera
python emotion_detection.py --model path/to/model.h5 --camera 1
```

Missing model, missing cascade, unreadable image and unavailable camera all
produce a clear error message instead of a traceback.

## Tests

Cheap unit tests (labels, preprocessing shape/range, prediction decoding,
missing-model handling) that need neither TensorFlow nor OpenCV:

```bash
python -m unittest discover -s tests
```

## Repository layout

| File | Purpose |
|---|---|
| `emotion_detection.py` | Inference script (webcam + single-image modes) |
| `Emotion_detection_model_new.h5` | Trained CNN (~4 MB, intentionally tracked — it is the only trained artifact) |
| `haarcascade_frontalface_default.xml` | OpenCV Haar face detector |
| `Detection.ipynb` | Original live-camera inference notebook |
| `Model_Training(Emotion).ipynb` | CNN training notebook (Colab) |
| `Emotion Zip.ipynb` | Dataset preparation: folder images → pickled arrays |
| `tests/` | Unit tests |
| `docs/training-history.svg` | Training/validation accuracy chart above |

## Limitations

- ~60% validation accuracy on five classes is a learning-project result,
  not a production-grade emotion recogniser. Expect frequent confusion
  between similar expressions.
- Haar cascades miss faces at angles, in poor light, or when partially
  occluded; detection quality bounds everything downstream.
- Training used no augmentation, regularisation, fixed seed, or separate
  test set, and the shipped weights are the final epoch rather than the
  best one (see Results).
- No live demo GIF/screenshot is included yet; the chart above is the real
  training history, not a mock-up of predictions.

## Ethics note

Facial emotion recognition is approximate and culturally/contextually
dependent — a model output is a guess about an expression, not a reading of
what someone feels. Do not use this (or systems like it) for high-stakes
decisions about people: hiring, education, policing, healthcare, or access
to services. It is a portfolio/learning project for experimenting with CNNs
and OpenCV on your own camera or images.
