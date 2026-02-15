# Bollywood Doppelganger (PyTorch Edition)

A Streamlit + PyTorch face-matching app that finds the closest celebrity lookalike from a curated image dataset.

The app takes a selfie from webcam or upload, detects the face using MTCNN, generates a FaceNet embedding with InceptionResnetV1, and matches it against a prebuilt celebrity embedding database using cosine similarity.

## Features

- Webcam and image upload input support
- Face detection with `facenet-pytorch` MTCNN
- Face embeddings with `InceptionResnetV1 (vggface2)`
- Cosine-similarity matching with adjustable confidence threshold
- Top-5 closest matches with similarity scores
- Database builder script to regenerate embeddings from your dataset

## Repository Structure

- `app.py`: Streamlit web app for inference and match display
- `build_database.py`: Builds celebrity centroid embeddings from dataset images
- `requirements.txt`: Python dependencies
- `celebrity_embeddings.pt`: Saved embedding database used by the app
- `celebrities_images/`: Class-labeled image dataset (`<name>/image.jpg`)
- `data/`: Additional image dataset folder (optional/legacy)

## Dataset Snapshot

Current `celebrities_images/` folder contains approximately:

- 98 celebrity identities
- 12,249 images

## How It Works

1. Detect a face from the input image with MTCNN.
2. Generate a 512D embedding with InceptionResnetV1.
3. Compare against saved celebrity centroid embeddings.
4. Rank by cosine similarity and return best match + top candidates.

## Setup

### 1) Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2) Install dependencies

```powershell
pip install -r requirements.txt
```

Note: `requirements.txt` is configured for CUDA 12.1 PyTorch wheels. If you do not have a CUDA-capable NVIDIA GPU, install CPU-compatible PyTorch packages instead.

## Build / Rebuild Embedding Database

Run this after adding or changing images in `celebrities_images/`:

```powershell
python build_database.py
```

This script:

- scans all images with `torchvision.datasets.ImageFolder`
- keeps detections above `DETECTION_THRESHOLD`
- computes normalized embeddings in batches
- aggregates per-celebrity centroids
- saves results to `celebrity_embeddings.pt`

## Run the App

```powershell
streamlit run app.py
```

Then open the local Streamlit URL shown in the terminal (usually `http://localhost:8501`).

## In-App Controls

- Input mode: `Webcam` or `Upload`
- `Minimum match confidence (cosine similarity)` slider to control strictness

## Troubleshooting

- `Database not found`: run `python build_database.py` first.
- `No face detected`: use a clear, front-facing image with good lighting.
- GPU warning in app: install CUDA-enabled PyTorch to use NVIDIA acceleration.

## Notes

- Matching quality depends on dataset quality, class balance, and face diversity.
- This project is for experimentation and demo use; avoid high-stakes identity decisions.

## License

No license file is currently included. Add a `LICENSE` file before publishing if you want to define reuse terms.
