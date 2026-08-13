# Depth Anything V2 setup

The webcam camera now estimates depth from its RGB frame using **Depth Anything V2 Metric Indoor Small**.

The model is loaded automatically from Hugging Face the first time the webcam starts and is cached locally afterward.

## Install

```bash
pip install -r requirements.txt
```

## Model used

`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`

This is the metric-depth indoor version, rather than the normal relative-depth checkpoint. The existing point-cloud code expects depth in meters, so this model is a better match for the current architecture.

## Run

```bash
python scripts/run_webcam_demo.py
```

The first run needs an internet connection to download the model from Hugging Face. After that, Transformers uses the local cache.

## Hardware

The estimator automatically selects:

1. CUDA GPU, if available
2. Apple MPS, if available
3. CPU otherwise

Depth estimation is considerably more expensive than the old dummy `np.ones(...)` depth map. On CPU, the webcam demo may run at a lower effective frame rate. A GPU is recommended for a smoother real-time experience.

## Important limitation

The metric checkpoint is intended for indoor scenes and has a maximum configured depth of 20 m. It is still an estimated monocular depth model, so the resulting depth should not be treated as the same quality as a calibrated hardware depth sensor such as RealSense.

## Multimodal face + depth recognition

The live demo now stores two recognition modalities for each newly enrolled person:

1. ArcFace face embeddings (512-D, including the existing synthetic pose gallery).
2. One compact depth embedding derived from five facial regions: left eye, right eye, nose, mouth center, and chin.

The depth feature is normalized by the person's current face depth so moving closer to or farther from the camera does not completely change the signature.

During recognition, the system computes both embeddings again and combines their scores:

- Face weight: 0.80
- Depth weight: 0.20
- Combined threshold: 0.72
- Face gate: 0.45

A weak face match cannot be rescued by depth alone. Identities enrolled before this multimodal change must be re-enrolled so they have a stored depth embedding.

The SQLite database adds a `depth_embeddings` table. The existing face embeddings remain in the `embeddings` table.
