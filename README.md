# Music Genre Detection

This repository provides a FastAPI-based service for predicting music genres from audio files. The system loads a trained XGBoost classifier together with preprocessing artifacts, extracts audio features from uploaded WAV files, and returns a genre prediction along with class probabilities.

## Overview

The project is designed to:
- accept a WAV audio file through a REST API,
- split the audio into short segments,
- extract handcrafted audio features using librosa,
- scale the feature vectors with a saved preprocessing scaler,
- classify the input with a pretrained model stored in the artifacts directory.

## What the service does

For each uploaded audio file, the pipeline:
1. loads the file and resamples it to a fixed sample rate,
2. divides it into fixed-length segments,
3. computes acoustic features such as chroma, RMS, spectral statistics, zero-crossing rate, harmony/percussive features, tempo, and 20 MFCC statistics,
4. combines the segment-level features into a feature matrix,
5. predicts the genre and returns the average class probabilities across segments.

## API

The service exposes a single prediction endpoint:

- POST /genre/predict

### Request
- Accepts an uploaded WAV file via multipart form-data.
- File field name: file

### Response
The API returns:
- filename
- genre
- class_id
- segments
- mean_proba

## Project structure

- main.py: application entry point
- genre_classification/: core package containing the API handlers, prediction service, DTO definitions, and audio feature utilities
- artifacts/: serialized model and preprocessing artifacts, including the trained classifier, scaler, label encoder, and feature columns

## Installation

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

Or with uv:

```bash
uv sync
```

## Running the service

Start the FastAPI application with Uvicorn:

```bash
uvicorn main:app --reload
```

The API will be available at:

```text
http://127.0.0.1:8000
```

## Example usage

### Using curl

```bash
curl -X POST "http://127.0.0.1:8000/genre/predict" \
  -F "file=@/path/to/audio.wav"
```

### Example response

```json
{
  "filename": "audio.wav",
  "genre": "rock",
  "class_id": 4,
  "segments": 3,
  "mean_proba": [0.12, 0.05, 0.81, 0.02]
}
```

## Technical details

The preprocessing and prediction logic is implemented in the following components:
- librosa-based feature extraction in genre_classification/utils.py
- segment-based transformation and inference in genre_classification/service.py
- FastAPI request handling in genre_classification/handlers.py

The classifier is loaded from artifacts/xgb_best.pkl, while the scaler and label encoder are loaded from the corresponding artifact files.

## License

This project is distributed under the MIT License. See the LICENSE file for more information.
