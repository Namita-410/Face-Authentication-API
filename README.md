# Face Authentication API

A FastAPI service that verifies whether two face images belong to the same person using DeepFace and Facenet model.

## What it does
- Accepts two face images
- Detects faces in both images
- Extracts face embeddings using Facenet
- Computes similarity score
- Returns same person or different person verdict

## Project Structure
- `train_model.py` — builds and saves model configuration
- `test_model.py` — test face verification with your own images
- `app.py` — FastAPI web service

## How to run

**Install dependencies:**
```bash
pip install -r requirements.txt
```

**Step 1 — Setup model:**
```bash
python train_model.py
```

**Step 2 — Test with images:**
```bash
python test_model.py
```

**Step 3 — Start API:**
```bash
uvicorn app:app --reload
```

## API Endpoint

**POST /verify**

Upload two face images and get verification result.

**Sample Response:**
```json
{
  "verification_result": "same person",
  "similarity_score": 0.8167,
  "distance": 0.1833,
  "threshold": 0.4,
  "bounding_boxes": {
    "image1": {"x": 56, "y": 46, "w": 115, "h": 115},
    "image2": {"x": 45, "y": 46, "w": 108, "h": 108}
  },
  "model_used": "Facenet"
}
```

## Tech Stack
- Python
- FastAPI
- DeepFace
- Facenet
- OpenCV
- NumPy
