# CatDog Local Inference App

This folder contains a minimal local deployment:
- Backend: FastAPI + TensorFlow model inference
- Frontend: single static HTML page for image upload and prediction

## 1) Sync artifacts from Colab to local

Your training outputs are on Colab remote filesystem (for each run):
- /content/CatAndDog/runs/run_YYYYMMDD_HHMMSS/checkpoints/best_finetune.keras
- /content/CatAndDog/runs/run_YYYYMMDD_HHMMSS/logs/training_log.csv

Run this in your Colab notebook to download one run as zip:

```python
import shutil
from google.colab import files

# Replace this with the printed RUN_DIR from your training
run_dir = "/content/CatAndDog/runs/run_YYYYMMDD_HHMMSS"
zip_base = "/content/catdog_artifacts"
shutil.make_archive(zip_base, "zip", root_dir=run_dir)
files.download(zip_base + ".zip")
```

Then extract locally, and copy model file to:
- app/backend/models/best_finetune.keras

## 2) Start backend

From workspace root:

```bash
cd app
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Health endpoint:
- http://127.0.0.1:8000/health

## 3) Open frontend

Open file in browser:
- app/frontend/index.html

Or serve it locally (optional):

```bash
cd app/frontend
python -m http.server 5500
```

Then open:
- http://127.0.0.1:5500

## 4) API usage

POST image file to:
- /predict

Response example:

```json
{
  "label": "Dog",
  "dog_probability": 0.9821,
  "cat_probability": 0.0179
}
```

## Notes

- If your model path differs, set env var MODEL_PATH when starting backend.
- This setup is for local dev; add auth/rate limit before production usage.
