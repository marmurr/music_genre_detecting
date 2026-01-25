from fastapi import APIRouter, UploadFile, File, HTTPException
import tempfile
import os
import joblib

from .service import GenreService

model = joblib.load("artifacts/xgb_best.pkl")
scaler = joblib.load("artifacts/scaler.pkl")
le = joblib.load("artifacts/label_encoder.pkl")
feature_cols = list(joblib.load("artifacts/feature_cols.pkl"))

service = GenreService(
    model=model,
    scaler=scaler,
    label_encoder=le,
    feature_cols=feature_cols,
)

router = APIRouter(prefix="/genre")

@router.post("/predict")
async def predict(file: UploadFile = File(...)):
    # 1) проверка расширения
    if not file.filename.lower().endswith(".wav"):
        raise HTTPException(status_code=400, detail="Only .wav files are supported")

    # 2) сохранить во временный файл
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp_path = tmp.name
            tmp.write(await file.read())

        # 3) предсказание по пути
        result = service.predict(tmp_path)

    finally:
        # 4) убрать временный файл
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    mean_proba = result.get("mean_proba")
    if mean_proba is not None and hasattr(mean_proba, "tolist"):
        mean_proba = mean_proba.tolist()

    return {
        "filename": file.filename,
        "genre": result["genre"],
        "class_id": result["class_id"],
        "segments": result["segments"],
        "mean_proba": mean_proba,
    }
