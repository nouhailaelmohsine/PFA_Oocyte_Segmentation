"""
main.py
=========================================================
Point d'entrée de l'API FastAPI.

Lancer avec :
    uvicorn main:app --reload --port 8000

Documentation interactive auto-générée (Swagger) :
    http://localhost:8000/docs
"""

import base64
import io
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
    Depends,
)
from fastapi.security import HTTPBearer
from jose import jwt

from auth import (
    SECRET_KEY,
    ALGORITHM,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from inference import load_model, predict
from utils.morphometry import compute_morphometry, class_percentages
from quality_score import compute_quality_score
from report_generator import generate_pdf_report
from schemas import PredictResponse, ReportRequest
from auth import (
    USERNAME,
    PASSWORD,
    create_access_token,
)

from schemas import LoginRequest
# ============================================================
# Config
# ============================================================

PIXEL_SIZE_UM = None  # ex : 0.75 — à définir avec les données réelles du microscope
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

COLORS = np.array([
    [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0],
], dtype=np.uint8)

# ============================================================
# App & modèle (chargé une seule fois au démarrage)
# ============================================================

app = FastAPI(title="Oocyte Segmentation API")



security = HTTPBearer()


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # à restreindre en production à l'URL du frontend
    allow_methods=["*"],
    allow_headers=["*"],
)

model, device = load_model()

# Stockage en mémoire des analyses en cours (simple, suffisant pour un PFA).
# Pour une vraie prod, remplacer par Redis ou une table PostgreSQL.
_analysis_cache = {}


# ============================================================
# Helpers
# ============================================================

def _encode_png_base64(image_rgb_uint8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(image_rgb_uint8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Échec d'encodage PNG")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


def _overlay_mask(image_rgb: np.ndarray, mask: np.ndarray, alpha=0.5) -> np.ndarray:
    mask_rgb = COLORS[mask]
    overlay = cv2.addWeighted(image_rgb, 1 - alpha, mask_rgb, alpha, 0)
    return overlay

def verify_token(credentials):
    try:
        payload = jwt.decode(
            credentials.credentials,
            SECRET_KEY,
            algorithms=[ALGORITHM]
        )
        return payload

    except Exception:
        raise HTTPException(
            status_code=401,
            detail="Invalid token"
       )

@app.post("/login")
async def login(payload: LoginRequest):

    if (
        payload.username != USERNAME
        or payload.password != PASSWORD
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials"
        )

    token = create_access_token(
        {"sub": payload.username}
    )

    return {
        "access_token": token,
        "token_type": "bearer"
    }



# ============================================================
# Endpoint : /predict
# ============================================================

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(
    credentials=Depends(security),
    file: UploadFile = File(...)
):

    verify_token(credentials)

    if not file.content_type.startswith("image/"):
        raise HTTPException(400, "Le fichier envoyé n'est pas une image.")

    contents = await file.read()
    npimg = np.frombuffer(contents, np.uint8)
    image_bgr = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(400, "Impossible de lire l'image envoyée.")
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # --- Inférence ---
    mask, image_resized = predict(image_rgb, model, device)

    # --- Mesures & stats ---
    morpho = compute_morphometry(mask, pixel_size_um=PIXEL_SIZE_UM)
    stats = class_percentages(mask)

    measures_flat = {
        "diameter_oocyte_px": morpho["diameter_oocyte_px"],
        "diameter_ooplasme_px": morpho["diameter_ooplasme_px"],
        "diameter_pbi_px": morpho["diameter_pbi_px"],
        "zp_thickness_px": morpho["zp_thickness_px"],
        "pvs_thickness_px": morpho["pvs_thickness_px"],
        "diameter_oocyte_um": morpho.get("diameter_oocyte_um"),
        "diameter_ooplasme_um": morpho.get("diameter_ooplasme_um"),
        "diameter_pbi_um": morpho.get("diameter_pbi_um"),
        "zp_thickness_um": morpho.get("zp_thickness_um"),
        "pvs_thickness_um": morpho.get("pvs_thickness_um"),
    }

    # --- Score qualité ---
    quality = compute_quality_score(measures_flat, morpho.get("areas_um2"))

    # --- Visualisation ---
    overlay = _overlay_mask(image_resized, mask)

    # --- Cache pour le futur appel /report (évite de refaire l'inférence) ---
    analysis_id = str(uuid.uuid4())
    _analysis_cache[analysis_id] = {
        "overlay": overlay,
        "measures": measures_flat,
        "quality": quality,
        "stats": stats,
    }

    return PredictResponse(
        analysis_id=analysis_id,
        image_base64=_encode_png_base64(image_resized),
        mask_overlay_base64=_encode_png_base64(overlay),
        class_stats=stats,
        measures=measures_flat,
        quality=quality,
    )


# ============================================================
# Endpoint : /report
# ============================================================

@app.post("/report")
async def report_endpoint(
    payload: ReportRequest,
    credentials=Depends(security),
):

    verify_token(credentials)


    data = _analysis_cache.get(payload.analysis_id)
    if data is None:
        raise HTTPException(404, "Analyse introuvable ou expirée. Relancez /predict.")

    ok, buf = cv2.imencode(".png", cv2.cvtColor(data["overlay"], cv2.COLOR_RGB2BGR))
    image_bytes = buf.tobytes()

    output_path = CACHE_DIR / f"report_{payload.analysis_id}.pdf"
    generate_pdf_report(
        output_path=str(output_path),
        image_bytes=image_bytes,
        measures=data["measures"],
        quality=data["quality"],
        class_stats=data["stats"],
        patient_id=payload.patient_id,
        clinician_name=payload.clinician_name,
    )

    return FileResponse(
        output_path, media_type="application/pdf",
        filename="rapport_ovocyte.pdf",
    )


# ============================================================
# Healthcheck
# ============================================================

@app.get("/health")
async def health():
    return {"status": "ok", "device": device}


@app.post("/login")
async def login(payload: LoginRequest):

    if (
        payload.username != USERNAME
        or payload.password != PASSWORD
    ):
        raise HTTPException(
            status_code=401,
            detail="Invalid credentials"
        )

    token = create_access_token(
        {"sub": payload.username}
    )

    return {
        "access_token": token,
        "token_type": "bearer"
    }


