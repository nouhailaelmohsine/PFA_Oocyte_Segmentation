"""
main.py
=========================================================
Point d'entrée de l'API FastAPI.

Lancer avec :
    uvicorn main:app --reload --port 8000

Documentation interactive auto-générée (Swagger) :
    http://localhost:8000/docs

Changements par rapport à la version précédente :
  - "anomalies" (liste de messages justifiant le score qualité) est
    désormais stocké dans Analysis (voir models_db.py : colonne
    anomalies) et relu tel quel dans /report.
"""

import base64
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import (
    FastAPI,
    UploadFile,
    File,
    Form,
    HTTPException,
    Depends,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from sqlalchemy.orm import Session
from classification_v2 import classify_oocyte_v2

from database import get_db, engine, Base
from models_db import User, Analysis, Report
from auth import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
)
from inference import load_model, predict
from utils.morphometry import compute_morphometry, class_percentages
from quality_score import compute_quality_score
from report_generator import generate_pdf_report
from schemas import (
    PredictResponse, ReportRequest,
    RegisterRequest, LoginRequest, TokenResponse, UserOut,
)
from ml_classification import classify_oocyte
# ============================================================
# Config
# ============================================================



STORAGE_DIR = Path("storage/analyses")
STORAGE_DIR.mkdir(parents=True, exist_ok=True)

COLORS = np.array([
    [0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 255, 0], [255, 0, 255],
], dtype=np.uint8)

# ============================================================
# App & modèle (chargé une seule fois au démarrage)
# ============================================================

app = FastAPI(title="Oocyte Segmentation API")

# Crée les tables (users, analyses, reports) si elles n'existent pas.
Base.metadata.create_all(bind=engine)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],       # à restreindre en production à l'URL du frontend
    allow_methods=["*"],
    allow_headers=["*"],
)

model, device = load_model()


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
    return cv2.addWeighted(image_rgb, 1 - alpha, mask_rgb, alpha, 0)


# ============================================================
# Authentification
# ============================================================

@app.post("/register", response_model=UserOut, status_code=201)
async def register(payload: RegisterRequest, db: Session = Depends(get_db)):

    if db.query(User).filter(User.username == payload.username).first():
        raise HTTPException(409, "Ce nom d'utilisateur existe déjà.")

    if db.query(User).filter(User.email == payload.email).first():
        raise HTTPException(409, "Cet email est déjà utilisé.")

    if len(payload.password) < 6:
        raise HTTPException(400, "Le mot de passe doit contenir au moins 6 caractères.")

    user = User(
        username=payload.username,
        email=payload.email,
        hashed_password=hash_password(payload.password),
        role=payload.role,
    )
    db.add(user)
    db.commit()
    db.refresh(user)

    return user


@app.post("/login", response_model=TokenResponse)
async def login(payload: LoginRequest, db: Session = Depends(get_db)):

    user = db.query(User).filter(User.username == payload.username).first()

    if user is None or not verify_password(payload.password, user.hashed_password):
        raise HTTPException(401, "Nom d'utilisateur ou mot de passe incorrect.")

    token = create_access_token({"sub": user.username})
    return TokenResponse(access_token=token)


# ============================================================
# Endpoint : /predict
# ============================================================

@app.post("/predict", response_model=PredictResponse)
async def predict_endpoint(
    file: UploadFile = File(...),
    pixel_size_um: float = Form(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):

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
    morpho = compute_morphometry(mask, pixel_size_um=pixel_size_um)
    stats = class_percentages(mask, num_classes=6)

    # Calcul des mesures GV
    from utils.morphometry import compute_gv_measures
    gv_measures = compute_gv_measures(mask, gv_class=5, pixel_size_um=pixel_size_um)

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
        # --- Ajouts v2 pour la GV (utilisant gv_measures) ---
        "has_gv": gv_measures.get("has_gv", False),
        "diameter_gv_px": gv_measures.get("diametre_equivalent_px", 0.0),
        "diameter_gv_um": gv_measures.get("diametre_equivalent_um"),
        "area_gv_px": gv_measures.get("aire_px2", 0.0),
    }

    quality = compute_quality_score(
        measures_flat,
        morpho.get("areas_um2")
    )

    # --- Structure pour classify_oocyte_v2 ---
    morpho_v2 = {
        "corps_polaire": {
            "has_pbi": measures_flat["diameter_pbi_px"] >= 5.0
        },
        "gv": {
            "has_gv": measures_flat["has_gv"]
        }
    }

    classification = classify_oocyte_v2(morpho_v2)

    overlay = _overlay_mask(image_resized, mask)

    # --- Créer la ligne d'analyse en base (id = UUID, utilisé aussi pour les fichiers) ---
    analysis = Analysis(
        user_id=current_user.id,
        image_name=file.filename,
        measures=measures_flat,

        score=quality["score"],
        status=quality["status"],
        recommendation=quality.get("recommendation"),
        anomalies=quality.get("anomalies", []),

        classification=classification["classification"],
        confidence=classification["confidence"],
        reason=classification.get("reason"),
    )
    db.add(analysis)
    db.commit()
    db.refresh(analysis)

    # --- Sauvegarde de l'overlay sur disque (persistant, contrairement à un cache mémoire) ---
    analysis_dir = STORAGE_DIR / str(analysis.id)
    analysis_dir.mkdir(parents=True, exist_ok=True)
    overlay_path = analysis_dir / "overlay.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    analysis.overlay_path = str(overlay_path)
    db.commit()

    return PredictResponse(
        analysis_id=str(analysis.id),
        image_base64=_encode_png_base64(image_resized),
        mask_overlay_base64=_encode_png_base64(overlay),
        class_stats=stats,
        measures=measures_flat,
        quality=quality,
        classification=classification,
    )


# ============================================================
# Endpoint : /report
# ============================================================

@app.post("/report")
async def report_endpoint(
    payload: ReportRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):

    analysis = db.query(Analysis).filter(Analysis.id == payload.analysis_id).first()
    if analysis is None:
        raise HTTPException(404, "Analyse introuvable.")

    if analysis.user_id != current_user.id:
        raise HTTPException(403, "Cette analyse ne vous appartient pas.")

    if not analysis.overlay_path or not Path(analysis.overlay_path).exists():
        raise HTTPException(410, "Image de l'analyse introuvable sur le serveur.")

    with open(analysis.overlay_path, "rb") as f:
        image_bytes = f.read()

    # recommendation, anomalies et reason relus depuis la base (calculés
    # une seule fois au moment de /predict, jamais recréés à la volée ici).
    quality = {
        "score": analysis.score,
        "status": analysis.status,
        "recommendation": analysis.recommendation or "Non disponible.",
        "flags": {},
        "anomalies": analysis.anomalies or [],
    }
    classification = {
        "classification": analysis.classification or "Indéterminé",
        "confidence": analysis.confidence if analysis.confidence is not None else 0.0,
        "reason": analysis.reason or "Justification non disponible.",
    }

    pdf_path = STORAGE_DIR / str(analysis.id) / "rapport.pdf"
    generate_pdf_report(
        output_path=str(pdf_path),
        image_bytes=image_bytes,
        measures=analysis.measures,
        quality=quality,
        class_stats={},
        patient_id=payload.patient_id or analysis.patient_id,
        clinician_name=payload.clinician_name or current_user.username,
        classification=classification,
    )

    # --- Archiver le rapport en base ---
    report_row = Report(analysis_id=analysis.id, pdf_path=str(pdf_path))
    db.add(report_row)
    db.commit()

    return FileResponse(
        pdf_path, media_type="application/pdf",
        filename="rapport_ovocyte.pdf",
    )


# ============================================================
# Historique
# ============================================================

@app.get("/history")
async def history_endpoint(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    rows = (
        db.query(Analysis)
        .filter(Analysis.user_id == current_user.id)
        .order_by(Analysis.created_at.desc())
        .all()
    )
    return [
        {
            "id": str(r.id),
            "image_name": r.image_name,
            "patient_id": r.patient_id,
            "score": r.score,
            "status": r.status,
            "classification": r.classification,
            "confidence": r.confidence,
            "created_at": r.created_at.isoformat(),
        }
        for r in rows
    ]


# ============================================================
# Healthcheck
# ============================================================

@app.get("/health")
async def health():
    return {"status": "ok", "device": device}