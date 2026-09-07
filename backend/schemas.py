"""
schemas.py
=========================================================
Modèles Pydantic définissant le contrat JSON entre le backend
(FastAPI) et le frontend (React). À partager avec votre binôme
AVANT de coder les deux côtés, pour éviter les allers-retours.

⚠️ Ajout : QualityResult.anomalies — liste de messages lisibles
décrivant chaque critère morphométrique hors plage normale (avec
écart chiffré), pour justifier le score affiché côté frontend et
dans le rapport PDF.
"""

from typing import List, Optional, Dict
from pydantic import BaseModel


class ClassStat(BaseModel):
    pixels: int
    percentage: float


class Measures(BaseModel):
    diameter_oocyte_um: Optional[float] = None
    diameter_ooplasme_um: Optional[float] = None
    diameter_pbi_um: Optional[float] = None
    zp_thickness_um: Optional[float] = None
    pvs_thickness_um: Optional[float] = None
    diameter_gv_um: Optional[float] = None
    # Version pixels (toujours disponible, même sans échelle connue)
    diameter_oocyte_px: float
    diameter_ooplasme_px: float
    diameter_pbi_px: float
    zp_thickness_px: float
    pvs_thickness_px: float
    diameter_gv_px: Optional[float] = 0.0
    has_gv: Optional[bool] = False
    area_gv_px: Optional[float] = 0.0



class QualityResult(BaseModel):
    score: Optional[float] = None              # note sur 10
    status: str                  # ex: "MATURE (stade MII confirmé)"
    recommendation: str          # ex: "Éligible pour ICSI"
    flags: Dict[str, bool]       # ex: {"zp_normal": True, "diameter_normal": True}
    anomalies: List[str] = []    # ex: ["Diamètre de l'ooplasme : 166.4 µm — ..."]

class ClassificationResult(BaseModel):
    classification: str
    confidence: float
    reason: str

class PredictResponse(BaseModel):
    analysis_id: str
    image_base64: str
    mask_overlay_base64: str
    class_stats: Dict[str, ClassStat]
    measures: Measures
    quality: QualityResult
    classification: ClassificationResult


class ReportRequest(BaseModel):
    analysis_id: str              # permet de retrouver l'analyse déjà calculée
    patient_id: Optional[str] = None
    clinician_name: Optional[str] = None


# ============================================================
# Authentification
# ============================================================

class RegisterRequest(BaseModel):
    username: str
    email: str
    password: str
    role: Optional[str] = "biologiste"  # "medecin" ou "biologiste"


class LoginRequest(BaseModel):
    username: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class UserOut(BaseModel):
    username: str
    email: str
    role: str

    class Config:
        from_attributes = True