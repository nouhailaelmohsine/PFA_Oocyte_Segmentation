"""
schemas.py
=========================================================
Modèles Pydantic définissant le contrat JSON entre le backend
(FastAPI) et le frontend (React). À partager avec votre binôme
AVANT de coder les deux côtés, pour éviter les allers-retours.
"""

from typing import Optional, Dict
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
    # Version pixels (toujours disponible, même sans échelle connue)
    diameter_oocyte_px: float
    diameter_ooplasme_px: float
    diameter_pbi_px: float
    zp_thickness_px: float
    pvs_thickness_px: float


class QualityResult(BaseModel):
    score: float                 # note sur 10
    status: str                  # ex: "MATURE (stade MII confirmé)"
    recommendation: str          # ex: "Éligible pour ICSI"
    flags: Dict[str, bool]       # ex: {"zp_normal": True, "diameter_normal": True}


class PredictResponse(BaseModel):
    analysis_id: str             # identifiant unique de cette analyse
    image_base64: str            # image redimensionnée (512x512), encodée PNG base64
    mask_overlay_base64: str      # image + masque superposé, prête à afficher
    class_stats: Dict[str, ClassStat]
    measures: Measures
    quality: QualityResult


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