"""
models_db.py
=========================================================
Modèles SQLAlchemy (tables de la base de données).
À ne pas confondre avec les modèles PyTorch (dossier models/).

Schéma :
    users     : comptes (authentification)
    analyses  : historique des analyses de segmentation
    reports   : rapports PDF générés (archivage)
"""

import uuid
from datetime import datetime

from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, JSON, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import relationship

from database import Base


# ============================================================
# USERS
# ============================================================

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)
    username = Column(String(100), unique=True, index=True, nullable=False)
    email = Column(String(255), unique=True, index=True, nullable=False)
    hashed_password = Column(Text, nullable=False)
    role = Column(String(50), default="biologiste")  # "medecin" ou "biologiste"
    created_at = Column(DateTime, default=datetime.utcnow)

    analyses = relationship("Analysis", back_populates="owner")


# ============================================================
# ANALYSES
# ============================================================

class Analysis(Base):
    """
    Historique des analyses. L'id est un UUID : c'est le même
    identifiant utilisé côté API (analysis_id) et pour nommer les
    fichiers stockés sur disque (storage/analyses/<uuid>/...).
    """
    __tablename__ = "analyses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(Integer, ForeignKey("users.id"))

    image_name = Column(String(255), nullable=True)
    patient_id = Column(String(100), nullable=True)

    measures = Column(JSON)

    # Score morphologique (/10)
    score = Column(Float, nullable=True)

    # Etat morphologique
    status = Column(String(150), nullable=True)

    # Recommandation clinique associée au score de qualité (phrase libre,
    # ex. "Morphologie globalement normale.")
    recommendation = Column(Text, nullable=True)

    # Liste de messages lisibles décrivant chaque critère hors plage
    # normale (avec écart chiffré) — justifie le score dans le rapport.
    anomalies = Column(JSON, nullable=True)

    # Classification biologique
    classification = Column(String(100), nullable=True)

    # Niveau de confiance (%)
    confidence = Column(Float, nullable=True)

    # Justification textuelle de la classification automatique (phrase
    # libre, ex. "Corps polaire détecté...")
    reason = Column(Text, nullable=True)

    overlay_path = Column(Text, nullable=True)  # chemin de l'image overlay sur disque
    created_at = Column(DateTime, default=datetime.utcnow)

    owner = relationship("User", back_populates="analyses")
    reports = relationship("Report", back_populates="analysis")


# ============================================================
# REPORTS
# ============================================================

class Report(Base):
    """
    Un rapport PDF archivé pour une analyse donnée. Une analyse
    peut avoir plusieurs rapports (ex: régénéré avec un autre nom
    de clinicien).
    """
    __tablename__ = "reports"

    id = Column(Integer, primary_key=True, index=True)
    analysis_id = Column(UUID(as_uuid=True), ForeignKey("analyses.id"))
    pdf_path = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)

    analysis = relationship("Analysis", back_populates="reports")