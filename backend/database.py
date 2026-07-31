"""
database.py
=========================================================
Connexion à la base de données PostgreSQL via SQLAlchemy.
"""

import os
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

# En Docker Compose, l'hôte sera le nom du service ("db"), pas "localhost".
DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://oocyte_user:oocyte_pass@localhost:5432/oocyte_db",
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """Dépendance FastAPI : fournit une session DB et la ferme après usage."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()