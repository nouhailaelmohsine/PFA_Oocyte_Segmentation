# syntax=docker/dockerfile:1
FROM python:3.11-slim

# Empêche Python de bufferiser stdout/stderr (logs visibles en direct
# avec `docker compose logs`) et n'écrit pas de fichiers .pyc inutiles.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Dépendances système minimales requises par opencv-python-headless
# et par certaines libs de traitement d'image/scientifiques.
RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libgl1 \
    && rm -rf /var/lib/apt/lists/*

# Torch CPU-only : ~200 Mo au lieu de ~2-3 Go pour la version CUDA.
# Docker Desktop (Windows/Mac) ne donne pas accès au GPU par défaut,
# donc la version CUDA ne servirait à rien ici et ralentit énormément
# le build. Si un jour vous déployez sur un vrai serveur GPU (Linux +
# NVIDIA Container Toolkit), remplacez cette ligne par l'installation
# CUDA correspondante.
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install \
    torch==2.7.1 \
    torchvision==0.22.1 \
    --index-url https://download.pytorch.org/whl/cpu

# Copier uniquement requirements.txt d'abord : permet à Docker de
# réutiliser le cache de la couche pip install tant que les
# dépendances ne changent pas (le code, lui, change souvent).
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Copier le reste du code de l'application.
COPY . .

# Ne pas exécuter le conteneur en root.
RUN useradd --create-home appuser \
    && mkdir -p /app/storage /app/checkpoints \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Healthcheck : Docker peut détecter si l'API ne répond plus.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]