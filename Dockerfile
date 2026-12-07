# Image légère : Python officiel en version « slim »
FROM python:3.12-slim

# Pas de fichiers .pyc, logs affichés immédiatement
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SHOPBOT_DB=/app/data/shopbot.db

WORKDIR /app

# 1) Les dépendances d'abord : Docker garde cette couche en cache
#    tant que pyproject.toml ne change pas -> builds beaucoup plus rapides.
COPY pyproject.toml README.md ./
COPY shopbot ./shopbot
RUN pip install --no-cache-dir ".[ollama]"

# 2) Sécurité : on ne tourne pas en root dans le conteneur.
RUN useradd --create-home appuser && mkdir -p /app/data && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "shopbot.api:app", "--host", "0.0.0.0", "--port", "8000"]
