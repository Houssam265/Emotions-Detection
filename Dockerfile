FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/tmp/hf
WORKDIR /app

# Version CPU de PyTorch, sans les bibliothèques CUDA.
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt

COPY src/ src/
COPY models/ models/
COPY results/ results/
# BERT est reconstitué pendant la construction. Aucun téléchargement au démarrage.
# Le fichier de poids est créé pour root seul : le rendre lisible par l'application.
RUN python -m src.restore_bert && chmod -R a+rX models && rm -rf /tmp/hf

COPY app.py style.css ./
RUN useradd --create-home app && mkdir logs && chown app logs
USER app

ENV HF_HUB_OFFLINE=1 GRADIO_SERVER_NAME=0.0.0.0 GRADIO_SERVER_PORT=7860
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:7860/', timeout=4)"]
CMD ["python", "app.py"]
