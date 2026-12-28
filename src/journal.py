"""Journal local des requêtes. Le texte saisi n'est jamais enregistré."""
import json
import logging
import os
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from .data import ROOT

LOGGER = logging.getLogger("emotions.requetes")
LOGGER.setLevel(logging.INFO)
LOGGER.propagate = False


def configure():
    """EMOTIONS_LOG choisit le fichier. La valeur 0 désactive le journal."""
    for handler in list(LOGGER.handlers):
        LOGGER.removeHandler(handler)
        handler.close()
    target = os.environ.get("EMOTIONS_LOG", str(ROOT / "logs" / "requetes.jsonl"))
    if target == "0":
        return None
    path = Path(target)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Trois fichiers de 1 Mo au plus. Les plus anciens sont remplacés.
        handler = RotatingFileHandler(path, maxBytes=1_000_000, backupCount=2, encoding="utf8")
    except OSError as error:
        print("Journal désactivé :", error, flush=True)
        return None
    handler.setFormatter(logging.Formatter("%(message)s"))
    LOGGER.addHandler(handler)
    return path


def record(model, text, seconds, scores=None, uncertain=False):
    """Une ligne JSON par requête, avec la longueur du texte mais pas son contenu."""
    if not LOGGER.handlers:
        return
    row = dict(date=datetime.now(timezone.utc).isoformat(timespec="seconds"), modele=model,
               caracteres=len(text or ""), duree_ms=round(1000*seconds, 1),
               statut="ok" if scores else "refus")
    if scores:
        top = max(scores, key=scores.get)
        row.update(emotion=top, confiance=round(scores[top], 4), incertain=uncertain)
    LOGGER.info(json.dumps(row, ensure_ascii=False))
