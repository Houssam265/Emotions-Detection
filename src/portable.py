"""Exporte le modèle linéaire dans un fichier HTML autonome."""
import base64
import json
import joblib
import numpy as np
from .data import MODELS, ROOT, FR

def generate():
    vec, clf = joblib.load(MODELS / "baseline.joblib").steps
    vec, clf = vec[1], clf[1]
    matrix = np.column_stack((vec.idf_, clf.coef_.T)).astype("<f4")
    encoded = base64.b64encode(matrix.tobytes()).decode("ascii")
    page = (ROOT / "scripts" / "demo.html").read_text(encoding="utf8")
    for key, value in {"WORDS":vec.get_feature_names_out().tolist(), "MATRIX":encoded,
                       "BIAS":clf.intercept_.tolist(), "LABELS":FR}.items():
        page = page.replace("{{"+key+"}}", json.dumps(value, ensure_ascii=False).replace("<", "\\u003c"))
    (ROOT / "Demo_hors_ligne.html").write_text(page, encoding="utf8")


if __name__ == "__main__":
    generate()
