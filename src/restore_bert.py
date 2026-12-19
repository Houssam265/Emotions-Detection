"""Reconstitue le modèle évalué avec les couches ajustées du dépôt."""
from pathlib import Path
from tempfile import TemporaryDirectory

from safetensors.torch import load_file

from .bert import pretrained
from .data import MODELS


def restore():
    target = MODELS / "bert"
    if (target / "model.safetensors").exists():
        print("Le modèle BERT est déjà installé.")
        return
    trained = load_file(str(MODELS / "bert_last.safetensors"))
    model, tokenizer = pretrained(dropout=.2)
    expected = {key for key in model.state_dict()
                if key.startswith(("bert.encoder.layer.11.", "bert.pooler.", "classifier."))}
    if set(trained) != expected:
        raise ValueError("Les paramètres ajustés de BERT sont incomplets ou incompatibles.")
    model.load_state_dict(trained, strict=False)
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=MODELS) as tmp:
        tokenizer.save_pretrained(tmp)
        model.save_pretrained(tmp, safe_serialization=True)
        # Déplacer le fichier de poids en dernier pour éviter un chargement partiel.
        for path in sorted(Path(tmp).iterdir(), key=lambda p: p.name == "model.safetensors"):
            path.replace(target / path.name)
    print("BERT est prêt. Relancez l’application pour actualiser le menu.")


if __name__ == "__main__":
    restore()
