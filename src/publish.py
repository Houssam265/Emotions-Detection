"""Publie la démo sur Hugging Face Spaces, après connexion avec `hf auth login`.

static : page HTML autonome avec le modèle TF-IDF, gratuite pour tous les comptes.
gradio : application complète avec la fusion. Un abonnement Hugging Face est requis.
"""
import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from .data import MODELS, ROOT

CARD = """---
title: Émotions dans les textes
emoji: 💬
colorFrom: green
colorTo: blue
sdk: static
app_file: index.html
pinned: false
---

# Détection des émotions dans les textes

Projet de Deep Learning, ENSA Tétouan. Le modèle TF-IDF et régression logistique s'exécute dans
le navigateur. Les textes saisis ne sont pas envoyés à un serveur. Anglais uniquement.

Code et rapport : https://github.com/Houssam265/Emotions-Detection

Données d'entraînement : GoEmotions (Demszky et al., 2020), CC BY 4.0.
"""


def prepare(folder, sdk):
    """Rassemble uniquement les fichiers nécessaires au Space."""
    folder = Path(folder)
    if sdk == "static":
        shutil.copy(ROOT / "Demo_hors_ligne.html", folder / "index.html")
        (folder / "README.md").write_text(CARD, encoding="utf8")
    else:
        if not (MODELS / "bert" / "model.safetensors").exists():
            raise SystemExit("Exécuter d'abord python -m src.restore_bert.")
        for name in ("README.md", "app.py", "style.css"):
            shutil.copy(ROOT / name, folder / name)
        for name in ("src", "models", "results"):
            shutil.copytree(ROOT / name, folder / name, ignore=shutil.ignore_patterns(
                "__pycache__", "*.png", "bert_last.safetensors"))
        # Les Spaces sans GPU n'ont pas besoin des bibliothèques CUDA.
        requirements = (ROOT / "requirements.txt").read_text(encoding="utf8")
        (folder / "requirements.txt").write_text(
            "--extra-index-url https://download.pytorch.org/whl/cpu\n" + requirements, encoding="utf8")
    return sorted(p for p in folder.rglob("*") if p.is_file())


def publish(repo, sdk, dry_run=False):
    with TemporaryDirectory() as tmp:
        files = prepare(tmp, sdk)
        size = sum(p.stat().st_size for p in files) / 1e6
        print(f"{len(files)} fichiers, {size:.1f} Mo")
        if dry_run:
            for path in files:
                print(" ", path.relative_to(tmp).as_posix())
            return
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(repo, repo_type="space", space_sdk=sdk, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="space", folder_path=tmp,
                          commit_message="Publier la démonstration")
    print("En ligne :", f"https://huggingface.co/spaces/{repo}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Publier la démo sur Hugging Face Spaces.")
    parser.add_argument("repo", help="Identifiant du Space, par exemple nom/emotions")
    parser.add_argument("--sdk", choices=["static", "gradio"], default="static")
    parser.add_argument("--dry-run", action="store_true", help="Lister les fichiers sans publier.")
    args = parser.parse_args()
    publish(args.repo, args.sdk, args.dry_run)
