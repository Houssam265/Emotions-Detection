"""Régénère les livrables sans entraînement et assemble une archive portable."""
import argparse
import hashlib
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED
from . import data, figures, portable, report
from .data import ROOT, MODELS, RESULTS, save_json
from .evaluate import reports


def package():
    weights = {}
    for path in sorted(MODELS.rglob("*")):
        if path.is_file() and "ablation" not in path.name:
            with path.open("rb") as f:
                weights[path.relative_to(ROOT).as_posix()] = hashlib.file_digest(f, "sha256").hexdigest()
    save_json(RESULTS/"poids_sha256.json", weights)
    files = [ROOT/p for p in ["README.md","requirements.txt","app.py","style.css","Demo_hors_ligne.html",
                              "Projet_Colab.ipynb",".gitignore",".gitattributes",
                              "Dockerfile","compose.yaml",".dockerignore"]]
    files.extend([ROOT/k for k in weights])
    files.append(ROOT/"docs/Rapport.pdf")
    for folder in ("src","scripts","tests","results"):
        files.extend(f for f in (ROOT/folder).rglob("*") if f.is_file() and "__pycache__" not in f.parts
                     and f.name not in {"slides.py", "verify_slides.ps1"}
                     and not f.name.startswith("~$"))
    with ZipFile(ROOT/"Sources_Colab.zip","w",ZIP_DEFLATED) as light:
        for f in files:
            if ((f.parent == ROOT and f.suffix != ".html")
                    or f.relative_to(ROOT).parts[0] in ("src","tests","scripts") or f.suffix == ".md"):
                light.write(f, f.relative_to(ROOT))
    files.append(ROOT/"Sources_Colab.zip")
    with ZipFile(ROOT/"Projet_Emotions.zip","w",ZIP_DEFLATED,compresslevel=3) as out:
        for f in files:
            out.write(f, f.relative_to(ROOT), compress_type=ZIP_STORED if f.suffix==".safetensors" else ZIP_DEFLATED)
    print("Archive terminée.")


def build(archive=True):
    if not (RESULTS/"data.json").exists() or not (data.RAW/"ekman_mapping.json").exists():
        data.prepare()
    (ROOT/"docs").mkdir(exist_ok=True)
    figures.generate()
    portable.generate()
    report.generate()
    if archive:
        package()
    print("Évaluations intégrées", list(reports()))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--no-zip",action="store_true")
    build(not parser.parse_args().no_zip)
