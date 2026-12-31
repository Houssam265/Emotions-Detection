"""Exécute ou reprend le projet depuis les étapes complètement évaluées."""
import argparse
import subprocess
import sys
from .data import ROOT, MODELS, RESULTS


def run(module, *args):
    print(">>>", module, *args, flush=True)
    subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, check=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["last","full"], default="last")
    parser.add_argument("--restart", action="store_true", help="Réentraîner les trois modèles.")
    parser.add_argument("--ablation", action="store_true", help="Comparer un autre réglage sur validation.")
    parser.add_argument("--robust", action="store_true",
                        help="Apprendre et calibrer les ensembles, sans régénérer de documents.")
    args=parser.parse_args()
    run("src.data")
    if args.robust:
        run("src.restore_bert")
        run("src.train_robust", "words")
        run("src.train_robust", "context")
        run("src.finalize")
        run("src.train_stories")
        run("unittest","discover","-s","tests","-v")
        return
    for key,weight in [("baseline","baseline.joblib"),("bilstm","bilstm.pt"),("bert","bert/model.safetensors")]:
        if not (args.restart or not (MODELS/weight).is_file() or not (RESULTS/f"{key}.json").is_file()):
            print(key, "déjà évalué. Utiliser --restart pour recommencer.")
            continue
        run("src."+key, *(["--mode", args.mode] if key=="bert" else []))
        run("src.build", "--no-zip")
    if args.ablation:
        run("src.ablations")
    run("src.build")
    run("unittest","discover","-s","tests","-v")


if __name__=="__main__":
    main()
