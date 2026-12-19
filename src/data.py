"""Téléchargement contrôlé, regroupement d’Ekman et statistiques descriptives."""
import hashlib
import json
import statistics
import urllib.request
from collections import Counter
from pathlib import Path
from math import ceil

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CLASSES = ("joy", "anger", "sadness", "fear", "surprise", "disgust", "neutral")
FR = ("Joie", "Colère", "Tristesse", "Peur", "Surprise", "Dégoût", "Neutre")
SPLITS = ("train", "dev", "test")
BASE = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data/"
SHA = {
    "train.tsv": "1c254a142be5c00e80d819b9ae1bbd36d94b2eeb8f4b1271846508d57e57d9c5",
    "dev.tsv": "575489c079c9de1097062a01738f998590d6b7ead66dd1c9fd1d2ba01fd8bc62",
    "test.tsv": "0587b2dd8b27b97352adbfc3fb083d46005c8946657fdc2b1ca8b1cc7f1f8be4",
    "ekman_mapping.json": "d6b1fea382917c1685c42e1324a0344106be9390f52a3850ce032656d103a328",
    "emotions.txt": "45c3ef86782d2a4d7fedcd6d8c111aa0d0e94720689bd164fac94fefb4495a89",
}


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name, digest in SHA.items():
        path = RAW / name
        if not path.exists():
            with urllib.request.urlopen(BASE + name, timeout=90) as req:
                content = req.read()
            if hashlib.sha256(content).hexdigest() != digest:
                raise ValueError(f"Fichier distant modifié : {name}")
            path.write_bytes(content)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Contrôler le fichier local {path} et le retélécharger.")


def label_map():
    names = (RAW / "emotions.txt").read_text(encoding="utf8").splitlines()
    groups = json.loads((RAW / "ekman_mapping.json").read_text(encoding="utf8"))
    groups["neutral"] = ["neutral"]
    codes = {name: CLASSES.index(group) for group, labels in groups.items() for name in labels}
    return [codes[name] for name in names]


def regroup(labels, mapping):
    groups = {mapping[int(i)] for i in labels.split(",")}
    return next(iter(groups)) if len(groups) == 1 else None


def prepare():
    download()
    mapping = label_map()
    stats, seen, train_texts, lengths = {}, set(), set(), []
    for split in SPLITS:
        rows, counts, duplicates = [], Counter(), 0
        lines = (RAW / f"{split}.tsv").read_text(encoding="utf8").split("\n")
        for line in lines:
            if not line:
                continue
            message, labels, uid = line.rstrip("\r").rsplit("\t", 2)
            if uid in seen:
                raise ValueError(f"Identifiant en double : {uid}")
            seen.add(uid)
            y = regroup(labels, mapping)
            if y is None:
                continue
            if split == "train":
                train_texts.add(message)
            elif message in train_texts:
                duplicates += 1
            rows.append([message, y, uid])
            counts[CLASSES[y]] += 1
            lengths.append(len(message.split()))
        n = sum(bool(line) for line in lines)
        stats[split] = dict(raw=n, kept=len(rows), removed=n-len(rows),
                            counts={c: counts[c] for c in CLASSES}, exact_matches_train=duplicates)
        save_json(DATA / f"{split}.json", rows)
    sizes = [stats[s]["kept"] for s in SPLITS]
    if sizes != [39555, 4946, 4968]:
        raise ValueError(f"Effectifs différents de la fiche : {sizes}")
    stats["length"] = dict(median=statistics.median(lengths),
                           p95=sorted(lengths)[ceil(.95*len(lengths))-1])
    save_json(RESULTS / "data.json", stats)
    return stats


def read(split):
    path = DATA / f"{split}.json"
    if not path.exists():
        prepare()
    x, y, ids = zip(*json.loads(path.read_text(encoding="utf8")))
    return list(x), list(y), list(ids)


if __name__ == "__main__":
    print(json.dumps(prepare(), indent=2))
