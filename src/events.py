"""Corpus de récits. Les identifiants d'auteur et les textes restent sous data/."""
import csv
import io
import re
import shutil
import urllib.request
import zipfile
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from .corpus import checksum, counts, key, unique, prepare
from .data import CLASSES, DATA, read

SOURCES = {
    "crowd.zip": ("https://www.romanklinger.de/data-sets/crowd-enVent2023.zip",
                  "61c22527795669a0556df8d7441d3a7bf13ef8b2266b0433881645e92bf885e6"),
    "isear.csv": ("https://raw.githubusercontent.com/JULIELab/ISEAR/master/isear.csv",
                  "ea0e627721756fa9e0fae4b077abb82a8671d000546daaeaf51cdff14c75b790")
}
COMMON = ("joy", "anger", "sadness", "fear", "disgust")


def fetch():
    DATA.mkdir(exist_ok=True)
    for name, (url, expected) in SOURCES.items():
        path = DATA/name
        if not path.exists():
            tmp = path.with_suffix(".part")
            with urllib.request.urlopen(url, timeout=180) as response, tmp.open("wb") as out:
                shutil.copyfileobj(response, out)
            if checksum(tmp) != expected:
                raise ValueError(f"Fichier téléchargé différent de la version attendue pour {name}.")
            tmp.replace(path)
        if checksum(path) != expected:
            raise ValueError(f"Empreinte incorrecte pour {name}.")


def clean_event(text):
    text = re.sub(r"\.{3,}|…", " ", text)
    text = re.sub(r"^\s*i felt\s+(?=when\b|that\b|if\b)", "", text, flags=re.I)
    return " ".join(text.split())


def events(excluded):
    records = []
    with zipfile.ZipFile(DATA/"crowd.zip") as archive:
        with archive.open("corpus/crowd-enVent_generation.tsv") as source:
            for row in csv.DictReader(io.TextIOWrapper(source, encoding="utf8"), delimiter="\t"):
                emotion = row["emotion"]
                if emotion == "no-emotion":
                    emotion = "neutral"
                if emotion not in CLASSES or key(row["generated_text"]) in excluded:
                    continue
                text = clean_event(row["hidden_emo_text"])
                if len(key(text).split()) >= 3 and row["prolific_id"]:
                    records.append((text, CLASSES.index(emotion), row["prolific_id"]))
    keep = unique(((t,y) for t,y,_ in records), excluded)
    return [records[i] for i,_,_ in keep]


def independent(excluded):
    def rows():
        with (DATA/"isear.csv").open(encoding="utf8", newline="") as f:
            for row in csv.DictReader(f):
                if row["Field1"] not in COMMON:
                    continue
                text = " ".join(re.sub(r"á\s*\n", " ", row["SIT"]).split())
                k = key(text)
                if len(k.split()) < 3 or re.match(r"^(no response|no answer|not applicable|no situation)\b", k):
                    continue
                yield text, CLASSES.index(row["Field1"])
    return [(t,y) for _,t,y in unique(rows(), excluded)]


def split_authors(rows):
    y = [label for _,label,_ in rows]
    groups = [author for _,_,author in rows]
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
    parts = [ids for _,ids in folds.split(np.zeros(len(rows)),y,groups)]
    return dict(train=np.concatenate(parts[:6]), selection=parts[6],
                calibration=parts[7], test=np.concatenate(parts[8:]))


def datasets(*, write_report=True):
    fetch()
    _, extra, previous_test = prepare(write_report=write_report)
    excluded = {key(t) for part in ("train","dev","test") for t in read(part)[0]}
    excluded.update(key(t) for t,_ in extra+previous_test)
    rows = events(excluded)
    splits = split_authors(rows)
    excluded.update(key(t) for t,_,_ in rows)
    other = independent(excluded)
    print({k:counts(rows[i][1] for i in idx) for k,idx in splits.items()},flush=True)
    print("ISEAR", counts(y for _,y in other), flush=True)
    return rows, splits, extra, other


def cache_events():
    from .bert import Cached, Encoded
    from .robust import context_model
    from .training import init
    device = init()
    rows, _, _, other = datasets()
    encoder, tokenizer = context_model()
    for name, samples in [("events",rows), ("isear",other)]:
        data = Encoded([s[0] for s in samples],tokenizer)
        Cached(data,encoder,name,device)
        print("Cache prêt",name,flush=True)


if __name__ == "__main__":
    cache_events()
