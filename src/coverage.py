"""Ensembles de prédiction par classe. Aucun choix de seuil sur le test."""
import csv
import json
from math import ceil
import numpy as np
from .data import CLASSES, RESULTS, DATA, read, save_json
from .reliability import validate
from .robust import pool, scale
from .train_robust import validation_split


def class_cutoffs(y, raw, target=.90):
    """Rang conforme de 1-p sur les vrais exemples de chaque classe."""
    if not 0 < target < 1:
        raise ValueError("La cible doit être comprise entre zéro et un.")
    y = np.asarray(y)
    p = validate(raw, len(y))
    limits = []
    for index in range(len(CLASSES)):
        values = np.sort(p[y==index, index])
        rank = ceil((len(values)+1)*target)
        limits.append(float(values[-rank]) if rank<=len(values) else 0.)
    return limits


def coverage_report(y, raw, limits):
    y = np.asarray(y)
    sets = validate(raw,len(y)) >= np.asarray(limits)
    hits = sets[np.arange(len(y)),y]
    sizes = sets.sum(1)
    return dict(coverage=float(hits.mean()), mean_size=float(sizes.mean()),
                counts=np.bincount(sizes,minlength=8).tolist(),
                by_class={key:dict(hits=int(hits[y==i].sum()), n=int((y==i).sum()))
                          for i,key in enumerate(CLASSES)})


def audit():
    profiles = json.loads((RESULTS/"selection.json").read_text(encoding="utf8"))["models"]
    dev, labels, _ = read("dev")
    _, calibration = validation_split(dev,labels)
    target = .90
    runs = {}
    for name, cfg in profiles.items():
        words, context = [np.mean([np.load(DATA/"robust"/f"{kind}_{s}.npy")
                                    for s in cfg["seeds"]],axis=0) for kind in ("words","context")]
        raw = pool(words,context,cfg)
        limits = class_cutoffs(np.array(labels)[calibration],raw[calibration],target)
        runs[name] = dict(limits=limits, temperature=cfg["temperature"])
    # Même règle que dans l'application. Inverser la température avant de comparer.
    _, gold, ids = read("test")
    for name, row in runs.items():
        with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as stream:
            records = list(csv.DictReader(stream))
        if [r["id"] for r in records]!=ids or [r["reference"] for r in records]!=[CLASSES[i] for i in gold]:
            raise ValueError("Identifiants ou annotations du test incohérents.")
        p = np.array([[float(r[c]) for c in CLASSES] for r in records])
        row["test"] = coverage_report(gold,scale(p,1/row["temperature"]),row["limits"])
    save_json(RESULTS/"coverage.json",dict(target=target,models=runs))


if __name__ == "__main__":
    audit()
