"""Mesures communes, dans l’ordre fixe des sept classes."""
import csv
import json
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from .data import CLASSES, RESULTS, read, save_json

LABELS = list(range(len(CLASSES)))


def macro(y, pred):
    return float(f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))


def evaluate(name, probabilities, history, config):
    texts, y, ids = read("test")
    probs = np.asarray(probabilities)
    if (probs.shape != (len(y), len(CLASSES)) or not np.isfinite(probs).all()
            or np.any(probs<0) or np.any(probs>1) or not np.allclose(probs.sum(1),1,atol=1e-5)):
        raise ValueError("Les probabilités doivent couvrir tout le test et les sept classes.")
    pred = probs.argmax(1)
    train = set(read("train")[0])
    mask = np.array([t not in train for t in texts])
    report = classification_report(y, pred, labels=LABELS, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    cm = confusion_matrix(y, pred, labels=LABELS)
    metrics = dict(model=name, config=config, history=history, report=report, confusion=cm.tolist(),
                   f1_macro=macro(y, pred), accuracy=report["accuracy"],
                   f1_without_duplicates=macro(np.asarray(y)[mask], pred[mask]))
    save_json(RESULTS / f"{name}.json", metrics)
    with (RESULTS / f"{name}_predictions.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["id", "reference", "prediction", *CLASSES])
        for uid, gold, guess, prob in zip(ids, y, pred, probs):
            writer.writerow([uid, CLASSES[gold], CLASSES[guess], *map(float, prob)])
    print(name, "F1 macro", round(metrics["f1_macro"], 4), "accuracy", round(report["accuracy"], 4))
    return metrics


def reports(extended=False):
    names = ("baseline", "bilstm", "bert") + (("robust","fusion","logpool") if extended else ())
    return {name: json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))
            for name in names if (RESULTS / f"{name}.json").exists()}
