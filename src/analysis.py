"""Incertitude du F1 macro et comparaison appariée des prédictions."""
import csv
import numpy as np
from .data import CLASSES, RESULTS, save_json


def predictions(name):
    with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    return {r["id"]:(CLASSES.index(r["reference"]), CLASSES.index(r["prediction"])) for r in rows}


def bootstrap(runs, repeats=2000, *, save=True):
    """Un même tirage de commentaires est partagé par tous les modèles."""
    inputs = {name:predictions(name) for name in runs}
    ref = inputs["baseline"]
    ids = list(ref)
    gold = np.array([ref[k][0] for k in ids])
    n = len(CLASSES)
    arrays = {}
    for name, answers in inputs.items():
        if not (len(answers) == len(ids) == 4968 and all(answers[k][0]==ref[k][0] for k in ids)):
            raise ValueError(f"Test incompatible pour {name}")
        arrays[name] = gold*n + np.array([answers[k][1] for k in ids])
    rng = np.random.default_rng(42)
    scores = {key:np.empty(repeats) for key in runs}
    per_class = {key:np.empty((repeats,n)) for key in runs}
    for j in range(repeats):
        sample = rng.integers(0, len(ids), size=len(ids))
        for name, pairs in arrays.items():
            cm = np.bincount(pairs[sample], minlength=n*n).reshape(n,n)
            denom = cm.sum(0)+cm.sum(1)
            per_class[name][j] = 2*cm.diagonal()/np.maximum(denom,1)
            scores[name][j] = per_class[name][j].mean()
    out = {}
    for name, values in scores.items():
        delta = values - scores["baseline"]
        out[name] = dict(f1_ci=np.quantile(values,[.025,.975]).tolist(),
                         delta=runs[name]["f1_macro"]-runs["baseline"]["f1_macro"],
                         delta_ci=np.quantile(delta,[.025,.975]).tolist())
    if "bert" in scores and "bilstm" in scores:
        out["bert"]["vs_bilstm_ci"] = np.quantile(
            scores["bert"]-scores["bilstm"], [.025,.975]).tolist()
    for name in ("fusion","robust","logpool"):
        if name in scores:
            out[name]["by_class"] = {
                label: {"f1_ci": np.quantile(per_class[name][:,i], [.025,.975]).tolist()}
                for i, label in enumerate(CLASSES)}
            for ref in (("bert","bilstm","fusion") if name=="logpool" else ("bert","bilstm")):
                if ref in scores:
                    out[name][f"vs_{ref}_ci"] = np.quantile(
                        scores[name]-scores[ref], [.025,.975]).tolist()
                    differences = per_class[name] - per_class[ref]
                    for i, label in enumerate(CLASSES):
                        out[name]["by_class"][label][f"vs_{ref}_ci"] = np.quantile(
                            differences[:,i], [.025,.975]).tolist()
    filename = "bootstrap_all.json" if "robust" in scores else "bootstrap.json"
    if save:
        save_json(RESULTS / filename, {"repeats":repeats, "seed":42, "models":out})
    return out
