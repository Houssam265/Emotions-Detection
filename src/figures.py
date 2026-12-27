"""Figures et tableau de comparaison produits à partir des résultats mesurés."""
import csv
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from .data import RESULTS, CLASSES, FR
from .evaluate import reports

DARK, TEAL, AMBER = "#122D46", "#087E78", "#DB7846"
SHORT = {"baseline":"TF-IDF", "bilstm":"BiLSTM", "bert":"BERT"}
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor":"#CED7DF", "text.color": DARK, "axes.labelcolor":DARK,
                     "xtick.color": DARK, "ytick.color": DARK, "axes.titlesize":13,
                     "axes.titleweight":"bold"})


def export(fig, name):
    fig.tight_layout(pad=1.2)
    fig.savefig(RESULTS / (name + ".png"), dpi=175, facecolor="white")
    plt.close(fig)


def curves(name, history, best):
    """Perte et F1. Les anciens historiques ne contiennent pas les mesures ajoutées."""
    fig, axes = plt.subplots(1,2,figsize=(9,3.4))
    epochs = [e["epoch"] for e in history]
    detailed = "dev_loss" in history[0]
    panels = [("Perte pondérée", [("train_loss" if detailed else "loss","Entraînement",DARK),
                                  ("dev_loss","Validation",TEAL)]),
              ("F1 macro", [("train_f1","Entraînement",DARK),("dev_f1","Validation",TEAL)])]
    for ax, (title, lines) in zip(axes, panels):
        for key, label, color in lines:
            if key in history[0]:
                ax.plot(epochs, [e[key] for e in history], "o-", color=color, label=label)
        ax.set_xticks(epochs)
        ax.set_title(title)
        ax.set_xlabel("Époque")
        ax.grid(alpha=.2)
        ax.axvline(best, color=AMBER, linestyle="--")
        ax.legend(frameon=False, fontsize=9)
    export(fig,"courbe_"+name)


def ensemble_curves():
    """Une ligne par famille de la fusion, un tracé par graine, un losange à l'époque retenue."""
    families = [("words","BiLSTM"),("context","Contextuel")]
    runs = {kind: [json.loads(p.read_text(encoding="utf8"))
                   for p in sorted((RESULTS/"curves").glob(f"{kind}_*.json"))] for kind,_ in families}
    if not all(runs.values()):
        return
    fig, axes = plt.subplots(2,2,figsize=(9,6.4))
    for row, (kind, label) in zip(axes, families):
        for ax, title, keys in zip(row, ("perte pondérée","F1 macro"),
                                   (("train_loss","dev_loss"),("train_f1","selection_f1"))):
            for i, run in enumerate(runs[kind]):
                epochs = [e["epoch"] for e in run["history"]]
                for key, part, color in zip(keys, ("Entraînement","Validation (sélection)"), (DARK,TEAL)):
                    values = [e[key] for e in run["history"]]
                    ax.plot(epochs, values, "-", color=color, alpha=.75, label=None if i else part)
                    best = run["best_epoch"]
                    ax.plot(best, values[best-1], "D", color=AMBER, markersize=5)
            ax.set_xticks(range(1, 1+max(len(r["history"]) for r in runs[kind])))
            ax.set_title(f"{label} · {title}")
            ax.set_xlabel("Époque")
            ax.grid(alpha=.2)
            ax.legend(frameon=False, fontsize=9)
    export(fig,"courbe_fusion")


def learning_curves(runs):
    for name in ("bilstm","bert"):
        if name not in runs:
            continue
        run = runs[name]
        path = RESULTS / "curves" / f"{name}.json"
        # Un entraînement récent contient déjà toutes les mesures.
        if "dev_loss" not in run["history"][0] and path.exists():
            run = json.loads(path.read_text(encoding="utf8"))
        curves(name, run["history"], run["config"]["best_epoch"])
    ensemble_curves()


def generate():
    stats = json.loads((RESULTS / "data.json").read_text(encoding="utf8"))
    runs = reports()
    fig, ax = plt.subplots(figsize=(9, 3.7))
    values = [stats["train"]["counts"][c] for c in CLASSES]
    order = np.argsort(values)
    bars = ax.barh(np.array(FR)[order], np.array(values)[order], height=.64,
                   color=[AMBER if values[i] < 600 else TEAL for i in order])
    ax.bar_label(bars, padding=6)
    ax.set_xlim(0, max(values)*1.18)
    ax.set_title("Commentaires par classe dans l’entraînement", loc="left")
    ax.xaxis.set_visible(False)
    ax.spines["bottom"].set_visible(False)
    export(fig, "distribution")

    with (RESULTS / "comparaison.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["modele","dev_f1","test_f1","accuracy","test_f1_sans_doublons"])
        for name, run in runs.items():
            writer.writerow([name, run["config"]["dev_f1"], run["f1_macro"],
                             run["accuracy"], run["f1_without_duplicates"]])
    fig, ax = plt.subplots(figsize=(10, 4.2))
    width = .75/len(runs)
    for i, (name, run) in enumerate(runs.items()):
        vals = [run["report"][k]["f1-score"]*100 for k in CLASSES]
        ax.bar(np.arange(7)+(i-(len(runs)-1)/2)*width, vals, width,
               label=SHORT[name], color=[DARK,TEAL,AMBER][i])
    ax.set_xticks(range(7), FR)
    ax.set_ylim(0,100)
    ax.set_ylabel("F1 sur le test (%)")
    ax.legend(ncol=3, frameon=False)
    ax.grid(axis="y", alpha=.18)
    export(fig, "f1_classes")
    for name, run in runs.items():
        cm = np.asarray(run["confusion"])
        normalized = cm / cm.sum(axis=1, keepdims=True)
        fig, ax = plt.subplots(figsize=(7, 5.7))
        ax.imshow(normalized, cmap="GnBu", vmin=0, vmax=.9)
        for i, j in np.ndindex(cm.shape):
            ax.text(j,i,str(cm[i,j]),ha="center",va="center",
                    color="white" if normalized[i,j]>.62 else DARK)
        ax.set_xticks(range(7), FR, rotation=30, ha="right")
        ax.set_yticks(range(7), FR)
        ax.set(xlabel="Prédiction", ylabel="Annotation")
        ax.set_title(SHORT[name] + " · effectifs, couleur normalisée par ligne")
        export(fig, "confusion_"+name)
    learning_curves(runs)


if __name__ == "__main__":
    generate()
