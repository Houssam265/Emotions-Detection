"""Figures et tableaux du rapport LaTeX, calculés à partir de results/ et data/.

Depuis la racine du dépôt : python docs/latex/generer.py
"""
import csv
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from src.data import CLASSES, FR, RAW, RESULTS, read
from src.figures import AMBER, DARK, TEAL

FIG, TAB = HERE / "figures", HERE / "tableaux"
NAMES = {"baseline": "TF-IDF + rég. logistique", "bilstm": "BiLSTM + GloVe", "bert": "BERT (dernier bloc)",
         "robust": "Ensemble léger", "fusion": "Fusion"}


def load(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))


def dec(x, n=2, sign=False):
    return f"{x:{'+' if sign else ''}.{n}f}".replace(".", ",").replace("-", "$-$").replace("+", "$+$")


def pct(x, n=2):
    return dec(100*x, n)


def num(n):
    return f"{n:,}".replace(",", "~")


def table(name, columns, head, rows, bold=None):
    lines = [rf"\begin{{tabular}}{{{columns}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule"]
    for i, row in enumerate(rows):
        if row == "-":
            lines.append(r"\midrule")
            continue
        cells = [str(c) for c in row]
        if bold is not None and i == bold:
            cells = [rf"\textbf{{{c}}}" for c in cells]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)


runs = {k: load(k) for k in NAMES}
boot = load("bootstrap_all")["models"]
rel, data, corpus = load("reliability"), load("data"), load("corpus")
selection, external = load("selection"), load("external_test")
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})

# --- Données ---------------------------------------------------------------
before = [data["train"]["counts"][c] for c in CLASSES]
after = [corpus["combined"][c] for c in CLASSES]
order = np.argsort(before)
fig, ax = plt.subplots(figsize=(6.6, 3.3))
pos = np.arange(7)
for shift, values, color, label in ((.2, before, DARK, "GoEmotions regroupé"), (-.2, after, TEAL, "Corpus enrichi")):
    bars = ax.barh(pos+shift, np.array(values)[order], .38, color=color, label=label)
    ax.bar_label(bars, [f"{v:,}".replace(",", " ") for v in np.array(values)[order]], padding=3, fontsize=8)
ax.set_yticks(pos, np.array(FR)[order])
ax.set_xlim(0, 17800)
ax.xaxis.set_visible(False)
ax.spines["bottom"].set_visible(False)
ax.legend(frameon=False, loc="lower right")
save(fig, "distribution")

texts, labels, _ = read("train")
lengths = np.array([len(t.split()) for t in texts])
fig, ax = plt.subplots(figsize=(6.6, 2.5))
ax.hist(lengths, bins=np.arange(.5, lengths.max()+1.5), color=TEAL, rwidth=.88)
ax.axvline(np.median(lengths), color=AMBER, linestyle="--", label=f"Médiane : {np.median(lengths):.0f} mots")
ax.axvline(np.percentile(lengths, 95), color=DARK, linestyle=":", label=f"95ᵉ centile : {np.percentile(lengths, 95):.0f} mots")
ax.set_xlabel("Nombre de mots (découpage par espaces)")
ax.set_ylabel("Commentaires")
ax.legend(frameon=False)
save(fig, "longueurs")

table("longueurs", "lrrrr", ["Émotion", "Effectif", "Part (\\%)", "Longueur moyenne", "95\\textsuperscript{e} centile"],
      [[FR[i], num(before[i]), pct(before[i]/sum(before), 1), dec(lengths[np.array(labels) == i].mean(), 1),
        f"{np.percentile(lengths[np.array(labels) == i], 95):.0f}"] for i in range(7)])
table("partitions", "lrrr", ["Partition", "Lignes officielles", "Écartées", "Conservées"],
      [[t, num(data[s]["raw"]), num(data[s]["removed"]), num(data[s]["kept"])] for s, t in
       (("train", "Entraînement"), ("dev", "Validation"), ("test", "Test"))])
columns = [before, *[[corpus[s][c] for c in CLASSES] for s in ("goemotions", "meld", "empathetic")], after]
table("corpus", "lrrrrr", ["Émotion", "Initial", "Filtré", "MELD", "Emp.\\ Dialogues", "Total final"],
      [[FR[i], *[num(c[i]) for c in columns]] for i in range(7)] + ["-", ["Total", *[num(sum(c)) for c in columns]]])

# --- Comparaisons ----------------------------------------------------------
table("comparaison", "lrrrrr", ["Modèle", "Validation", "Test", "IC à 95\\,\\% (test)", "Exactitude", "Écart"],
      [[NAMES[k], pct(r["config"]["dev_f1"]), pct(r["f1_macro"]),
        "{} à {}".format(*map(pct, boot[k]["f1_ci"])), pct(r["accuracy"]),
        "--" if k == "baseline" else dec(100*boot[k]["delta"], 2, True)] for k, r in runs.items()], bold=4)
table("classes", "l" + "r"*5, ["Émotion", "TF-IDF", "BiLSTM", "BERT", "Ens.\\ léger", "Fusion"],
      [[FR[i], *[pct(r["report"][c]["f1-score"]) for r in runs.values()]] for i, c in enumerate(CLASSES)]
      + ["-", ["F1 macro", *[pct(r["f1_macro"]) for r in runs.values()]]])
table("fusion", "lrrrrr", ["Émotion", "Précision", "Rappel", "F1", "IC à 95\\,\\% du F1", "Effectif"],
      [[FR[i], *[pct(runs["fusion"]["report"][c][m]) for m in ("precision", "recall", "f1-score")],
        "{} à {}".format(*map(pct, boot["fusion"]["by_class"][c]["f1_ci"])),
        num(int(runs["fusion"]["report"][c]["support"]))] for i, c in enumerate(CLASSES)])
trials = runs["baseline"]["history"]
table("grille", "lrr", ["$C$", "Sans pondération", "Pondération équilibrée"],
      [[f"{c:.0f}", *[pct(next(t["dev_f1"] for t in trials if t["C"] == c and t["weight"] == w))
                      for w in (None, "balanced")]] for c in (1, 4, 12)])
rows = []
for key, label in (("bilstm", "Configuration principale"), ("ablation_poids", "Sans pondération des classes"),
                   ("ablation_lr", "Taux d'apprentissage réduit"), ("ablation_dropout", "Dropout réduit"),
                   ("ablation", "Trois changements combinés")):
    c = load(f"{key}_validation")["config"]
    rows.append([label, dec(c["lr"], 3), dec(c["dropout"], 2), dec(c["weight_power"], 1), c["best_epoch"], pct(c["dev_f1"])])
table("ablations", "lrrrrr", ["Variante", "Taux", "Dropout", "$\\alpha$", "Époque", "F1 val."], rows)
rows = []
for kind, label in (("words", "BiLSTM"), ("context", "Contextuel")):
    c = selection["comparisons"][kind]
    items = [("GoEmotions filtré", 42, c["control_42"])] + [("Enrichi", s, m) for s, m in c["augmented"].items()] \
        + [("Enrichi", "moyenne des 3", c["ensemble"])]
    rows += [[label, d, s, pct(m["f1_macro"]), pct(m["f1_rare"])] for d, s, m in items]
    rows.append("-")
table("temoins", "lllrr", ["Famille", "Données", "Graine", "F1 macro", "F1 rare"], rows[:-1])
table("melange", "rrrr", ["Part $\\lambda$", "F1 macro", "F1 rare", "Critère"],
      [[dec(t["context_ratio"], 2), *[pct(t[k]) for k in ("f1_macro", "f1_rare", "objective")]]
       for t in selection["candidates"]], bold=2)
rows = []
for k in ("robust", "fusion"):
    for step, t in (("before", 1.), ("after", runs[k]["config"]["temperature"])):
        q = rel[k][step]
        rows.append([NAMES[k], dec(t, 3), pct(q["ece"]), dec(q["nll"], 4), dec(q["brier"], 4)])
table("calibration", "lrrrr", ["Modèle", "$T$", "ECE (\\%)", "Perte log.", "Brier"], rows)
six = [i for i in range(6)]
table("externe", "lrrrr", ["Émotion", "Effectif", "BiLSTM initial", "Ensemble léger", "Fusion"],
      [[FR[i], external["support"][CLASSES[i]], *[pct(external[m]["f1"][CLASSES[i]]) for m in ("bilstm", "robust", "fusion")]]
       for i in six] + ["-", ["F1 macro (6 classes)", num(sum(external["support"].values())),
                              *[pct(external[m]["f1_macro"]) for m in ("bilstm", "robust", "fusion")]],
                        ["Exactitude", "", *[pct(external[m]["accuracy"]) for m in ("bilstm", "robust", "fusion")]]])

# --- Figures d'évaluation ---------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.5))
for ax, k in zip(axes, ("baseline", "fusion")):
    cm = np.array(runs[k]["confusion"])
    share = cm / cm.sum(1, keepdims=True)
    ax.imshow(share, cmap="GnBu", vmin=0, vmax=.9)
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8, color="white" if share[i, j] > .62 else DARK)
    ax.set_xticks(range(7), FR, rotation=40, ha="right")
    ax.set_yticks(range(7), FR)
    ax.set(xlabel="Prédiction", ylabel="Annotation", title=NAMES[k])
save(fig, "confusions")

fig, ax = plt.subplots(figsize=(6.6, 2.9))
for y, c in enumerate(CLASSES):
    diff = 100*(runs["fusion"]["report"][c]["f1-score"]-runs["bert"]["report"][c]["f1-score"])
    low, high = (100*v for v in boot["fusion"]["by_class"][c]["vs_bert_ci"])
    color = TEAL if low > 0 or high < 0 else "#8A98A5"
    ax.plot([low, high], [y, y], color=color, linewidth=2)
    ax.plot(diff, y, "s", color=color, markersize=6)
ax.axvline(0, color=DARK, linewidth=.8)
ax.set_yticks(range(7), FR)
ax.invert_yaxis()
ax.set_xlabel("Écart de F1, fusion moins BERT (points)")
ax.grid(axis="x", alpha=.25)
save(fig, "ecarts")

fig, ax = plt.subplots(figsize=(4.6, 3.5))
ax.plot([0, 100], [0, 100], color="#8A98A5", linestyle=":", label="Calibration parfaite")
for step, color, label in (("before", AMBER, "Avant"), ("after", TEAL, "Après")):
    bins = [b for b in rel["fusion"][step]["bins"] if b["n"] >= 20]
    ax.plot([100*b["confidence"] for b in bins], [100*b["accuracy"] for b in bins], "o-", color=color, label=label)
ax.set(xlabel="Confiance moyenne (%)", ylabel="Exactitude (%)", xlim=(20, 100), ylim=(20, 100))
ax.grid(alpha=.25)
ax.legend(frameon=False)
save(fig, "calibration")
for name in ("courbe_bilstm", "courbe_bert", "courbe_fusion"):
    shutil.copy(RESULTS / f"{name}.png", FIG)

# --- Erreurs de la fusion ----------------------------------------------------
test, gold, ids = read("test")
with (RESULTS / "fusion_predictions.csv").open(encoding="utf8") as f:
    pred = {r["id"]: r for r in csv.DictReader(f)}
ok = np.array([pred[u]["prediction"] == pred[u]["reference"] for u in ids])
size = np.array([len(t.split()) for t in test])
rows = []
for label, mask in [(f"{a} à {b} mots" if b < 99 else "Plus de 20 mots", (size >= a) & (size <= b))
                    for a, b in ((1, 5), (6, 10), (11, 20), (21, 99))]:
    rows.append([label, num(int(mask.sum())), pct(ok[mask].mean()), pct(ok[~mask].mean())])
rows.append("-")
for label, pattern in (("Remerciement (\\emph{thanks, thank you})", r"\bthank(s| you)\b"),
                       ("Rire écrit (\\emph{lol, lmao, haha})", r"\b(lol|lmao|haha\w*)\b"),
                       ("Mot \\emph{sorry}", r"\bsorry\b"),
                       ("Négation (\\emph{not, no, never, n't})", r"\b(not|no|never)\b|n['’]t\b"),
                       ("Point d'interrogation", r"\?")):
    mask = np.array([bool(re.search(pattern, t, re.I)) for t in test])
    rows.append([label, num(int(mask.sum())), pct(ok[mask].mean()), pct(ok[~mask].mean())])
    guess = [pred[u]["prediction"] for u, m in zip(ids, mask) if m]
    print(label, {c: guess.count(c) for c in CLASSES})
table("indices", "lrrr", ["Sous-ensemble du test", "Textes", "Exactitude", "Reste du test"], rows)
names = (RAW / "emotions.txt").read_text(encoding="utf8").splitlines()
origin = {}
for line in (RAW / "test.tsv").read_text(encoding="utf8").split("\n"):
    if line:
        _, codes, uid = line.rstrip("\r").rsplit("\t", 2)
        origin[uid] = [names[int(i)] for i in codes.split(",")]
rows = []
for group, members in (("Joie", ("gratitude", "love", "amusement", "admiration", "caring", "approval")),
                       ("Colère", ("anger", "annoyance", "disapproval")),
                       ("Tristesse", ("remorse", "sadness", "disappointment")),
                       ("Surprise", ("curiosity", "surprise", "realization"))):
    for name in members:
        mask = np.array([name in origin[u] for u in ids])
        neutral = np.mean([pred[u]["prediction"] == "neutral" for u, m in zip(ids, mask) if m])
        rows.append([group, rf"\emph{{{name}}}", int(mask.sum()), pct(ok[mask].mean(), 1), pct(neutral, 1)])
    rows.append("-")
table("etiquettes", "llrrr", ["Classe", "Étiquette d'origine", "Textes", "Bien classés", "Classés neutres"], rows[:-1])
wrong = [pred[u] for u in ids if pred[u]["prediction"] != pred[u]["reference"]]
second = sum(sorted(CLASSES, key=lambda c: -float(r[c]))[1] == r["reference"] for r in wrong)
print("erreurs", len(wrong), "bonne réponse en deuxième", second, "confiance >= 0,9",
      sum(float(r[r["prediction"]]) >= .9 for r in wrong))
