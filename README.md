---
title: Émotions dans les textes
sdk: gradio
sdk_version: 6.17.3
app_file: app.py
python_version: '3.12'
---

# Détection des émotions dans les textes

ENSA Tétouan · 3e année GI · Deep Learning 2026–2027 · Pr. Y. EL YOUNOUSSI

ES SERRAR Achraf · ESSAMIT Taha · HARISS Houssam

Le projet prédit une classe dominante parmi joie, colère, tristesse, peur, surprise, dégoût et neutre à partir d'un message court en anglais. Les probabilités sont celles du classifieur. Elles ne sont pas calibrées et ne permettent pas de déduire l'état psychologique de l'auteur.

## Démonstration

- **Sans installation** — ouvrir [Demo_hors_ligne.html](Demo_hors_ligne.html) dans un navigateur récent. Le modèle linéaire est intégré en précision float32. Tous les calculs se font localement.
- **Avec Gradio** — les poids TF-IDF et BiLSTM sont fournis dans `models/`. Pour activer BERT, la commande de restauration ci-dessous télécharge une fois le modèle public et y applique les couches ajustées du dépôt, sans nouvel entraînement. Le choix par défaut dépend du meilleur F1 macro de validation disponible.

```powershell
git clone https://github.com/Houssam265/Emotions-Detection.git
Set-Location Emotions-Detection
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python -m src.restore_bert
python app.py
```

Sous Windows, si l'activation est désactivée, la commande directe est `.\.venv\Scripts\python.exe app.py`. Sous Linux, activer l'environnement avec `source .venv/bin/activate`. Python 3.12 ou 3.13 recommandé. Utiliser l'adresse locale affichée par Gradio. La démo refuse les textes vides, les symboles seuls et les entrées de plus de 1 000 caractères. Elle signale les troncatures des réseaux. La langue anglaise est attendue sans détection automatique.

## Lire les résultats

Mesures de la campagne locale sur CPU, avec la graine 42. Les fichiers CSV et JSON sont mis à jour lors des nouvelles exécutions.

| Configuration principale | F1 macro en validation | F1 macro sur le test | Accuracy sur le test |
| --- | ---: | ---: | ---: |
| TF-IDF + régression logistique | 55,60 % | 55,50 % | 63,31 % |
| BiLSTM + GloVe | **60,13 %** | 59,23 % | 66,14 % |
| BERT-base-cased, dernier bloc ajusté | 58,18 % | **60,10 %** | **67,23 %** |

Le BiLSTM est sélectionné sur la validation. BERT obtient le meilleur F1 macro observé sur le test. La différence varie selon la classe. Le F1 de BERT atteint 69,46 % pour la peur et 39,59 % pour le dégoût, celui du BiLSTM 60,20 % et 50,29 % respectivement.

- [Rapport du projet (PDF)](docs/Rapport.pdf)
- [Intervalles à 95 %](results/bootstrap.json) obtenus par 2 000 tirages avec remise des mêmes identifiants pour les trois modèles.
- [Comparaison mesurée](results/comparaison.csv) et [statistiques du corpus](results/data.json).
- `results/<modele>.json` fournit les paramètres, essais, métriques par classe et matrice de confusion. Les lignes représentent les annotations et les colonnes les prédictions, dans l'ordre indiqué par `src/data.py`.
- Les fichiers `*_predictions.csv` permettent de reproduire l'analyse des erreurs par identifiant sans recopier les commentaires. Les fichiers de validation seuls ne valent pas évaluation sur le test.
- `results/poids_sha256.json` répertorie les empreintes des fichiers de modèles. Charger uniquement des fichiers de confiance, particulièrement pour Joblib.

Le découpage officiel comprend 43 410 / 5 426 / 5 427 lignes. Après regroupement d'Ekman et retrait des annotations couvrant plusieurs groupes, il reste 39 555 / 4 946 / 4 968 exemples. Aucune séparation aléatoire supplémentaire. La joie compte 15 216 exemples d'entraînement et le dégoût 498. Le F1 macro accorde le même poids aux sept classes. Un contrôle secondaire retire les 35 textes du test également présents dans l'entraînement.

## Reproduction

Les données brutes, les vecteurs GloVe et les poids initiaux BERT sont téléchargés lors de leur première utilisation. Les paramètres ajustés de BERT sont enregistrés dans `models/bert_last.safetensors` (environ 31 Mo). Les onze premiers blocs et les embeddings sont récupérés depuis la révision de BERT utilisée lors de l'entraînement.

```powershell
python -m src.run --mode last --ablation
```

La commande reprend les étapes déjà évaluées. Ajouter `--restart` pour réentraîner tous les modèles en remplaçant les poids et résultats. Sur GPU, le [notebook Colab](Projet_Colab.ipynb) lance le mode complet après import de `Sources_Colab.zip`. Pour créer cette archive légère depuis le dépôt, exécuter `python -m src.build`. Les commandes individuelles sont les suivantes.

```powershell
python -m src.data
python -m src.baseline
python -m src.bilstm
python -m src.ablations
python -m src.bert --mode last
python -m unittest discover -s tests -v
python -m src.build
```

| Modèle | Protocole |
| --- | --- |
| TF-IDF | Mots et bigrammes, min_df 2, TF logarithmique, régression logistique avec C dans {1, 4, 12}, pondération équilibrée ou uniforme |
| BiLSTM | GloVe 6B ajustable, 50 dimensions, 64 unités par sens, maximum et moyenne masqués, 40 jetons, dropout 0,30, AdamW à 0,003 |
| BERT local | BERT-base-cased, 48 jetons, onze blocs figés, dernier bloc et pooler ajustés, AdamW à 0,00008 |
| BERT complet | `python -m src.bert --mode full --batch 16 --epochs 3 --lr 2e-5` ajuste toutes les couches et remplace les résultats BERT locaux |

Les réseaux utilisent la graine 42, la pondération inverse de la racine des effectifs et une patience de deux époques. Trois essais complémentaires du BiLSTM font varier un seul réglage, puis un quatrième combine ces modifications. Ces essais ne consultent pas le test. Les résultats peuvent varier selon la plateforme. En mode local, BERT met en cache les sorties des onze premiers blocs en float16 sous `data/bert11_*.npy`. Prévoir plusieurs Go libres. Les noms des caches dépendent des identifiants de jetons et de la révision de BERT.

`python -m src.build` recalcule les graphiques, le rapport, la démo HTML et les archives depuis les expériences terminées. Le rapport est généré par `src/report.py`.

## Déploiement prévu

Le fichier README contient les métadonnées d'un Space Gradio. Le dossier minimal de publication comprend ce README, `app.py`, `style.css`, `requirements.txt`, `src/`, les poids choisis sous `models/` et les JSON de résultats correspondants. Pour proposer BERT, inclure également le dossier restauré `models/bert/` dans le Space. Aucune publication automatique n'est effectuée.

## Sources et limites

- [Demszky et al., ACL 2020](https://aclanthology.org/2020.acl-main.372/) et [fichiers officiels Google Research](https://github.com/google-research/google-research/tree/master/goemotions/data). Les empreintes SHA-256 sont vérifiées dans `src/data.py`.
- [GloVe](https://aclanthology.org/D14-1162/) et [distribution Gensim des vecteurs 50d](https://github.com/piskvorky/gensim-data/releases/tag/glove-wiki-gigaword-50).
- [BERT](https://aclanthology.org/N19-1423/) et [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased), révision fixée dans `src/bert.py`.

La taxonomie simplifiée regroupe par exemple la gratitude et l'admiration avec la joie. Les messages ambigus entre groupes ont été éliminés. Les résultats portent sur des commentaires Reddit en anglais. Le sarcasme, les émoticônes, l'absence de contexte et les différences culturelles limitent leur généralisation.
