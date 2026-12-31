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

Le projet prédit une classe dominante parmi joie, colère, tristesse, peur, surprise, dégoût et neutre à partir d'un message court en anglais. Les deux fusions, le profil Récits et l’ensemble léger utilisent des scores calibrés sur une partie de la validation. Les trois modèles de référence conservent leurs scores bruts. Ces prédictions ne permettent pas de déduire l’état psychologique de l’auteur.

[Lire le rapport complet (PDF)](docs/latex/rapport.pdf) · Six configurations généralistes, un profil pour les récits et des tests sur plusieurs corpus.

## Démonstration

- **Sans installation** — ouvrir [Demo_hors_ligne.html](Demo_hors_ligne.html) dans un navigateur récent. Le modèle linéaire est intégré en précision float32. Tous les calculs se font localement.
- **Avec Gradio** — les poids TF-IDF et BiLSTM sont fournis dans `models/`. L’ensemble léger fonctionne sans BERT. Pour activer les fusions, Récits et BERT, la commande de restauration ci-dessous télécharge une fois le modèle public et y applique les couches ajustées du dépôt, sans nouvel entraînement. Le choix par défaut dépend du meilleur F1 macro disponible sur la validation GoEmotions.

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

### Explorer une prédiction

**Avant la soutenance**, lancer une première analyse et laisser le serveur ouvert. Les modèles sont chargés à la demande. Lors d’un essai local à froid avec les tests en parallèle, la première requête a pris environ 74 secondes, puis les trois suivantes moins d’une seconde chacune. La durée dépend de la machine.

1. Sélectionner une phrase et cliquer sur **Analyser**. La fusion mixte est sélectionnée par défaut lorsque BERT est disponible.
2. **Comparer les modèles** présente les deux premières hypothèses de chaque configuration sur la même phrase. **Influence des mots** retire séparément chaque occurrence parmi les douze premiers mots et affiche les six variations les plus fortes. Une variation positive indique que la suppression diminue le score initial. Le contexte et la grammaire changent aussi.
3. Ouvrir **Fiabilité par émotion** pour lire la matrice de confusion et simuler un seuil sur les prédictions enregistrées. Le curseur ne change aucun réglage du modèle.

### Profil Récits · situations vécues

Pour un récit personnel en anglais, choisir **Récits · situations vécues**, par exemple avec *I found a worm in my salad.* Pour les commentaires, conserver **Fusion · mixte**. Les deux profils sont évalués sur des jeux différents. Dans le panneau de fiabilité, chaque ligne du tableau comparatif utilise les mêmes textes pour les deux profils.

| Test | Profil | F1 macro | Exactitude | F1 peur | F1 dégoût |
| --- | --- | ---: | ---: | ---: | ---: |
| crowd-enVENT · 754 textes · 7 classes | Fusion mixte | 41,85 % | 40,32 % | 57,89 % | 42,58 % |
| crowd-enVENT | Récits | **59,08 %** | 59,15 % | **66,67 %** | **64,04 %** |
| ISEAR · 5 344 textes · 5 classes | Fusion mixte | 55,94 % | 46,16 % | 71,52 % | 50,16 % |
| ISEAR | Récits | **69,56 %** | 64,93 % | **77,23 %** | **66,57 %** |

- **Adaptation.** Les trois classifieurs contextuels poursuivent leur apprentissage sur 2 264 récits de crowd-enVENT, dont 327 de peur et 330 de dégoût. Les deux étapes cumulent 46 993 textes, dont 2 314 de peur et 1 665 de dégoût. BERT reste figé. Les descriptions utilisées proviennent du champ où les expressions d’émotion ont été masquées. Le nettoyage retire les marques de masquage, les doublons normalisés et les groupes aux étiquettes contradictoires.
- **Séparation par auteur.** Après l’entraînement, 374 autres récits servent à choisir les époques et le mélange. Parmi cinq pondérations, la moyenne des trois classifieurs adaptés seule obtient le meilleur F1 macro. La calibration utilise 377 autres récits. Le test de 754 textes provient de 373 auteurs distincts des trois partitions précédentes. Sur ce test, le gain de F1 macro atteint **17,23 points** avec un intervalle à 95 % de +13,37 à +21,67 points (2 000 rééchantillonnages appariés par auteur).
- **Test indépendant.** ISEAR reste entièrement réservé à l’évaluation. Seules les cinq classes communes sont retenues. La honte et la culpabilité sont exclues. Les prédictions neutres ou de surprise comptent comme des erreurs. Les progrès mesurés sur les récits ne permettent pas de conclure à un gain sur Reddit.
- **Incertitude.** Aucun seuil testé ne donne sur la calibration au moins 100 réponses avec une borne basse de Wilson à 95 % atteignant 80 % d’exactitude. Toutes les réponses de Récits sont donc signalées comme incertaines. Sur le test crowd-enVENT, la liste proposée contient en moyenne 2,79 classes et inclut l’étiquette de référence dans 88,86 % des cas.

Consulter les [résultats détaillés](results/stories_evaluation.json), la [matrice de confusion](results/stories.json) et les [prédictions sans les textes](results/stories_predictions.csv). L’application utilise directement les poids fournis. Après restauration de BERT, **`python -m src.train_stories --verify`** rejoue les deux tests avec les poids enregistrés, sans réentraîner ni remplacer les rapports. Cette commande télécharge les corpus si nécessaire, vérifie les scores par classe et compare les probabilités de crowd-enVENT au CSV. Prévoir du temps pour le premier encodage sur CPU.

Pour reproduire uniquement l’adaptation, exécuter `python -m src.train_stories`. La commande complète `python -m src.run --robust` inclut aussi cette étape.

## Résultats de la version enrichie sur GoEmotions

La fusion arithmétique initiale donne le même poids aux prédictions des trois BiLSTM réunis et à celles des trois classifieurs utilisant BERT. Le tableau couvre les **4 968 commentaires de test**, y compris les prédictions signalées comme incertaines.

| Modèle | F1 macro | Exactitude | F1 peur (80 textes) | F1 dégoût (76 textes) |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF | 55,50 % | 63,31 % | 58,06 % | 45,64 % |
| BiLSTM initial | 59,23 % | 66,14 % | 60,20 % | 50,29 % |
| BERT initial | 60,10 % | 67,23 % | 69,46 % | 39,59 % |
| Ensemble léger | 60,43 % | 67,09 % | 60,87 % | 50,00 % |
| Fusion arithmétique | 63,65 % | 69,79 % | 67,39 % | **52,90 %** |
| Fusion mixte | 63,65 % | **69,87 %** | **70,11 %** | 50,68 % |

**Comparaison des deux fusions.** La fusion mixte utilise les mêmes six réseaux. Une [grille de 48 réglages](results/logpool_selection.json) sur les 3 298 exemples de sélection retient 50 % de poids contextuel, une interpolation logarithmique à 25 % entre les moyennes arithmétique et géométrique, et une correction de fréquence d’exposant 0,05. La température et le seuil sont ensuite fixés sur les 1 648 autres exemples. Le F1 macro sur toute la validation passe de 64,12 % à 64,81 %. Sur le test, l’intervalle bootstrap à 95 % de l’écart va de −0,81 à +0,77 point. Aucun gain global de F1 n’est établi. Le test avait déjà servi à évaluer la première version.

Sur le test externe à six classes, le F1 macro passe de 63,69 % à 65,39 %. Sur GoEmotions, l’ECE passe de 1,93 % à 1,57 %. Avec le seuil de 65 % de la fusion mixte, 2 839 textes sur 4 968 sont retenus et 83,76 % de ces prédictions sont correctes.

**Hypothèses à examiner.** Pour chaque émotion, le seuil est le quantile conforme des scores bruts sur les exemples de calibration portant cette étiquette, avec une cible de 90 %. Sur le test, la [liste de la fusion mixte](results/coverage.json) contient en moyenne 2,13 classes et inclut la référence dans 91,06 % des cas. Cette mesure concerne la liste entière. La couverture varie selon la classe et le domaine.

### Analyse de la fusion arithmétique

Par rapport au BERT initial, la fusion gagne 3,55 points de F1 macro. Les [2 000 tirages bootstrap appariés](results/bootstrap_all.json) donnent un intervalle à 95 % de +1,76 à +5,45 points pour cet écart. Le gain sur le dégoût est de 13,31 points (intervalle de +4,88 à +21,18). La baisse observée de 2,07 points pour la peur reste incertaine (intervalle de −9,14 à +5,31). Ces intervalles reflètent la variabilité des textes du test, sans mesurer celle d’un nouvel entraînement.

Pour la fusion, la calibration réduit l’ECE de 4,41 % à 1,93 %. Pour l’ensemble léger, elle l’augmente de 0,97 % à 1,79 %, car la température minimise la perte logarithmique et non l’ECE. Au seuil de confiance de 70 %, **2 497 textes sur 4 968** sont retenus (50,26 %). L’exactitude sur ce sous-ensemble atteint 85,82 %. Sur les autres textes, l’application affiche une deuxième hypothèse. Le test externe sur six émotions donne un F1 macro de 63,69 % pour la fusion et 47,88 % pour le BiLSTM initial. Ces textes sont nouveaux, mais leur source ne l’est pas pour la fusion, entraînée sur 4 024 descriptions de la partition d’entraînement d’EmpatheticDialogues. Le BiLSTM initial n’a vu que GoEmotions. L’écart mesure donc en partie l’adaptation à ce domaine et ne prouve pas une généralisation à une source inconnue.

L’effet des données supplémentaires reste difficile à isoler. À graine identique (42), sur les 3 298 textes de sélection, le F1 macro du BiLSTM passe de 60,28 % à 59,73 % avec ces données et celui du classifieur contextuel de 61,64 % à 61,25 %. Le gain global concerne la combinaison complète des modèles.

## Données supplémentaires et fiabilité

Les variantes enrichies apprennent sur **44 729 textes uniques** après normalisation. Les 4 946 textes de validation et les 4 968 textes de test officiels restent inchangés. Le contrôle des doublons ignore la casse, les espaces et la ponctuation. Les groupes contradictoires et les chevauchements avec les partitions réservées sont exclus du nouvel entraînement. Cela retire 720 lignes des 39 555 exemples initiaux.

| Corpus d’entraînement | Total | Peur | Dégoût |
| --- | ---: | ---: | ---: |
| GoEmotions après filtrage | 38 835 | 535 | 493 |
| MELD | 1 870 | 232 | 238 |
| EmpatheticDialogues | 4 024 | 1 220 | 604 |
| **Total** | **44 729** | **1 987** | **1 335** |

Le fichier [src/corpus.py](src/corpus.py) décrit le regroupement des catégories et les plafonds par source. Seules les répliques de la partition d’entraînement de [MELD, Poria et al.](https://aclanthology.org/P19-1050/) sont utilisées. Pour [EmpatheticDialogues, Rashkin et al.](https://aclanthology.org/P19-1534/), une seule description de situation par dialogue est retenue. Les réponses de l’interlocuteur ne reçoivent pas l’émotion du narrateur. Les données brutes ne sont pas incluses dans le dépôt.

Chaque famille de réseaux utilise trois graines (42, 137 et 2026). Le BiLSTM traite les mots et conserve les émoticônes courantes. La seconde famille agrège les représentations du onzième bloc de BERT par moyenne, maximum et attention apprise. Les exemples supplémentaires pèsent 0,50 pendant deux époques, puis 0,20, pour limiter l’effet du changement de domaine. Les deux entraînements témoins avec la graine 42 utilisent uniquement les 38 835 textes filtrés de GoEmotions.

La validation est partagée par groupes de textes normalisés. Sur 3 298 exemples, le F1 macro détermine l’époque conservée pour chaque réseau. La fusion maximise une combinaison du F1 macro (80 %) et du F1 moyen peur/dégoût (20 %). Les 1 648 autres exemples servent à ajuster la température des scores et à fixer un seuil d’avertissement. Le seuil est le plus petit parmi 50 %, 55 %, …, 95 % pour lequel au moins 100 prédictions sont retenues et la borne basse de Wilson à 95 % atteint 80 % de réussite sur cette partition. Si aucun seuil ne convient, chaque prédiction est signalée comme incertaine. Ce critère ne garantit pas un taux de réussite sur de nouveaux messages.

- [Répartition des sources](results/corpus.json) et [essais de validation](results/selection.json).
- [Comparaison complète](results/comparison_all.csv) avec F1, exactitude, erreur de calibration sur 10 intervalles (ECE), perte logarithmique et score de Brier multiclasse. Pour ces trois dernières mesures, une valeur plus faible est préférable.
- [Mesures de fiabilité](results/reliability.json) avant et après calibration, couverture et intervalles de Wilson par classe. Tous les exemples, y compris les prédictions incertaines, participent aux F1 principaux.
- [Test externe](results/external_test.json) sur 1 196 situations distinctes de la partition de test d’EmpatheticDialogues. Le F1 macro externe porte sur les six classes présentes. Les prédictions neutres restent des erreurs. Ces scores ne sont pas directement comparables au F1 sur Reddit.

Pour reproduire les nouveaux entraînements, les contrôles et les tests après installation, exécuter `python -m src.run --robust`. Cette commande remplace les poids des ensembles dans `models/robust/`. Elle conserve les trois modèles de référence. Les téléchargements initiaux sont vérifiés par empreinte SHA-256. Prévoir plusieurs Go de stockage pour les caches BERT.

## Résultats des trois modèles de référence

Mesures de la campagne locale sur CPU, avec la graine 42. Les fichiers CSV et JSON sont mis à jour lors des nouvelles exécutions.

| Configuration principale | F1 macro en validation | F1 macro sur le test | Accuracy sur le test |
| --- | ---: | ---: | ---: |
| TF-IDF + régression logistique | 55,60 % | 55,50 % | 63,31 % |
| BiLSTM + GloVe | **60,13 %** | 59,23 % | 66,14 % |
| BERT-base-cased, dernier bloc ajusté | 58,18 % | **60,10 %** | **67,23 %** |

Le BiLSTM est sélectionné sur la validation. BERT obtient le meilleur F1 macro observé sur le test. La différence varie selon la classe. Le F1 de BERT atteint 69,46 % pour la peur et 39,59 % pour le dégoût, celui du BiLSTM 60,20 % et 50,29 % respectivement.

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

Les courbes d'apprentissage comparent la perte et le F1 macro sur l'entraînement et la validation. La commande suivante rejoue les entraînements publiés, sans remplacer les poids ni les résultats, et enregistre les mesures dans `results/curves/`. Les figures sont ensuite tracées par `python -m src.build`. La perte et le F1 y sont calculés sans dropout, avec les mêmes poids de classes pour les deux partitions. La graine fixée ne garantit pas des valeurs identiques d'une machine à l'autre. Les [courbes fournies](results/courbe_fusion.png) viennent d'une seconde machine : l'écart sur la perte ou le F1 y atteint 0,032 au plus par époque, et l'époque retenue peut changer (5 au lieu de 4 pour le BiLSTM, 3 au lieu de 4 pour BERT). Les scores publiés correspondent aux poids du dépôt.

```powershell
python -m src.curves bilstm bert words context
```

| Modèle | Protocole |
| --- | --- |
| TF-IDF | Mots et bigrammes, min_df 2, TF logarithmique, régression logistique avec C dans {1, 4, 12}, pondération équilibrée ou uniforme |
| BiLSTM | GloVe 6B ajustable, 50 dimensions, 64 unités par sens, maximum et moyenne masqués, 40 jetons, dropout 0,30, AdamW à 0,003 |
| BERT local | BERT-base-cased, 48 jetons, onze blocs figés, dernier bloc et pooler ajustés, AdamW à 0,00008 |
| BERT complet | `python -m src.bert --mode full --batch 16 --epochs 3 --lr 2e-5` ajuste toutes les couches et remplace les résultats BERT locaux |

Les réseaux utilisent la graine 42, la pondération inverse de la racine des effectifs et une patience de deux époques. Trois essais complémentaires du BiLSTM font varier un seul réglage, puis un quatrième combine ces modifications. Ces essais ne consultent pas le test. Les résultats peuvent varier selon la plateforme. En mode local, BERT met en cache les sorties des onze premiers blocs en float16 sous `data/bert11_*.npy`. Prévoir plusieurs Go libres. Les noms des caches dépendent des identifiants de jetons et de la révision de BERT.

Le rapport est rédigé en LaTeX dans [docs/latex/rapport.tex](docs/latex/rapport.tex). `python docs/latex/generer.py` recalcule ses figures et ses tableaux à partir des résultats, puis `latexmk -pdf rapport.tex` le compile depuis `docs/latex/`. La commande `python -m src.build` régénère les graphiques, la démo HTML et les archives.

## Déploiement

### Docker

```powershell
docker compose up --build
```

Ouvrir ensuite http://localhost:7860. L'image contient les sept configurations et la version CPU de PyTorch. BERT est restauré pendant la construction, qui nécessite Internet. L'application fonctionne ensuite hors ligne, avec un utilisateur sans privilèges. Le port n'est ouvert que sur la machine locale.

### Hugging Face Spaces

Créer un compte, puis un jeton avec le droit d'écriture. Remplacer `nom` par le nom du compte.

```powershell
hf auth login
python -m src.publish nom/emotions --dry-run
python -m src.publish nom/emotions
```

Par défaut, la commande publie la démo HTML dans un Space statique, [gratuit pour tous les comptes](https://huggingface.co/docs/hub/en/spaces-sdks-static). Elle utilise le modèle TF-IDF et s'exécute dans le navigateur. L'option `--sdk gradio` publie l'application complète, mais la création d'un Space Gradio sur CPU [exige un abonnement](https://huggingface.co/docs/hub/en/spaces-overview). `--dry-run` liste les fichiers sans rien envoyer.

### Journal des requêtes

L'application ajoute une ligne JSON par requête dans `logs/requetes.jsonl` : date, modèle, nombre de caractères, durée, statut, émotion prédite, confiance et incertitude. **Le texte saisi n'est jamais enregistré.** Le journal est limité à trois fichiers de 1 Mo et ignoré par Git. La variable d'environnement `EMOTIONS_LOG` change le fichier, et la valeur `0` désactive le journal.

### Tests de l'API

```powershell
python -m unittest tests.test_api -v
```

Ces tests démarrent l'application et envoient de vraies requêtes : chaque modèle, entrées refusées, balises HTML, modèle inconnu, requêtes simultanées et contenu du journal.

## Sources et limites

- [Demszky et al., ACL 2020](https://aclanthology.org/2020.acl-main.372/) et [fichiers officiels Google Research](https://github.com/google-research/google-research/tree/master/goemotions/data). Les empreintes SHA-256 sont vérifiées dans `src/data.py`.
- [GloVe](https://aclanthology.org/D14-1162/) et [distribution Gensim des vecteurs 50d](https://github.com/piskvorky/gensim-data/releases/tag/glove-wiki-gigaword-50).
- [BERT](https://aclanthology.org/N19-1423/) et [google-bert/bert-base-cased](https://huggingface.co/google-bert/bert-base-cased), révision fixée dans `src/bert.py`.
- [crowd-enVENT](https://www.romanklinger.de/data-sets/), E. Troiano, L. Oberländer et R. Klinger (2023), *Dimensional Modeling of Emotions in Text with Appraisal Theories: Corpus Creation, Annotation Reliability, and Prediction*. Les transformations sont décrites ci-dessus et dans [src/events.py](src/events.py).
- [ISEAR, distribution JULIELab](https://github.com/JULIELab/ISEAR), K. R. Scherer et H. G. Wallbott (1994). Usage d’évaluation uniquement. Les empreintes des deux fichiers sont contrôlées au téléchargement.

### Licences des ressources

| Ressource | Licence |
| --- | --- |
| [GoEmotions](https://github.com/google-research/google-research#readme) | CC BY 4.0 pour les jeux de données du dépôt Google Research |
| [MELD](https://github.com/declare-lab/MELD/blob/master/LICENSE) | GPL-3.0 |
| [EmpatheticDialogues](https://github.com/facebookresearch/EmpatheticDialogues/blob/main/LICENSE) | CC BY-NC 4.0, usage non commercial |
| [crowd-enVENT](https://www.romanklinger.de/data-sets/) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [BERT-base-cased](https://huggingface.co/google-bert/bert-base-cased) | Apache 2.0 |
| [Vecteurs GloVe](https://nlp.stanford.edu/projects/glove/) | PDDL, domaine public |

L'ensemble léger, les deux fusions et les classifieurs à l’origine du profil Récits ont appris sur EmpatheticDialogues. Ce projet les utilise dans un cadre pédagogique et non commercial. Les textes bruts ne sont pas redistribués dans le dépôt.

La taxonomie simplifiée regroupe par exemple la gratitude et l'admiration avec la joie. Les messages ambigus entre groupes ont été éliminés. Les résultats généralistes portent sur des commentaires Reddit en anglais. Le sarcasme, les émoticônes, l'absence de contexte et les différences culturelles limitent leur généralisation.
