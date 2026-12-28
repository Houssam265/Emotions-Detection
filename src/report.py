"""Rapport PDF construit à partir des statistiques et des expériences terminées."""
import json
import re
from pathlib import Path
import matplotlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from .data import ROOT, RESULTS, FR, CLASSES
from .figures import SHORT as REFERENCES, DARK, TEAL, AMBER
from .evaluate import reports
from .analysis import bootstrap, predictions

TEAM = "ES SERRAR Achraf   ·   ESSAMIT Taha   ·   HARISS Houssam"
W, H = A4
PAD = 44
WIDTH = W - 2*PAD
GRAY = "#486271"
PALE = "#EAF4F2"
WHITE = "#FFFFFF"
SHORT = {**REFERENCES, "robust": "Ensemble léger", "fusion": "Fusion"}


def result(name):
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf8"))


def count(n):
    return f"{int(n):,}".replace(",", " ")


def decimal(x, digits=2):
    return f"{x:.{digits}f}".replace(".", ",")


def interval(bounds):
    return " à ".join(decimal(100*x) for x in bounds)


def points(x):
    return f"{100*x:+.2f}".replace(".", ",")


def pct(x):
    return f"{100*x:.2f} %".replace(".", ",")


class Report:
    def __init__(self):
        for label, font in [("Reg","DejaVuSans"),("Bold","DejaVuSans-Bold")]:
            source = Path(matplotlib.get_data_path()) / "fonts/ttf" / (font + ".ttf")
            pdfmetrics.registerFont(TTFont(label, str(source)))
        (ROOT / "docs").mkdir(exist_ok=True)
        self.pdf = Canvas(str(ROOT / "docs" / "Rapport.pdf"), pagesize=A4, invariant=True)
        self.pdf.setTitle("Détection des émotions dans les textes")
        self.pdf.setAuthor(TEAM)
        self.n = 0

    def text(self, x, y, s, size=10, color=DARK, bold=False):
        self.pdf.setFont("Bold" if bold else "Reg", size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(x, H-y, s)

    def rect(self, x, y, w, h, color):
        self.pdf.setFillColor(HexColor(color))
        self.pdf.rect(x, H-y-h, w, h, stroke=0, fill=1)

    def page(self, section, title):
        if self.n:
            self.check()
            self.pdf.showPage()
        self.n += 1
        self.pdf.bookmarkPage(str(self.n))
        self.pdf.addOutlineEntry(title, str(self.n))
        self.rect(0,0,W,7,TEAL)
        self.text(PAD,44,"ENSA TÉTOUAN     /     DEEP LEARNING     /     2026–2027",9,TEAL,True)
        self.text(PAD,79,section.upper(),10,GRAY,True)
        size = min(21, WIDTH / pdfmetrics.stringWidth(title, "Bold", 1))
        self.text(PAD,110,title,size,DARK,True)
        self.rect(PAD,789,WIDTH,1,"#DDE5E8")
        self.text(PAD,809,"GÉNIE INFORMATIQUE   /   3e ANNÉE     •     DÉTECTION DES ÉMOTIONS",8,GRAY,True)
        self.text(W-PAD-15,809,f"{self.n:02d}",9,TEAL,True)
        self.y = 140

    def check(self):
        if self.y > 792:
            raise ValueError(f"Contenu trop long page {self.n} : {self.y}")

    def h(self, t):
        self.text(PAD,self.y+3,t,13,TEAL,True)
        self.y += 25

    def p(self, t):
        # Garder ensemble les milliers, les pourcentages et les commandes du projet.
        t = re.sub(r"(?<=\d) (?=\d{3}\b|%)", "\u00a0", t)
        t = re.sub(r"python (?:-m [\w.]+(?: --robust)?|app\.py)",
                   lambda m: m.group().replace(" ", "\u00a0"), t)
        line = ""
        for token in t.split(" "):
            word = token.replace("\u00a0", " ")
            candidate = (line+" "+word).strip()
            if pdfmetrics.stringWidth(candidate,"Reg",10.3) > WIDTH-1:
                self.text(PAD,self.y,line,10.3)
                self.y += 15.6
                line = word
            else:
                line = candidate
        self.text(PAD,self.y,line,10.3)
        self.y += 15.6
        self.y += 10

    def table(self, rows, widths, size=9.3):
        if abs(sum(widths)-1)>1e-6 or any(len(row)!=len(widths) for row in rows):
            raise ValueError(f"Colonnes incompatibles page {self.n}")
        y = self.y-10
        for i, row in enumerate(rows):
            self.rect(PAD,y,WIDTH,23,DARK if not i else (PALE if i%2 else "#F5F8FA"))
            x = PAD+8
            for j,(val,w) in enumerate(zip(row,widths)):
                font = "Bold" if not i or not j else "Reg"
                if pdfmetrics.stringWidth(str(val),font,size) > WIDTH*w-12:
                    raise ValueError(f"Cellule trop longue page {self.n} : {val}")
                left = x if not j else x + WIDTH*w - 16 - pdfmetrics.stringWidth(str(val),font,size)
                self.text(left,y+15,str(val),size,WHITE if not i else DARK,font=="Bold")
                x += WIDTH*w
            y += 23
        self.y = y+24

    def chart(self, stem, height):
        self.pdf.drawImage(str(RESULTS / f"{stem}.png"), PAD, H-self.y-height+9,
                           width=WIDTH, height=height, preserveAspectRatio=True, anchor="c")
        self.y += height+13

    def matrix(self, cm):
        self.h("Matrice de confusion")
        self.p("Les lignes indiquent l’annotation et les colonnes la prédiction. La couleur fonce avec la proportion de textes dans chaque ligne. La diagonale regroupe les bonnes réponses.")
        self.table([["Classe", *FR]], [.16]+[.12]*7, 8.2)
        y = self.y-24
        for i, row in enumerate(cm):
            self.rect(PAD,y,WIDTH*.16,26,PALE)
            self.text(PAD+8,y+17,FR[i],9,DARK,True)
            for j, v in enumerate(row):
                x = PAD+WIDTH*(.16+.12*j)
                share = v/sum(row)
                color = TEAL if share >= .5 else ("#9DD5CA" if share >= .15 else
                                                 ("#D7ECE9" if share >= .05 else "#F4F7FA"))
                self.rect(x+1,y+1,WIDTH*.12-1,25,color)
                width = pdfmetrics.stringWidth(str(v),"Bold" if i==j else "Reg",9)
                self.text(x+WIDTH*.12-8-width,y+17,str(v),9,WHITE if share>=.5 else DARK,i==j)
            y += 26
        self.y = y+23


def training_data(r, stats, corpus):
    r.page("01   /   Données", "Renforcer les émotions rares")
    r.h("Un seul exemplaire par texte normalisé")
    r.p(f"Nous harmonisons la casse, les espaces et la ponctuation. Nous retirons les répétitions, les groupes dont les annotations se contredisent et les textes qui figurent en validation ou en test. Ce contrôle retire {count(corpus['removed_train'])} lignes de l’entraînement initial. Les partitions officielles de validation et de test restent intactes.")
    sources = [stats["train"]["counts"], corpus["goemotions"], corpus["meld"],
               corpus["empathetic"], corpus["combined"]]
    r.table([["Émotion","Initial","Filtré","MELD","ED","Total final"]]+[
        [fr, *[count(source[c]) for source in sources]] for fr,c in zip(FR,CLASSES)]
        + [["Total", *[count(sum(source.values())) for source in sources]]],
        [.21,.15,.16,.14,.14,.20])
    r.p("Le total final additionne GoEmotions filtré, MELD et EmpatheticDialogues (ED). Les deux sources complémentaires fournissent uniquement des textes de leurs partitions d’entraînement.")
    r.h("Deux types de textes complémentaires")
    r.p("MELD fournit de courtes répliques annotées. Pour EmpatheticDialogues, nous conservons une description de situation par dialogue. Par exemple, « terrified » et « afraid » correspondent à la peur. Attribuer cette émotion aux réponses de l’interlocuteur aurait introduit des étiquettes trompeuses.")
    r.p("Les plafonds par source et par classe limitent l’apport de joie et de neutre. Les textes ajoutés contiennent au moins trois mots après normalisation. Nous excluons aussi les situations réservées au test externe.")
    initial, final = sources[0], sources[-1]
    r.h("Un déséquilibre réduit")
    r.p(f"Le rapport entre les effectifs de joie et de dégoût passe de {decimal(initial['joy']/initial['disgust'],1)} à {decimal(final['joy']/final['disgust'],1)}. La peur et le dégoût restent minoritaires. Leur évaluation sur Reddit repose toujours sur seulement 80 et 76 commentaires.")


def ensemble_method(r, selection):
    r.page("02   /   Méthode", "Du texte aux probabilités")
    cfg = selection["models"]["fusion"]
    seeds = cfg["seeds"]
    r.h("Deux familles de réseaux")
    r.p("Chaque BiLSTM apprend ses vecteurs de mots et conserve les émoticônes courantes. La branche contextuelle lit les sorties du onzième bloc figé de BERT. Elle projette chaque jeton de 768 à 128 dimensions, puis réunit le maximum, la moyenne et une somme pondérée par attention. Les jetons de remplissage sont ignorés.")
    r.p("Les graines " + ", ".join(map(str,seeds)) + " donnent trois entraînements par famille. Nous calculons la moyenne des probabilités dans chaque famille. L’ensemble léger utilise uniquement les BiLSTM. La fusion combine les deux moyennes.")
    r.h("Pondération des classes et des sources")
    r.p("La perte est une entropie croisée. Pour chaque classe, le poids vaut (effectif moyen / effectif de la classe) à la puissance 0,32, calculé sur GoEmotions filtré. Les textes supplémentaires reçoivent un coefficient de 0,50 pendant les deux premières époques, puis de 0,20 pour limiter l’effet du changement de domaine.")
    r.p("AdamW traite des lots de 128 exemples, au taux de 0,003 pour les BiLSTM et de 0,0015 pour les classifieurs contextuels. Nous conservons la meilleure époque sur huit au plus, avec arrêt après deux époques sans amélioration du F1 macro de sélection.")
    r.h("Séparer la sélection de la calibration")
    r.p(f"Nous répartissons les 4 946 exemples de validation par groupes de textes normalisés. Les {count(sum(selection['selection'].values()))} premiers servent à choisir les époques et la fusion. Les {count(sum(selection['calibration'].values()))} autres servent à calibrer les scores et à fixer le seuil d’avertissement.")
    r.table([["Part BERT","F1 macro","F1 peur et dégoût¹","Critère"]]+[
        [pct(v["context_ratio"]),pct(v["f1_macro"]),pct(v["f1_rare"]),pct(v["objective"])]
        for v in selection["candidates"]], [.22,.23,.32,.23])
    r.p(f"¹ Le critère accorde 80 % au F1 macro et 20 % à la moyenne des F1 de peur et de dégoût. La part retenue pour la branche contextuelle est de {pct(cfg['context_ratio'])}. Le tableau de synthèse utilise ensuite la validation entière.")

    r.page("02   /   Expériences témoins", "Quel est l’effet des données ajoutées ?")
    r.p("Nous entraînons un témoin de chaque famille sur les seuls textes filtrés de GoEmotions. La comparaison se fait à graine identique, sur les mêmes exemples de sélection. Les autres graines permettent d’observer la variabilité des entraînements enrichis.")
    rows = [["Famille","Données","Graine","Époque","F1 macro","F1 rare¹"]]
    for kind,label in [("words","BiLSTM"),("context","Contextuel")]:
        trials = selection["comparisons"][kind]
        for seed in [None, *seeds]:
            trial = trials["control_42"] if seed is None else trials["augmented"][str(seed)]
            name = f"control_{kind}_42" if seed is None else f"{kind}_{seed}"
            training = result("robust/"+name)
            rows.append([label,"Filtrées" if seed is None else "Enrichies",training["seed"],
                         training["best_epoch"],pct(trial["f1_macro"]),pct(trial["f1_rare"])])
    r.table(rows,[.20,.17,.13,.14,.18,.18],8.9)
    r.p("¹ Le F1 rare est la moyenne des F1 de peur et de dégoût. Seules 48 annotations de peur et 41 de dégoût figurent dans la sélection. Quelques prédictions peuvent modifier le classement des variantes.")
    r.h("Comparaison à graine fixe")
    for kind,label in [("words","BiLSTM"),("context","Branche contextuelle")]:
        trials = selection["comparisons"][kind]
        control, added = trials["control_42"], trials["augmented"]["42"]
        r.p(f"{label}  ·  Le F1 macro passe de {pct(control['f1_macro'])} à {pct(added['f1_macro'])}. Pour les deux émotions rares, la moyenne passe de {pct(control['f1_rare'])} à {pct(added['f1_rare'])}.")
    r.h("Ce que montre la comparaison")
    r.p("Sur ces essais, les données supplémentaires seules ne suffisent pas à améliorer le F1 macro. Le système final combine plusieurs graines et deux familles de réseaux. Pour isoler l’effet de l’enrichissement sur la fusion, il faudrait aussi entraîner les six réseaux témoins et comparer les deux fusions selon le même protocole.")


def rare_classes(r, runs, ci):
    r.page("06   /   Interprétation", "La fusion améliore-t-elle chaque classe ?")
    fusion, bert = runs["fusion"], runs["bert"]
    diff = fusion["f1_macro"] - bert["f1_macro"]
    r.p(f"L’écart de F1 macro entre la fusion et BERT est de {points(diff)} points. L’intervalle de confiance à 95 % de cet écart va de {interval(ci['vs_bert_ci'])} points. La moyenne masque des différences entre les émotions.")
    r.h("F1 par classe sur les mêmes commentaires")
    r.table([["Émotion","TF-IDF","BiLSTM","BERT","Léger","Fusion"]]+[
        [fr,*[pct(run["report"][c]["f1-score"]) for run in runs.values()]]
        for fr,c in zip(FR,CLASSES)],[.20]+[.16]*5,8.9)
    r.h("Écart de F1 entre la fusion et BERT, en points")
    x0, width = PAD+98, 269
    def axis(value):
        return x0 + width*(value+.12)/.36
    y = r.y+6
    for tick in (-.1, 0., .1, .2):
        x = axis(tick)
        r.rect(x,y-8,.9,139,GRAY if tick==0 else "#DDE5E8")
        r.text(x-7,y+144,f"{round(tick*100):+d}" if tick else "0",8,GRAY)
    for i,(fr,c) in enumerate(zip(FR,CLASSES)):
        center = y+i*20
        a,b = ci["by_class"][c]["vs_bert_ci"]
        delta = fusion["report"][c]["f1-score"] - bert["report"][c]["f1-score"]
        color = TEAL if a>0 else (AMBER if b<0 else GRAY)
        r.text(PAD,center+3,fr,9,DARK,True)
        r.rect(axis(a),center-1,axis(b)-axis(a),2,color)
        r.rect(axis(delta)-3,center-3,6,6,color)
        r.text(x0+width+10,center+3,points(delta),9,color,True)
        r.text(x0+width+58,center+3,interval([a,b]),8.2,GRAY)
    r.y = y+166
    r.p("Le carré représente l’écart observé. Le segment indique son intervalle bootstrap à 95 %. Lorsqu’il traverse zéro, l’échantillon ne permet pas de conclure sur le sens de l’écart.")
    for i in (3,5):
        def errors(model):
            cm = model["confusion"]
            return cm[i][i], sum(row[i] for row in cm)-cm[i][i]
        hits, wrong = errors(fusion)
        before, fp = errors(bert)
        r.p(f"{FR[i]}  ·  La fusion retrouve {hits} cas sur {sum(fusion['confusion'][i])}, contre {before} pour BERT. Elle produit {wrong} fausses alertes, contre {fp} pour BERT. " +
            ("Le rappel augmente, mais la perte de précision fait baisser le F1." if i==3 else
             "La réduction des fausses alertes explique une grande partie du gain de F1."))


def calibration(r, runs, reliability):
    r.page("06   /   Fiabilité", "Comment lire la confiance annoncée ?")
    r.h("Ajuster les probabilités sans changer leur classement")
    r.p("Après sélection, nous ajustons une température T pour minimiser la perte logarithmique sur la partition de calibration. Pour chaque classe, nous élevons sa probabilité à la puissance 1/T puis divisons par la somme des sept valeurs. La classe dominante et le F1 restent inchangés.")
    r.p("L’erreur de calibration attendue (ECE) répartit la confiance maximale en dix intervalles. Elle mesure l’écart absolu moyen entre confiance et taux de réussite, pondéré par le nombre de textes dans chaque intervalle. La perte logarithmique pénalise les erreurs très confiantes. Le score de Brier additionne les erreurs quadratiques sur les sept probabilités.")
    rows = [["Modèle","Étape","T","ECE","Perte log.","Brier"]]
    for name in ("robust","fusion"):
        for step, label in [("before","Avant"),("after","Après")]:
            q = reliability[name][step]
            t = 1 if step=="before" else runs[name]["config"]["temperature"]
            rows.append([SHORT[name],label,decimal(t,3),pct(q["ece"]),decimal(q["nll"],4),decimal(q["brier"],4)])
    r.table(rows,[.25,.14,.12,.16,.18,.15],8.9)
    r.p("Des valeurs plus faibles sont préférables pour ces trois mesures. Sur le test, toutes diminuent pour la fusion. Pour l’ensemble léger, la perte logarithmique baisse légèrement tandis que l’ECE et le score de Brier augmentent.")
    r.h("Que se passe-t-il au seuil d’avertissement ?")
    r.p("Nous essayons des seuils de 50 % à 95 % par pas de cinq points. Nous retenons le premier qui couvre au moins 100 exemples de calibration et dont la borne basse de Wilson à 95 % atteint 80 % d’exactitude. Le tableau présente ensuite les résultats sur le test.")
    rows = [["Modèle","Seuil","Textes","Couverture","Exactitude¹","IC à 95 %¹"]]
    for name in ("robust","fusion"):
        q = reliability[name]["after"]["selective"]
        rows.append([SHORT[name],pct(q["threshold"]),count(q["n"]),pct(q["coverage"]),
                     pct(q["accuracy"]),interval(q["interval"])])
    r.table(rows,[.20,.13,.12,.16,.17,.22],8.4)
    r.p(f"¹ Exactitude et intervalle de Wilson en pourcentage sur les seuls textes retenus. Pour la fusion, {count(4968-q['n'])} textes restent sous le seuil. L’application signale l’incertitude et propose alors une seconde hypothèse. Sur le test entier, l’exactitude est de {pct(runs['fusion']['accuracy'])}.")


def external_test(r, external):
    r.page("06   /   Généralisation", "Des commentaires aux récits personnels")
    r.h("Un test réservé dans EmpatheticDialogues")
    r.p(f"Nous évaluons les modèles sur {count(sum(external['support'].values()))} descriptions de situations de la partition de test d’EmpatheticDialogues. Aucune de ces descriptions normalisées ne se retrouve dans l’entraînement ou la validation. Le test porte sur de nouveaux dialogues issus d’une source déjà représentée dans les données enrichies.")
    r.p("Les six émotions de ce test sont pondérées à parts égales pour le F1 macro. Il n’existe aucun exemple neutre de référence. Une prédiction neutre reste une erreur pour la classe attendue. Le protocole diffère donc du test à sept classes de GoEmotions.")
    keys = ("bilstm","robust","fusion")
    r.table([["Émotion","Effectif", *[SHORT[k] for k in keys]]]+[
        [fr,count(external["support"][c]),*[pct(external[k]["f1"][c]) for k in keys]]
        for c,fr in zip(CLASSES, FR) if external["support"][c]]+
        [[label,"—",*[pct(external[k][metric]) for k in keys]]
         for label,metric in [("F1 macro","f1_macro"),("Exactitude","accuracy")]],
        [.22,.16,.18,.25,.19])
    r.h("Interprétation")
    r.p(f"Sur ces récits, la fusion atteint un F1 de {pct(external['fusion']['f1']['fear'])} pour la peur et de {pct(external['fusion']['f1']['disgust'])} pour le dégoût. La colère reste difficile à reconnaître. Les situations personnelles et les répliques courtes ne présentent pas les mêmes indices linguistiques.")
    r.p("Ce résultat décrit le transfert à de nouvelles situations anglophones. Il ne suffit pas à valider le modèle sur des avis clients, des messages en français ou en darija. Pour vérifier ces usages, il faudrait constituer un test annoté dans chaque domaine et chaque langue.")


def reproduction(r, reliability):
    r.page("08   /   Application", "De la prédiction à la vérification")
    r.h("Utiliser l’application")
    r.p("Dans Gradio, l’utilisateur saisit un court texte en anglais et choisit un modèle. L’interface présente les sept scores par ordre décroissant. Elle signale les entrées tronquées et les estimations incertaines. Le panneau de fiabilité donne les effectifs, la précision, le rappel et le F1 de chaque classe.")
    r.p("Le fichier HTML autonome utilise le modèle TF-IDF. Dans Gradio, l’ensemble léger fonctionne sans télécharger BERT. Après restauration de BERT, la fusion est sélectionnée grâce à son F1 macro de validation.")
    r.h("Exemple de lecture des scores de la fusion")
    bins = reliability["fusion"]["after"]["bins"]
    rows = [["Confiance maximale","Textes","Confiance moyenne","Exactitude"]]
    for low, high in [(0,5),(5,6),(6,7),(7,8),(8,9),(9,10)]:
        group = [b for b in bins if low<=b["bin"]<high]
        n = sum(b["n"] for b in group)
        if n:
            means = [sum(b["n"]*b[k] for b in group)/n for k in ("confidence","accuracy")]
            rows.append([f"{low*10} à {high*10} %",count(n),*map(pct,means)])
    r.table(rows,[.30,.15,.31,.24])
    r.p("La borne supérieure est exclue, sauf pour le dernier intervalle. Les fréquences sont mesurées sur des groupes de commentaires. Même dans la tranche la plus confiante, le modèle peut se tromper sur un message particulier.")
    r.h("Reproduire les résultats")
    r.p("Après installation des dépendances, exécuter python -m src.restore_bert puis python app.py pour utiliser les poids publiés. Pour réentraîner les ensembles, exécuter python -m src.run --robust. Cette commande remplace leurs poids et recalcule les évaluations.")
    r.p("Les fichiers results/selection.json et results/reliability.json détaillent les réglages et la calibration. Les fichiers de prédictions permettent de vérifier les scores par identifiant. La commande python -m src.report régénère le PDF à partir des résultats disponibles.")
    url = "https://github.com/Houssam265/Emotions-Detection"
    r.text(PAD,r.y,url,10,TEAL,True)
    r.pdf.linkURL(url,(PAD,H-r.y-4,W-PAD,H-r.y+10))


def generate():
    runs = reports(extended=True)
    enriched = "fusion" in runs and "robust" in runs and all(k in runs for k in REFERENCES)
    if enriched:
        corpus = result("corpus")
        selection = result("selection")
        reliability = result("reliability")
        if any(selection["models"][k] != runs[k]["config"] for k in ("robust","fusion")):
            raise ValueError("Les résultats ne correspondent pas aux réglages sélectionnés.")
    else:
        runs = reports()
    base = runs["baseline"]
    best = max(runs, key=lambda x:runs[x]["config"]["dev_f1"])
    win = runs[best]
    stats = result("data")
    r = Report()
    r.page("Projet de fin de module   /   NLP", "Détection des émotions dans les textes")
    r.rect(PAD,137,WIDTH,137,DARK)
    r.text(PAD+17,167,"CLASSIFICATION DE MESSAGES COURTS EN ANGLAIS",10,"#83E2CE",True)
    r.text(PAD+17,202,"Une émotion dominante parmi sept",19,WHITE,True)
    r.text(PAD+17,232,TEAM,10,WHITE)
    r.text(PAD+17,252,"Encadrement  ·  Pr. Y. EL YOUNOUSSI     /     Soutenance  ·  4 janvier 2027",9,WHITE)
    r.y=304
    r.h("Question de recherche")
    r.p("Comment reconnaître la peur et le dégoût quand la joie et les messages neutres dominent les données ? Nous comparons les modèles sur les mêmes 4 968 commentaires de test. Le F1 macro donne le même poids à chacune des sept émotions.")
    if enriched:
        r.h("Deux approches complémentaires")
        r.p(f"Après filtrage, nous ajoutons {count(corpus['extra'])} textes de MELD et d’EmpatheticDialogues. L’ensemble léger regroupe trois BiLSTM. La fusion associe leurs prédictions à celles de trois classifieurs qui exploitent les représentations de BERT.")
    r.h("Résultats sur GoEmotions")
    r.table([["Modèle","F1 macro valid.","F1 macro test","Exactitude test"]]+[
        [SHORT[k], pct(v["config"]["dev_f1"]), pct(v["f1_macro"]), pct(v["accuracy"])]
        for k,v in runs.items()], [.28,.24,.23,.25])
    r.p(f"Le modèle retenu sur la validation est « {SHORT[best]} ». Sur le test, son F1 atteint {pct(win['report']['fear']['f1-score'])} pour la peur et {pct(win['report']['disgust']['f1-score'])} pour le dégoût.")
    if enriched:
        diff = runs["fusion"]["f1_macro"] - runs["bert"]["f1_macro"]
        r.p(f"Par rapport à BERT, l’écart de F1 macro est de {points(diff)} points. Le F1 du dégoût progresse et celui de la peur recule légèrement. Les scores incluent toutes les prédictions, même celles que l’application signale comme incertaines.")
    elif len(runs)<3:
        r.p("Expériences à compléter pour " + ", ".join(REFERENCES[k] for k in REFERENCES if k not in runs) + ".")

    r.page("01   /   Données", "Des annotations aux sept classes")
    r.p("GoEmotions rassemble des commentaires Reddit en anglais, annotés manuellement. Les fichiers officiels utilisés ici contiennent 54 263 lignes. Chaque ligne associe un texte, un ou plusieurs indices d’émotions et un identifiant de commentaire.")
    r.h("Règle de sélection")
    r.p("La table d’Ekman fournie par Google Research associe chaque émotion à un groupe. Nous ajoutons la classe neutre. Un commentaire portant admiration et joie est conservé comme joie. Un commentaire portant colère et dégoût est exclu, faute de groupe unique. Cette opération élimine 4 794 cas et limite la portée des résultats aux messages ainsi sélectionnés.")
    r.table([["Partition","Départ","Écartés","Conservés"]]+[
        [t,stats[s]["raw"],stats[s]["removed"],stats[s]["kept"]] for s,t in
        [("train","Entraînement"),("dev","Validation"),("test","Test")]], [.31,.22,.22,.25])
    r.chart("distribution",198)
    r.h("Déséquilibre et longueur")
    r.p("La joie est 30,6 fois plus fréquente que le dégoût dans l’entraînement. Sur l’ensemble retenu, la médiane est de 12 mots et le 95e centile de 24 mots, après découpage par espaces. Un mot peut correspondre à plusieurs jetons WordPiece dans BERT.")
    r.p("Aucun identifiant n’apparaît dans deux partitions. En revanche, 42 textes de validation et 35 du test figurent à l’identique dans l’entraînement. Une seconde mesure exclut ces 35 textes sans modifier la comparaison officielle.")

    if enriched:
        training_data(r, stats, corpus)

    r.page("02   /   Références", "Trois façons de représenter le texte")
    r.h("TF-IDF et régression logistique")
    r.p("Les mots, bigrammes et suites de points d’interrogation ou d’exclamation sont extraits en minuscules. Les termes présents dans moins de deux textes d’entraînement sont écartés. Les fréquences sont transformées par 1 + log(tf), pondérées par l’IDF puis normalisées en norme L2. Le classifieur multinomial apprend un score linéaire par groupe.")
    r.table([["C","F1 validation sans poids","F1 validation avec poids"]]+[
        [c,pct(base["history"][i]["dev_f1"]),pct(base["history"][i+3]["dev_f1"])]
        for i,c in enumerate([1,4,12])],[.13,.43,.44])
    r.p("À C = 12, la pondération inverse des fréquences améliore le F1 de validation de 1,30 point. Le vocabulaire et les statistiques TF-IDF sont appris uniquement sur l’entraînement.")
    r.h("BiLSTM et GloVe")
    r.p("Chaque jeton reçoit un vecteur ajustable de dimension 50. Les mots connus sont initialisés avec GloVe 6B. Les autres vecteurs sont initialisés aléatoirement. Le réseau lit jusqu’à 40 jetons dans les deux sens avec 64 unités par sens. La moyenne et le maximum des sorties hors remplissage sont concaténés, puis projetés vers sept scores.")
    r.h("BERT-base-cased")
    mode = runs.get("bert",{}).get("config",{}).get("mode")
    r.p("Le tokenizer WordPiece conserve la casse et limite l’entrée à 48 jetons, marqueurs inclus. La représentation contextuelle de [CLS] passe par le pooler et une couche de classification. " + ("Le mode complet ajuste les douze blocs et les embeddings." if mode=="full" else "Le mode local fige les embeddings et les onze premiers blocs. Leurs sorties sont conservées en demi-précision sur disque. Le douzième bloc, le pooler et le classifieur sont ajustés. Un mode complet est disponible pour GPU."))
    r.h("Sélection et arrêt anticipé")
    r.p("Les réseaux utilisent AdamW, une entropie croisée pondérée et un écrêtage de la norme du gradient à 1. Par défaut, le poids de classe est proportionnel à 1/√effectif. La meilleure époque de validation est enregistrée. Deux époques consécutives sans progrès arrêtent l’entraînement. Graine aléatoire fixée à 42.")

    if enriched:
        ensemble_method(r, selection)

    r.page("03   /   Évaluation", "Que mesure le F1 macro ?")
    r.p("La précision mesure la part de prédictions correctes parmi les messages attribués à une classe. Le rappel mesure la part d’exemples retrouvés parmi ceux qui portent cette annotation. Le F1 combine les deux par leur moyenne harmonique.")
    r.rect(PAD,r.y-8,WIDTH,47,PALE)
    r.text(PAD+14,r.y+19,"F1 = 2PR / (P + R)       •       F1 macro = somme des sept F1 / 7",11,TEAL,True)
    r.y+=63
    r.p("Prédire systématiquement la joie donnerait 37,50 % d’exactitude sur le test mais un F1 macro de seulement 7,79 %. Le F1 macro rend donc visible l’échec sur les petits groupes. Les scores non définis sont fixés à zéro.")
    r.h("F1 par classe des modèles de référence")
    r.chart("f1_classes",188)
    r.h("Sensibilité aux textes répétés")
    r.table([["Modèle","F1 sur 4 968 textes","F1 sur 4 933 textes"]]+[
        [SHORT[k],pct(v["f1_macro"]),pct(v["f1_without_duplicates"])] for k,v in runs.items()],
        [.26,.37,.37])
    r.p("Le dernier calcul exclut les 35 textes présents à l’identique dans l’entraînement initial de GoEmotions. Nous appliquons ce même filtre à chaque modèle pour garder un test comparable. Il ne détecte pas les paraphrases.")

    for key in (["fusion","robust",*REFERENCES] if enriched else runs):
        run = runs[key]
        r.page("04   /   Détail du test", SHORT[key] + " par émotion")
        r.table([["Classe","Précision","Rappel","F1","Effectif"]]+[
            [fr, *[pct(run["report"][c][m]) for m in ("precision","recall","f1-score")],
             int(run["report"][c]["support"])] for c,fr in zip(CLASSES,FR)],[.24,.21,.19,.18,.18])
        r.matrix(run["confusion"])
        cm = run["confusion"]
        val,i,j = max((v,i,j) for i,row in enumerate(cm) for j,v in enumerate(row) if i!=j)
        r.h("Lecture des erreurs")
        r.p(f"La confusion la plus fréquente concerne {val} textes annotés « {FR[i]} » et classés « {FR[j]} ». Le modèle identifie correctement {cm[3][3]} cas de peur sur 80 et {cm[5][5]} cas de dégoût sur 76.")
        wrong = sum(row[5] for row in cm)-cm[5][5]
        r.p(f"Parmi les {76-cm[5][5]} cas de dégoût manqués, {cm[5][1]} sont attribués à la colère et {cm[5][6]} à la classe neutre. À l’inverse, le modèle attribue à tort le dégoût à {wrong} commentaires.")

    if len(runs)>1:
        ci = bootstrap(runs, save=False)
        r.page("05   /   Comparaison", "Quelle incertitude sur les scores ?")
        r.p("Pour quantifier la variabilité liée au choix des commentaires, nous tirons 2 000 échantillons de 4 968 lignes avec remise dans le test. À chaque tirage, les modèles sont évalués sur les mêmes identifiants. Les bornes sont les centiles 2,5 et 97,5 des scores obtenus.")
        r.h("F1 macro et écart par rapport à TF-IDF")
        r.table([["Modèle","F1 (%)","IC à 95 %","Écart (pts)","IC de l’écart"]]+[
            [SHORT[k],pct(runs[k]["f1_macro"])[:-2],interval(v["f1_ci"]),
             "—" if k=="baseline" else f"{v['delta']*100:+.2f}".replace(".",","),
             "—" if k=="baseline" else interval(v["delta_ci"])] for k,v in ci.items()],
            [.21,.13,.24,.17,.25],8.8)
        r.p("Ces intervalles mesurent la variabilité du test sous une hypothèse de commentaires indépendants. Ils ne couvrent ni les variations entre entraînements ni un changement de domaine.")
        if "vs_bilstm_ci" in ci.get("bert",{}):
            bounds=ci["bert"]["vs_bilstm_ci"]
            diff=100*(runs["bert"]["f1_macro"]-runs["bilstm"]["f1_macro"])
            conclusion=(" L’intervalle contient zéro. Les données ne permettent donc pas de départager clairement les deux réseaux." if bounds[0]<=0<=bounds[1] else "")
            r.p(f"L’écart BERT moins BiLSTM vaut {diff:+.2f} point sur le test. Son intervalle à 95 % va de {interval(bounds)} points.".replace(".",",",1)+conclusion)
        if (RESULTS/"ablation_poids_validation.json").exists() and "bilstm" in runs:
            r.h("Essais du BiLSTM sur la validation")
            rows=[["Réglage","Taux","Dropout","Exposant","Époque","F1 macro"]]
            for name, label in [("bilstm","Principal"),("ablation_poids","Poids uniformes"),
                               ("ablation_lr","Taux réduit"),("ablation_dropout","Dropout réduit"),
                               ("ablation","Combiné")]:
                path=RESULTS/f"{name}_validation.json"
                if not path.exists():
                    continue
                cfg=json.loads(path.read_text())["config"]
                rows.append([label,decimal(cfg["lr"],3),decimal(cfg["dropout"],2),
                             decimal(cfg["weight_power"],1),cfg["best_epoch"],pct(cfg["dev_f1"])])
            r.table(rows,[.24,.13,.15,.16,.14,.18],8.8)
            r.p("Les trois variantes à un facteur conservent le protocole principal et la graine 42. L’exposant 0 attribue le même poids à toutes les classes. L’exposant 0,5 utilise la racine carrée de la fréquence inverse. Le réglage combiné modifie trois facteurs avec un budget de cinq époques.")
            r.p("Ces essais complémentaires décrivent la sensibilité du modèle. Le score de test publié correspond au réglage principal fixé avant ces essais. Les autres variantes restent évaluées uniquement sur la validation.")
        r.page("05   /   Apprentissage", "Suivi de la validation")
        for key,run in runs.items():
            if key not in ("bert","bilstm"):
                continue
            cfg=run["config"]
            r.h(SHORT[key]+"   /   meilleure époque "+str(cfg["best_epoch"]))
            r.p(f"Taux d’apprentissage {decimal(cfg['lr'],5)}   ·   dropout {decimal(cfg['dropout'],2)}   ·   lot de {cfg['batch']}   ·   F1 validation {pct(cfg['dev_f1'])}")
            replayed = RESULTS / "curves" / f"{key}.json"
            if "dev_loss" not in run["history"][0] and replayed.exists():
                again = json.loads(replayed.read_text(encoding="utf8"))["config"]
                r.p(f"Courbes d’une nouvelle exécution, même graine : époque {again['best_epoch']}, F1 validation {pct(again['dev_f1'])}.")
            r.chart("courbe_"+key,173)
        r.p("Les pointillés indiquent l’époque retenue. Une perte de validation qui remonte pendant que la perte d’entraînement continue de baisser signale un surapprentissage. L’arrêt anticipé conserve les poids de la meilleure époque.")

    if enriched:
        rare_classes(r, runs, ci["fusion"])
        calibration(r, runs, reliability)
        external_test(r, result("external_test"))
    elif "bert" in runs and "bilstm" in runs:
        r.page("06   /   Interprétation", "Les gains dépendent de la classe")
        r.h("F1 sur le test, par classe")
        r.table([["Classe","TF-IDF","BiLSTM","BERT","Effectif"]]+[
            [fr,*[pct(runs[k]["report"][c]["f1-score"]) for k in ("baseline","bilstm","bert")],
             int(base["report"][c]["support"])] for fr,c in zip(FR,CLASSES)],
             [.22,.2,.2,.2,.18])
        r.h("Cas de la peur")
        for name, run in runs.items():
            hits = run["confusion"][3][3]
            guesses = sum(row[3] for row in run["confusion"])
            r.p(f"{SHORT[name]} retrouve {hits} des 80 exemples de peur. Parmi les {guesses} commentaires qu’il classe comme peur, {guesses-hits} appartiennent à une autre catégorie.")
        r.h("Interprétation de la comparaison")
        bert = runs["bert"]
        if bert["config"]["mode"]=="last":
            r.p("Dans cette expérience, BERT ajuste 7 683 847 paramètres sur CPU. Les représentations des onze premiers blocs restent fixes. Le BiLSTM, lui, met à jour les vecteurs de mots et toute sa couche récurrente. La comparaison porte donc sur ces configurations précises et ne permet pas de conclure sur un BERT intégralement ajusté.")
        else:
            r.p("Dans cette expérience, tous les blocs de BERT sont ajustés. Les trois méthodes utilisent des représentations et des budgets de calcul différents. La comparaison porte sur les configurations effectivement évaluées.")
        r.p("Le dégoût ne compte que 76 exemples dans le test. Un seul exemple supplémentaire correctement détecté modifie son rappel de 1,32 point. Il faut donc interpréter les écarts modestes avec prudence.")

    r.page("07   /   Discussion", "Où le modèle se trompe-t-il ?")
    r.h("Trois commentaires du test")
    examples = [
        ("ed157d1","I feel a sense of unease tbh"),
        ("eey42p5","She is probably cheating on you. :("),
        ("effzsws","Today is the only day I really hate my job as a dog walker")]
    for uid, text in examples:
        r.p(f"{uid}   /   « {text} »")
    names = [k for k in ("baseline","bert","robust","fusion") if k in runs]
    answers = {k: predictions(k) for k in names}
    rows = [["Identifiant","Annotation",*["Léger" if k=="robust" else SHORT[k] for k in names]]]
    for uid, _ in examples:
        rows.append([uid,FR[answers["baseline"][uid][0]],*[FR[answers[k][uid][1]] for k in names]])
    r.table(rows,[.17,.18]+[.65/len(names)]*len(names),8.8)
    if enriched:
        r.p("La fusion retrouve la peur exprimée par « unease » et la tristesse du deuxième commentaire. Le troisième emploie « hate ». La colère et le dégoût sont deux lectures plausibles en l’absence du fil de discussion. Sur les 76 exemples de dégoût, la fusion en classe " + str(runs["fusion"]["confusion"][5][1]) + " en colère.")
    else:
        r.p("Le terme « unease » exprime l’inquiétude sans nommer la peur. La tokenisation de TF-IDF ignore l’émoticône du deuxième exemple. Dans le troisième, « hate » peut évoquer la colère ou le dégoût.")
    r.h("Limites et biais")
    r.p("Le groupe joie inclut aussi admiration, approbation et gratitude. Le regroupement simplifie l’apprentissage mais élargit le sens de certaines étiquettes. L’exclusion des émotions mixtes rend le corpus moins représentatif des conversations réelles. L’ironie et les références à un message précédent restent difficiles à interpréter.")
    r.p("L’anglais et les sources retenues limitent la généralisation à d’autres publics. Les probabilités calibrées restent des estimations. La sortie décrit des indices linguistiques et ne permet pas de conclure à l’état psychologique de l’auteur.")
    r.h("Conclusion")
    if enriched:
        r.p(f"La fusion atteint {pct(win['f1_macro'])} de F1 macro et {pct(win['accuracy'])} d’exactitude. Elle réduit les fausses alertes de dégoût. Pour la peur, le gain de rappel se paie par une baisse de précision. Une évaluation complémentaire devrait cibler ces deux classes et les messages mêlant plusieurs émotions.")
    else:
        r.p(f"Sur la validation, le meilleur F1 macro est celui de {SHORT[best]}. Les expériences sur les classes rares gagneraient à être répétées avec plusieurs graines.")

    if enriched:
        reproduction(r, reliability)

    r.page("Annexe   /   Références", "Données, modèles et reproductibilité")
    r.h("Regroupement utilisé")
    path = ROOT / "data/raw/ekman_mapping.json"
    if not path.exists():
        from .data import download
        download()
    mapping = json.loads(path.read_text(encoding="utf8"))
    for c,fr in zip(CLASSES, FR):
        r.p(fr + "   /   " + ", ".join(mapping.get(c, ["neutral"])))
    r.h("Sources consultables")
    for label,url in [
        ("Demszky et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL.", "https://aclanthology.org/2020.acl-main.372/"),
        ("Google Research. Fichiers TSV, ordre des étiquettes et ekman_mapping.json.", "https://github.com/google-research/google-research/tree/master/goemotions/data"),
        ("Poria et al. (2019). MELD, dialogues annotés en anglais. ACL.", "https://aclanthology.org/P19-1050/"),
        ("Rashkin et al. (2019). EmpatheticDialogues, situations et dialogues. ACL.", "https://aclanthology.org/P19-1534/"),
        ("Pennington, Socher et Manning (2014). GloVe: Global Vectors for Word Representation.", "https://aclanthology.org/D14-1162/"),
        ("Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.", "https://aclanthology.org/N19-1423/"),
        ("Google BERT. Poids préentraînés et tokenizer cased.", "https://huggingface.co/google-bert/bert-base-cased")]:
        r.text(PAD,r.y,label,9.7)
        r.text(PAD,r.y+16,url,9,TEAL)
        r.pdf.linkURL(url,(PAD,H-r.y-19,W-PAD,H-r.y-5))
        r.y+=42
    r.p("Le test GoEmotions porte sur les sept classes du projet. Ses scores ne sont pas directement comparables aux scores publiés sur les 28 étiquettes d’origine.")
    r.check()
    r.pdf.save()


if __name__=="__main__":
    generate()
