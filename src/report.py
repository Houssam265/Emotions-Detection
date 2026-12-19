"""Rapport PDF construit à partir des statistiques et des expériences terminées."""
import json
from pathlib import Path
import matplotlib
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.pagesizes import A4
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from .data import ROOT, RESULTS, FR, CLASSES
from .figures import SHORT, DARK, TEAL, AMBER
from .evaluate import reports
from .analysis import bootstrap

TEAM = "ES SERRAR Achraf   ·   ESSAMIT Taha   ·   HARISS Houssam"
W, H = A4
PAD = 44
WIDTH = W - 2*PAD
GRAY = "#486271"
PALE = "#EAF4F2"
WHITE = "#FFFFFF"


def pct(x):
    return f"{100*x:.2f} %".replace(".", ",")


class Report:
    def __init__(self):
        for label, font in [("Reg","DejaVuSans"),("Bold","DejaVuSans-Bold")]:
            source = Path(matplotlib.get_data_path()) / "fonts/ttf" / (font + ".ttf")
            pdfmetrics.registerFont(TTFont(label, str(source)))
        self.pdf = Canvas(str(ROOT / "docs" / "Rapport.pdf"), pagesize=A4)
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
        self.rect(0,0,W,7,TEAL)
        self.text(PAD,44,"ENSA TÉTOUAN     /     DEEP LEARNING     /     2026–2027",9,TEAL,True)
        self.text(PAD,79,section.upper(),10,GRAY,True)
        self.text(PAD,110,title,21,DARK,True)
        self.rect(PAD,789,WIDTH,1,"#DDE5E8")
        self.text(PAD,809,"GÉNIE INFORMATIQUE   /   3e ANNÉE     •     GOEMOTIONS",8,GRAY,True)
        self.text(W-PAD-15,809,f"{self.n:02d}",9,TEAL,True)
        self.y = 140

    def check(self):
        if self.y > 792:
            raise ValueError(f"Contenu trop long page {self.n} : {self.y}")

    def h(self, t):
        self.text(PAD,self.y+3,t,13,TEAL,True)
        self.y += 25

    def p(self, t):
        for line in simpleSplit(t, "Reg", 10.3, WIDTH-1):
            self.text(PAD,self.y,line,10.3)
            self.y += 15.6
        self.y += 10

    def table(self, rows, widths, size=9.3):
        y = self.y-10
        for i, row in enumerate(rows):
            self.rect(PAD,y,WIDTH,23,DARK if not i else (PALE if i%2 else "#F5F8FA"))
            x = PAD+8
            for j,(val,w) in enumerate(zip(row,widths)):
                font = "Bold" if not i or not j else "Reg"
                if pdfmetrics.stringWidth(str(val),font,size) > WIDTH*w-12:
                    raise ValueError(f"Cellule trop longue page {self.n} : {val}")
                self.text(x,y+15,str(val),size,WHITE if not i else DARK,font=="Bold")
                x += WIDTH*w
            y += 23
        self.y = y+24

    def chart(self, stem, height):
        self.pdf.drawImage(str(RESULTS / f"{stem}.png"), PAD, H-self.y-height+9,
                           width=WIDTH, height=height, preserveAspectRatio=True, anchor="c")
        self.y += height+13


def generate():
    runs = reports()
    base = runs["baseline"]
    best = max(runs, key=lambda x:runs[x]["config"]["dev_f1"])
    win = runs[best]
    stats = json.loads((RESULTS / "data.json").read_text(encoding="utf8"))
    r = Report()
    r.page("Projet de fin de module   /   NLP", "Détection des émotions dans les textes")
    r.rect(PAD,137,WIDTH,137,DARK)
    r.text(PAD+17,167,"CLASSIFICATION DE MESSAGES COURTS EN ANGLAIS",10,"#83E2CE",True)
    r.text(PAD+17,202,"Une émotion dominante parmi sept",19,WHITE,True)
    r.text(PAD+17,232,TEAM,10,WHITE)
    r.text(PAD+17,252,"Encadrement  ·  Pr. Y. EL YOUNOUSSI     /     Soutenance  ·  4 janvier 2027",9,WHITE)
    r.y=310
    r.h("Question de recherche")
    r.p("Un modèle de classification peut-il reconnaître l’émotion dominante d’un message court, y compris lorsque cette émotion est rare dans les données ? Un avis client peut exprimer une inquiétude ou une déception sans les nommer. L’absence de ton de voix et de contexte rend la distinction difficile.")
    r.h("Protocole")
    r.p("Nous ramenons les 28 étiquettes de GoEmotions à sept groupes et gardons 49 469 commentaires. Le découpage officiel est conservé. La sélection repose sur le F1 macro de validation. Chaque groupe compte autant, du dégoût à la joie.")
    r.h("Résultats mesurés")
    r.table([["Modèle","F1 validation","F1 test","Accuracy test"]]+[
        [SHORT[k], pct(v["config"]["dev_f1"]), pct(v["f1_macro"]), pct(v["accuracy"])]
        for k,v in runs.items()], [.26,.25,.23,.26])
    r.p(f"Le modèle retenu sur la validation est {SHORT[best]}. Sur le test, son F1 vaut {pct(win['report']['joy']['f1-score'])} pour la joie et {pct(win['report']['disgust']['f1-score'])} pour le dégoût. La fiabilité varie sensiblement selon l’émotion.")
    if len(runs)==3:
        leader=max(runs, key=lambda n:runs[n]["f1_macro"])
        r.p(f"Sur le test, {SHORT[leader]} obtient le meilleur F1 macro observé. Le choix par défaut de la démonstration reste fondé sur la validation afin de préserver le rôle du test comme évaluation indépendante.")
    if len(runs)<3:
        r.p("Expériences en attente de résultats complets sur le test : " + ", ".join(SHORT[k] for k in SHORT if k not in runs) + ". La comparaison des trois modèles reste à compléter.")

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

    r.page("02   /   Méthode", "Trois façons de représenter le texte")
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

    r.page("03   /   Évaluation", "Que mesure le F1 macro ?")
    r.p("La précision mesure la part de prédictions correctes parmi les messages attribués à une classe. Le rappel mesure la part d’exemples retrouvés parmi ceux qui portent cette annotation. Le F1 combine les deux par leur moyenne harmonique.")
    r.rect(PAD,r.y-8,WIDTH,47,PALE)
    r.text(PAD+14,r.y+19,"F1 = 2PR / (P + R)       •       F1 macro = somme des sept F1 / 7",11,TEAL,True)
    r.y+=63
    r.p("Prédire systématiquement la joie donnerait 37,50 % d’accuracy sur le test mais un F1 macro de seulement 7,79 %. Le F1 macro rend donc visible l’échec sur les petits groupes. Les scores non définis sont fixés à zéro.")
    r.chart("f1_classes",210)
    r.h("Sensibilité aux textes répétés")
    r.table([["Modèle","F1 sur 4 968 textes","F1 sur 4 933 textes"]]+[
        [SHORT[k],pct(v["f1_macro"]),pct(v["f1_without_duplicates"])] for k,v in runs.items()],
        [.26,.37,.37])
    r.p("La seconde colonne de scores conserve les exemples dont le texte exact est absent de l’entraînement. Ce contrôle ne détecte pas les paraphrases. Une seule graine a été utilisée, les petits écarts ne suffisent donc pas à établir une supériorité générale.")

    for key,run in runs.items():
        r.page("04   /   Détail du test", SHORT[key] + " par émotion")
        r.table([["Classe","Précision","Rappel","F1","Effectif"]]+[
            [fr, *[pct(run["report"][c][m]) for m in ("precision","recall","f1-score")],
             int(run["report"][c]["support"])] for c,fr in zip(CLASSES,FR)],[.24,.21,.19,.18,.18])
        r.chart("confusion_"+key,327)
        cm = run["confusion"]
        val,i,j = max((v,i,j) for i,row in enumerate(cm) for j,v in enumerate(row) if i!=j)
        r.p(f"La confusion la plus fréquente concerne {val} textes annotés « {FR[i]} » et classés « {FR[j]} ». Pour les classes rares, le modèle identifie correctement {cm[3][3]} cas de peur sur 80 et {cm[5][5]} cas de dégoût sur 76.")

    if len(runs)>1:
        ci=bootstrap(runs)
        r.page("05   /   Comparaison", "Quelle incertitude sur les scores ?")
        r.p("Pour quantifier la variabilité liée au choix des commentaires, nous tirons 2 000 échantillons de 4 968 lignes avec remise dans le test. À chaque tirage, les modèles sont évalués sur les mêmes identifiants. Les bornes sont les centiles 2,5 et 97,5 des scores obtenus.")
        r.h("F1 macro et écart par rapport à TF-IDF")
        def interval(bounds):
            return " à ".join(f"{100*x:.2f}".replace(".",",") for x in bounds)
        r.table([["Modèle","F1 (%)","IC à 95 %","Écart (pts)","IC de l’écart"]]+[
            [SHORT[k],pct(runs[k]["f1_macro"])[:-2],interval(v["f1_ci"]),
             "—" if k=="baseline" else f"{v['delta']*100:+.2f}".replace(".",","),
             "—" if k=="baseline" else interval(v["delta_ci"])] for k,v in ci.items()],
            [.19,.14,.25,.18,.24],8.8)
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
                rows.append([label,cfg["lr"],cfg["dropout"],cfg["weight_power"],cfg["best_epoch"],pct(cfg["dev_f1"])])
            r.table(rows,[.24,.13,.15,.16,.14,.18],8.8)
            r.p("Les trois variantes à un facteur conservent le protocole principal et la graine 42. L’exposant 0 attribue le même poids à toutes les classes. L’exposant 0,5 utilise la racine carrée de la fréquence inverse. Le réglage combiné modifie trois facteurs avec un budget de cinq époques.")
            r.p("Ces essais complémentaires décrivent la sensibilité du modèle. Le score de test publié correspond au réglage principal fixé avant ces essais. Les autres variantes restent évaluées uniquement sur la validation.")
        r.page("05   /   Apprentissage", "Suivi de la validation")
        for key,run in runs.items():
            if key=="baseline":
                continue
            cfg=run["config"]
            r.h(SHORT[key]+"   /   meilleure époque "+str(cfg["best_epoch"]))
            r.p(f"Taux d’apprentissage {cfg['lr']:g}   ·   dropout {cfg['dropout']}   ·   lot de {cfg['batch']}   ·   F1 validation {pct(cfg['dev_f1'])}")
            r.chart("courbe_"+key,173)
        r.p("Les pointillés indiquent l’époque retenue. Une baisse de la perte d’entraînement accompagnée d’un recul du F1 de validation peut indiquer un surapprentissage.")

    if "bert" in runs and "bilstm" in runs:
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
    r.h("Trois erreurs réelles du modèle TF-IDF")
    r.p("« I feel a sense of unease tbh »  ·  Peur prédite comme joie. L’inquiétude est exprimée sans le mot fear. Un groupe de mots fréquent comme « I feel » peut apparaître dans de nombreux contextes différents. Identifiant ed157d1.")
    r.p("« She is probably cheating on you. :( »  ·  Tristesse prédite comme neutre. Le motif de tokenisation de TF-IDF écarte les deux signes qui composent l’émoticône. Une piste concrète consiste à conserver les émoticônes comme jetons. Identifiant eey42p5.")
    r.p("« Today is the only day I really hate my job as a dog walker »  ·  Dégoût prédit comme tristesse. Plusieurs lectures de cette réaction négative sont plausibles sans le fil de discussion. Identifiant effzsws.")
    r.h("Limites et biais")
    r.p("Le groupe joie inclut aussi admiration, approbation et gratitude. Le regroupement simplifie l’apprentissage mais élargit le sens de certaines étiquettes. L’exclusion des émotions mixtes rend le corpus moins représentatif des conversations réelles. L’ironie et les références à un message précédent restent difficiles à interpréter.")
    r.p("La source Reddit et l’anglais limitent la généralisation à d’autres publics, au français ou à la darija. Les probabilités ne sont pas calibrées. La sortie décrit des indices linguistiques et ne permet pas de conclure à l’état psychologique de l’auteur.")
    r.h("Démonstration et perspectives")
    r.p("L’application Gradio charge les poids locaux et affiche les sept probabilités. Elle rejette les entrées vides, les symboles seuls et les messages dépassant 1 000 caractères. Pour reproduire l’expérience, suivre le README et consulter les fichiers JSON et CSV du dossier results.")
    r.p("Pour prolonger l’étude, il serait utile de répéter les essais avec plusieurs graines, de tester les émoticônes et de comparer la classification actuelle à une tâche multi-étiquette où les émotions mixtes seraient conservées.")

    r.page("Annexe   /   Références", "Données, modèles et reproductibilité")
    r.h("Regroupement utilisé")
    mapping = json.loads((ROOT / "data/raw/ekman_mapping.json").read_text())
    for c,fr in zip(CLASSES, FR):
        r.p(fr + "   /   " + ", ".join(mapping.get(c, ["neutral"])))
    r.h("Sources consultables")
    for label,url in [
        ("Demszky et al. (2020). GoEmotions: A Dataset of Fine-Grained Emotions. ACL.", "https://aclanthology.org/2020.acl-main.372/"),
        ("Google Research. Fichiers TSV, ordre des étiquettes et ekman_mapping.json.", "https://github.com/google-research/google-research/tree/master/goemotions/data"),
        ("Pennington, Socher et Manning (2014). GloVe: Global Vectors for Word Representation.", "https://aclanthology.org/D14-1162/"),
        ("Devlin et al. (2019). BERT: Pre-training of Deep Bidirectional Transformers. NAACL.", "https://aclanthology.org/N19-1423/"),
        ("Google BERT. Poids préentraînés et tokenizer cased.", "https://huggingface.co/google-bert/bert-base-cased")]:
        r.text(PAD,r.y,label,9.7)
        r.text(PAD,r.y+16,url,9,TEAL)
        r.pdf.linkURL(url,(PAD,H-r.y-19,W-PAD,H-r.y-5))
        r.y+=42
    r.p("Les scores de ce rapport sont calculés sur les sept classes du projet. Ils ne sont pas directement comparables aux scores publiés sur les 28 étiquettes d’origine.")
    r.check()
    r.pdf.save()


if __name__=="__main__":
    generate()
