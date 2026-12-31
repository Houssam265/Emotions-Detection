"""Composants HTML de la démonstration Gradio, sans dépendance réseau."""
import csv
import json
from functools import lru_cache
from html import escape
from .data import CLASSES, FR, RESULTS
from .inference import NAMES
from .inspection import comparison, influence, MAX_WORDS

COLORS = ("#ffc34c", "#ff8068", "#86bdff", "#bda4ff", "#ffa3cf", "#afd96e", "#aec1c1")
FACES = (
    ('<circle cx="50" cy="50" r="46"/>', 'M26 41 Q32 26 39 41 M60 41 Q66 26 73 41',
     '<path d="M24 54 Q51 62 76 54 C68 91 32 91 24 54Z" fill="#172c30" stroke="none"/><path d="M37 75 Q50 62 63 75 Q50 84 37 75" fill="#ff9279" stroke="none"/>'),
    ('<rect x="6" y="6" width="88" height="88" rx="24"/>','M20 30 L40 40 M60 40 L80 30 M35 46 v3 M65 46 v3 M38 69 Q50 57 62 69',''),
    ('<path d="M50 3 C36 3 6 44 6 61 A44 36 0 1 0 94 61 C94 44 64 3 50 3"/>',
     'M23 49 Q31 50 39 43 M61 43 Q69 50 77 49 M37 74 Q50 60 63 74',
     '<path d="M29 55 q-9 13 0 13 q9 0 0-13" fill="white" stroke="none"/>'),
    ('<path d="M3 89V49a47 45 0 1 1 94 0v40l-16-9-15 13-16-13-16 13-15-13Z"/>',
     'M24 29 L37 23 M63 23 L76 29 M33 39v7 M67 39v7 M42 66 l5-4 6 5 6-4',''),
    ('<path d="M50 1 62 17 82 10 83 31 99 41 87 57 93 78 72 80 62 98 46 87 26 96 22 76 3 70 12 51 2 34 22 28 30 8 44 19Z"/>',
     'M34 38v5 M66 38v5','<ellipse cx="50" cy="63" rx="9" ry="12" fill="#172c30" stroke="none"/>'),
    ('<path d="M10 24 Q50 -12 90 24 Q110 67 69 93 H31 Q-10 67 10 24Z"/>',
     'M23 36h16l-8 7 M77 36H61l8 7 M33 61 Q43 55 51 61 T68 61',
     '<path d="M43 61v9q9 15 16 0v-6" fill="#fa90a8" stroke-width="3"/>'),
    ('<rect x="5" y="10" width="90" height="80" rx="40"/>','M33 36v7 M67 36v7 M37 64h26',''),
)


def face(i):
    shape, path, extra = FACES[i]
    return f"""<svg viewBox="0 0 100 100" aria-hidden="true" class="face">
    <g fill="{COLORS[i]}">{shape}</g><g fill="none" stroke="#172c30" stroke-width="5.5"
    stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/>{extra}</g></svg>"""


def header(n):
    figures = "".join(face(i) for i in (2, 0, 1, 4, 3))
    return f"""<header class="topline"><span class="wordmark"><b aria-hidden="true">
    <i></i><i></i><i></i></b>Émotions</span><span>ENSA Tétouan <em>/</em> Deep Learning</span>
    <span class="status">{n} modèles disponibles</span></header>
    <section class="mast"><div><h1>Quelle <em>émotion</em><br>exprime ce texte ?</h1>
    <p>Analysez un message en anglais et explorez les sept émotions.</p></div>
    <div class="faces" aria-hidden="true">{figures}</div></section>"""


def percent(value, digits=1):
    return f"{100*value:.{digits}f}\u00a0%".replace(".", ",")


def compare_html(text):
    try:
        comparisons = comparison(text)
    except ValueError as exc:
        return '<div class="alert">'+escape(str(exc))+'</div>'
    rows = []
    for name,(scores,note,uncertain) in comparisons.items():
        if not scores:
            rows.append(f'<tr><th>{NAMES[name]}</th><td colspan="3">{escape(note)}</td></tr>')
            continue
        first, second = sorted(scores, key=scores.get, reverse=True)[:2]
        flag = " · incertain" if uncertain else ""
        rows.append(f"""<tr><th>{NAMES[name]}</th><td>{first}{flag}</td>
        <td>{percent(scores[first])}</td><td>{second} · {percent(scores[second])}</td></tr>""")
    guide = " Récits est adapté aux situations vécues. Les autres modèles ciblent les commentaires." if "stories" in comparisons else ""
    return f"""<div class="metrics view-extra"><h3>Un message, plusieurs lectures</h3>
    <p>Chaque modèle attribue ses propres scores. Un score plus élevé ne suffit pas à départager deux modèles.{guide}</p>
    <div class="scroll" tabindex="0"><table><thead><tr><th>Modèle</th><th>Prédiction</th>
    <th>Score</th><th>Alternative</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>"""


def explain_html(text, model):
    try:
        top, initial, changes, n = influence(text, model)
    except ValueError as exc:
        return '<div class="alert">'+escape(str(exc))+'</div>'
    rows = []
    for word, pos, delta in changes[:6]:
        change = f"{100*delta:+.1f}".replace(".", ",")
        rows.append(f"""<div class="impact"><span><small>{pos:02d}</small> {escape(word)}</span>
            <i><b class="{'pos' if delta>=0 else 'neg'}" style="width:{abs(delta)*50:.2f}%"></b></i>
            <strong>{change} pts</strong></div>""")
    return f"""<div class="metrics view-extra"><h3>Influence sur le score « {top} »</h3>
    <p>{NAMES[model]} · Score initial {percent(initial)}. Chaque mot est retiré séparément.
    Un effet positif indique que son retrait fait baisser le score. La position du mot figure à gauche.</p>
    {''.join(rows)}<p>Jusqu’à six variations parmi les {min(n,MAX_WORDS)} premiers mots.
    La suppression change aussi la grammaire et le contexte. Cette mesure décrit la réaction du modèle.</p></div>"""


def report(name):
    return json.loads((RESULTS/f"{name}.json").read_text(encoding="utf8"))


def prediction_set(scores, name):
    """Restituer les seuils sur les probabilités brutes comme dans src.coverage."""
    if not scores:
        return ""
    if name == "stories":
        row = report("stories_evaluation")["prediction_sets"]
    elif (RESULTS/"coverage.json").is_file():
        row = report("coverage")["models"].get(name)
    else:
        return ""
    if not row:
        return ""
    raw = {k: scores[k] ** row["temperature"] for k in FR}
    total = sum(raw.values())
    chosen = [k for k,cut in zip(FR,row["limits"]) if raw[k] >= cut*total]
    labels = " · ".join(sorted(chosen,key=scores.get,reverse=True)) or "Aucune classe retenue"
    stats = row["test"]
    size = f"{stats['mean_size']:.2f}".replace(".",",")
    return f"""<details class="possibilities"><summary>Hypothèses à examiner ({len(chosen)})</summary>
    <strong>{labels}</strong><p>Un seuil par émotion, fixé sur la validation, donne cette liste.
    Sur le test, elle contient en moyenne {size} émotions et inclut la bonne réponse
    dans {percent(stats['coverage'])} des cas. Ce taux porte sur la liste entière.</p></details>"""


def matrix_html(name):
    if name not in NAMES or not (RESULTS/f"{name}.json").is_file():
        return ""
    cm = report(name)["confusion"]
    rows = []
    for label,line in zip(FR,cm):
        cells = []
        for n in line:
            frac = n/max(1,sum(line))
            cells.append(f'<td title="{percent(frac)}" style="background:rgba(19,132,115,{.04+.83*frac:.2f});color:{"white" if frac>.57 else "#133733"}">{n}</td>')
        rows.append(f'<tr><th>{label}</th>{"".join(cells)}</tr>')
    count, i, j = max((v,i,j) for i,line in enumerate(cm) for j,v in enumerate(line) if i!=j)
    return f"""<div class="metrics"><h3>Matrice de confusion</h3>
    <p>Chaque ligne correspond à l’annotation, chaque colonne à la prédiction. La diagonale regroupe les bonnes réponses.</p>
    <div class="scroll" tabindex="0"><table class="heat"><thead><tr><th>Réel / prédit</th>
    {''.join(f'<th>{label}</th>' for label in FR)}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    <p>Erreur la plus fréquente · Sur {sum(cm[i])} textes annotés « {FR[i]} », {count} sont classés « {FR[j]} ».</p></div>"""


@lru_cache(maxsize=7)
def recorded(name):
    if name not in NAMES:
        raise ValueError("Modèle inconnu.")
    with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as f:
        return [(max(float(row[k]) for k in CLASSES),row["prediction"]==row["reference"])
                for row in csv.DictReader(f)]


def sensitivity(name, threshold):
    if name not in NAMES or not (RESULTS/f"{name}_predictions.csv").is_file():
        return "<p>Prédictions indisponibles.</p>"
    rows = recorded(name)
    hits = [correct for confidence,correct in rows if confidence >= threshold/100]
    accuracy = percent(sum(hits)/len(hits)) if hits else "—"
    total = f"{len(hits):,} / {len(rows):,}".replace(",", " ")
    return f"""<div class="indicators"><div><small>Textes retenus</small><strong>{total}</strong></div>
    <div><small>Couverture</small><strong>{percent(len(hits)/len(rows))}</strong></div>
    <div><small>Exactitude sur la sélection</small><strong>{accuracy}</strong></div></div>"""
