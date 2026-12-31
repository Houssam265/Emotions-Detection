"""Lancement local ou dans un Space Gradio."""
import os
import json
import time
from html import escape
from pathlib import Path
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from src.data import CLASSES, FR, RESULTS
from src.inference import NAMES, available, classify, recommended
from src.journal import configure, record

from src.presentation import (COLORS, compare_html, explain_html, face, header, matrix_html,
                              percent, prediction_set, sensitivity)

SAMPLES = [
    "I can't stop smiling, we won!",
    "I'm furious that they cancelled again.",
    "I miss my friend so much.",
    "I'm terrified of what might happen.",
    "Wow, I never expected that!",
    "That smell is disgusting.",
    "The meeting starts at noon.",
    "I found a worm in my salad.",
]


def transfer_html(domain):
    rows = []
    for key, title in (("crowd", "crowd-enVENT"), ("isear", "ISEAR")):
        test = domain[key]
        before, after = test["reference"], test["stories"]
        n = f"{sum(test['support'].values()):,}".replace(",", " ")
        rows.append(f"""<tr><th>{title}</th><td>{n}</td><td>{len(after['f1'])}</td>
        <td>{percent(before['f1_macro'])}</td><td>{percent(after['f1_macro'])}</td></tr>""")
    low, high = domain["crowd"]["paired_delta_ci"]
    interval = f"{100*low:+.1f} à {100*high:+.1f}".replace(".", ",")
    return f"""<div class="metrics"><h3>Que change l’adaptation aux récits ?</h3>
    <p>F1 macro des deux profils sur les mêmes textes de chaque ligne.</p>
    <div class="scroll" tabindex="0"><table><thead><tr><th>Test</th><th>Textes</th>
    <th>Classes</th><th>Fusion mixte</th><th>Récits</th></tr></thead>
    <tbody>{''.join(rows)}</tbody></table></div>
    <p>Sur crowd-enVENT, l’intervalle à 95 % de l’écart va de {interval} points
    (2 000 tirages par auteur). ISEAR est entièrement réservé au test. Les réponses
    « Neutre » et « Surprise » y comptent comme des erreurs.</p></div>"""


def metrics_html(name):
    if name not in NAMES:
        return "<p>Modèle inconnu.</p>"
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return "<p>Mesures indisponibles pour ce modèle.</p>"
    metrics = json.loads(path.read_text(encoding="utf8"))
    enriched = name in ("robust", "fusion", "logpool")
    domain = None
    if name == "stories":
        domain = json.loads((RESULTS/"stories_evaluation.json").read_text(encoding="utf8"))
        counts = domain["combined"]
    elif enriched:
        counts = json.loads((RESULTS/"corpus.json").read_text(encoding="utf8"))["combined"]
    else:
        counts = json.loads((RESULTS/"data.json").read_text(encoding="utf8"))["train"]["counts"]
    intervals = RESULTS / "bootstrap_all.json"
    limits = {}
    if enriched and intervals.exists():
        stats = json.loads(intervals.read_text(encoding="utf8"))["models"]
        limits = stats.get(name, {}).get("by_class", {})
    column = "<th>IC à 95 % du F1</th>" if limits else ""
    rows = []
    for key, label in zip(CLASSES, FR):
        r = metrics["report"][key]
        n = f"{counts[key]:,}".replace(","," ")
        interval = ""
        if limits:
            low, high = limits[key]["f1_ci"]
            interval = f"<td>{percent(low)} – {percent(high)}</td>"
        rows.append(f"""<tr><th>{label}</th><td>{n}</td><td>{int(r['support'])}</td>
        <td>{percent(r['precision'])}</td><td>{percent(r['recall'])}</td>
        <td>{percent(r['f1-score'])}</td>{interval}</tr>""")
    origin = "GoEmotions, MELD et EmpatheticDialogues" if enriched else "GoEmotions"
    test = "4 968 commentaires GoEmotions"
    warning = "Les scores de peur et de dégoût sont moins précis, car le test contient peu d’exemples de ces classes."
    calibration = ""
    reliability = RESULTS / "reliability.json"
    quality = None
    if domain:
        origin = "GoEmotions, MELD et EmpatheticDialogues, puis adaptation sur crowd-enVENT"
        test = f"{domain['splits']['test']['n']} récits de crowd-enVENT provenant d’autres auteurs"
        warning = "Les effectifs d’entraînement cumulent les deux étapes."
        quality = domain["crowd"]["quality"]["selective"]
    elif enriched and reliability.exists():
        quality = json.loads(reliability.read_text(encoding="utf8"))[name]["after"]["selective"]
    if quality:
        if quality["n"]:
            calibration = f"""<p>Au seuil de {percent(quality['threshold'])} de confiance,
            {percent(quality['coverage'])} des textes du test sont retenus.
            Sur ces {quality['n']} textes, {percent(quality['accuracy'])} des prédictions sont correctes.
            Les scores du tableau incluent aussi les cas incertains.</p>"""
        elif quality["threshold"] > 1:
            calibration = "<p>Aucun seuil n’a satisfait le critère de fiabilité sur la calibration. Toutes les prédictions sont signalées comme incertaines.</p>"
    return f"""<div class="metrics by-class">
    <p>Entraînement sur {origin}. Test sur {test}.</p>
    <p><strong>F1 macro {percent(metrics['f1_macro'])} · Exactitude {percent(metrics['accuracy'])}</strong></p>
    <p class="scroll-help">Faites défiler le tableau vers la droite pour voir les scores.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="Scores par émotion"><table><thead><tr><th>Émotion</th><th>Entraînement</th><th>Test</th>
    <th>Précision</th><th>Rappel</th><th>F1</th>{column}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    {calibration}<p>La précision indique la part des prédictions correctes pour une émotion.
    Le rappel mesure la part des exemples retrouvés. {warning}</p>
    {"<p>Les intervalles de confiance (IC) estiment la variabilité du F1 sur 2 000 tirages avec remise des textes de test.</p>" if limits else ""}</div>
    {transfer_html(domain) if domain else ""}"""


def result_html(scores=None, note="", model=None, uncertain=False):
    order = sorted(FR, key=scores.get, reverse=True) if scores else FR
    top = order[0]
    title = top if scores else "En attente du texte"
    detail = ""
    if scores:
        if uncertain:
            detail = f'<div class="caution">Autre possibilité · {order[1]} ({percent(scores[order[1]])})</div>'
        if model in ("fusion", "logpool", "stories"):
            note = note or "Probabilités calibrées sur une partie de la validation."
        elif model == "robust":
            note = note or ("Température ajustée sur une partie de la validation, "
                            "sans amélioration de l’ECE sur le test pour ce modèle.")
        else:
            note = " ".join([note,"Scores du modèle sans calibration."]).strip()
        if model != "stories" and top in ("Peur", "Dégoût"):
            note += " Cette émotion est peu représentée dans le test."
    rows = ""
    for label in order:
        pct = 100 * scores[label] if scores else 0
        value = percent(scores[label]) if scores else "—"
        color = COLORS[FR.index(label)]
        rows += f"""<div class="row-score"><span><u style="background:{color}"></u>{label}</span><i>
        <b style="width:{pct:.3f}%;background:{color}"></b></i>
        <strong>{value}</strong></div>"""
    if scores:
        badge = face(FR.index(top))
        value = percent(scores[top])
        caption = "Estimation incertaine" if uncertain else "Émotion dominante"
    else:
        badge = '<div class="waiting" aria-hidden="true">···</div>'
        value, caption = "", "Résultat de l’analyse"
        note = "Choisissez un exemple ou saisissez un message pour obtenir ses sept scores."
    return f"""<section class="panel {'ready' if scores else 'empty'}" aria-live="polite">
    <div class="verdict">{badge}<div><div class="kicker">{caption}</div>
    <h2>{title}</h2></div><strong>{value}</strong></div>{detail}
    <div class="distribution">{rows}</div>
    <p class="hint">{escape(note)}</p>{prediction_set(scores,model)}</section>"""


def analyze(text, model):
    start = time.perf_counter()
    try:
        scores, note, uncertain = classify(text, model)
    except ValueError as error:
        record(model, text, time.perf_counter()-start)
        gr.Warning(str(error))
        return result_html(), {}
    record(model, text, time.perf_counter()-start, scores, uncertain)
    return result_html(scores, note, model, uncertain), scores


def build():
    default = recommended()
    if not default:
        raise RuntimeError("Entraînez d’abord un modèle avec python -m src.baseline")
    options = available()
    with gr.Blocks(title="Émotions · ENSA Tétouan") as demo:
        gr.HTML(header(len(options)), elem_id="intro")
        with gr.Row(equal_height=False, elem_id="workspace"):
            with gr.Column(elem_id="entry", min_width=270, scale=11):
                gr.HTML('<div class="field-title">Votre message <span>Anglais</span></div>')
                text = gr.Textbox(label="Message en anglais", lines=4, max_lines=7,
                                  show_label=False, container=False, elem_id="message",
                                  placeholder="I finally passed my exam!")
                with gr.Row(elem_id="actions"):
                    clear = gr.Button("Effacer", scale=1, min_width=76)
                    run = gr.Button("Analyser  →", variant="primary", scale=3, min_width=110,
                                    elem_id="analyze")
                model = gr.Dropdown([(NAMES[k], k) for k in options], value=default,
                                    label="Modèle", interactive=True, filterable=False, elem_id="choice")
                with gr.Row(elem_id="inspect"):
                    compare = gr.Button("Comparer les modèles", min_width=125)
                    explain = gr.Button("Influence des mots", min_width=125)
            with gr.Column(min_width=270, scale=10, elem_id="output"):
                view = gr.HTML(result_html(), elem_id="verdict")
                data = gr.JSON(visible=False)
        extra = gr.HTML("", elem_id="findings")
        gr.HTML('<div class="field-title examples-head">Phrases à essayer</div>')
        with gr.Row(elem_id="samples"):
            for sample in SAMPLES:
                example = gr.Button(sample, size="sm", scale=0, min_width=0)
                example.click(lambda phrase: phrase, inputs=example, outputs=text,
                              queue=False, api_name=False)
        with gr.Accordion("Fiabilité par émotion sur le jeu de test", open=False, elem_id="audit"):
            details = gr.HTML(metrics_html(default))
            matrix = gr.HTML(matrix_html(default))
            gr.HTML("""<div class="metrics"><h3>Explorer le seuil de confiance</h3>
            <p>Déplacez le curseur pour filtrer les prédictions de test. Ce réglage de démonstration
            ne modifie ni le modèle ni son seuil d’avertissement.</p></div>""")
            cutoff = gr.Slider(0,100,step=5,value=70,label="Score minimum retenu (%)")
            stats = gr.HTML(sensitivity(default,70))
            cutoff.change(sensitivity, [model,cutoff], stats, queue=False, api_name=False,
                          show_progress="hidden")
        gr.HTML("""<aside>ENSA Tétouan · Génie informatique <span>
        Les scores décrivent des indices dans le texte. L’ironie et le contexte peuvent changer son sens.</span></aside>""")
        run.click(analyze, [text, model], [view, data], api_name="analyser")
        text.submit(analyze, [text, model], [view, data], api_name=False)
        compare.click(compare_html, [text], extra, api_name=False)
        explain.click(explain_html, [text, model], extra, api_name=False)
        clear.click(lambda: ("", result_html(), {}, ""), outputs=[text,view,data,extra],
                    queue=False, api_name=False)
        for component in (text, model):
            component.change(lambda: (result_html(), {}, ""), outputs=[view,data,extra],
                             queue=False, api_name=False, show_progress="hidden")
        model.change(lambda m, t: (metrics_html(m), matrix_html(m), sensitivity(m,t)),
                     inputs=[model,cutoff], outputs=[details,matrix,stats],
                     queue=False, api_name=False, show_progress="hidden")
    return demo


if __name__ == "__main__":
    configure()
    css = Path(__file__).with_name("style.css").read_text(encoding="utf8")
    build().launch(css=css, theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate", font=["Segoe UI","Arial","sans-serif"], font_mono=["Consolas","monospace"]),
                   show_error=False, share=False)
