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

COLORS = ("#db8b0c", "#da5646", "#4779c1", "#8662c7", "#d15f95", "#52843b", "#718497")
SAMPLES = [
    "I can't stop smiling, we won!",
    "I'm furious that they cancelled again.",
    "I miss my friend so much.",
    "I'm terrified of what might happen.",
    "Wow, I never expected that!",
    "That smell is disgusting.",
    "The meeting starts at noon.",
]


def percent(value):
    return f"{100*value:.1f}\u00a0%".replace(".", ",")


def metrics_html(name):
    if name not in NAMES:
        return "<p>Modèle inconnu.</p>"
    path = RESULTS / f"{name}.json"
    if not path.exists():
        return "<p>Mesures indisponibles pour ce modèle.</p>"
    metrics = json.loads(path.read_text(encoding="utf8"))
    enriched = name in ("robust", "fusion")
    if enriched:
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
    calibration = ""
    reliability = RESULTS / "reliability.json"
    if enriched and reliability.exists():
        quality = json.loads(reliability.read_text(encoding="utf8"))[name]["after"]["selective"]
        if quality["n"]:
            calibration = f"""<p>Au seuil de {percent(quality['threshold'])} de confiance,
            {percent(quality['coverage'])} des textes du test sont retenus.
            Sur ces {quality['n']} textes, {percent(quality['accuracy'])} des prédictions sont correctes.
            Les scores du tableau incluent aussi les cas incertains.</p>"""
    return f"""<div class="metrics">
    <p>Entraînement sur {origin}. Test sur 4 968 commentaires GoEmotions.</p>
    <p><strong>F1 macro {percent(metrics['f1_macro'])} · Exactitude {percent(metrics['accuracy'])}</strong></p>
    <p class="scroll-help">Faites défiler le tableau vers la droite pour voir les scores.</p>
    <div class="scroll" tabindex="0" role="region" aria-label="Scores par émotion"><table><thead><tr><th>Émotion</th><th>Entraînement</th><th>Test</th>
    <th>Précision</th><th>Rappel</th><th>F1</th>{column}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    {calibration}<p>La précision indique la part des prédictions correctes pour une émotion.
    Le rappel mesure la part des exemples retrouvés. Les scores de peur et de dégoût
    sont moins précis, car le test contient peu d’exemples de ces classes.</p>
    {"<p>Les intervalles de confiance (IC) estiment la variabilité du F1 sur 2 000 tirages avec remise des textes de test.</p>" if limits else ""}</div>"""


def result_html(scores=None, note="", model=None, uncertain=False):
    order = sorted(FR, key=scores.get, reverse=True) if scores else FR
    top = order[0]
    title = top if scores else "En attente du texte"
    detail = ""
    if scores:
        if uncertain:
            detail = f'<div class="caution">Autre possibilité · {order[1]} ({percent(scores[order[1]])})</div>'
        if model == "fusion":
            note = note or "Probabilités calibrées sur une partie de la validation."
        elif model == "robust":
            note = note or ("Température ajustée sur une partie de la validation, "
                            "sans amélioration de l’ECE sur le test pour ce modèle.")
        else:
            note = " ".join([note,"Scores du modèle sans calibration."]).strip()
        if top in ("Peur", "Dégoût"):
            note += " Cette émotion est peu représentée dans le test."
    rows = ""
    for label in order:
        pct = 100 * scores[label] if scores else 0
        value = percent(scores[label]) if scores else "—"
        rows += f"""<div class="row-score"><span>{label}</span><i>
        <b style="width:{pct:.3f}%;background:{COLORS[FR.index(label)]}"></b></i>
        <strong>{value}</strong></div>"""
    return f"""<section class="panel" aria-live="polite">
    <div class="eyebrow">{"Estimation incertaine" if detail else "Émotion dominante"}</div>
    <h2>{title}</h2>{detail}{rows}
    <p class="hint">{escape(note)}</p>
    </section>"""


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
    with gr.Blocks(title="Émotions · ENSA Tétouan") as demo:
        gr.HTML("""<header class="mast"><div class="eyebrow">ENSA Tétouan &nbsp; / &nbsp; Deep Learning</div>
        <h1>Quelle émotion exprime ce texte ?</h1>
        <p>Écrivez un court message en anglais et comparez les sept probabilités.</p></header>""")
        with gr.Row(equal_height=False):
            with gr.Column(elem_id="entry", min_width=290):
                model = gr.Dropdown([(NAMES[k], k) for k in available()], value=default,
                                    label="Modèle", interactive=True)
                text = gr.Textbox(label="Message en anglais", lines=5, max_lines=8,
                                  placeholder="I finally passed my exam!")
                with gr.Row():
                    clear = gr.Button("Effacer", scale=1, min_width=90)
                    run = gr.Button("Analyser", variant="primary", scale=2, min_width=120,
                                    elem_id="analyze")
            with gr.Column(min_width=290):
                view = gr.HTML(result_html())
                data = gr.JSON(visible=False)
        gr.HTML('<div class="eyebrow">Phrases à essayer</div>')
        with gr.Row(elem_id="samples"):
            for sample in SAMPLES:
                example = gr.Button(sample, size="sm", scale=0, min_width=0)
                example.click(lambda phrase: phrase, inputs=example, outputs=text,
                              queue=False, api_name=False)
        with gr.Accordion("Fiabilité par émotion sur le jeu de test", open=False):
            details = gr.HTML(metrics_html(default))
        gr.HTML("""<aside>Anglais uniquement · Une prédiction décrit les indices
        présents dans le texte. L’ironie et le contexte absent peuvent changer son sens.</aside>""")
        run.click(analyze, [text, model], [view, data], api_name="analyser")
        text.submit(analyze, [text, model], [view, data], api_name=False)
        clear.click(lambda: ("", result_html(), {}), outputs=[text, view, data], api_name=False)
        for component in (text, model):
            component.change(lambda: (result_html(), {}), outputs=[view, data],
                             queue=False, api_name=False)
        model.change(metrics_html, inputs=model, outputs=details, queue=False, api_name=False)
    return demo


if __name__ == "__main__":
    configure()
    css = Path(__file__).with_name("style.css").read_text(encoding="utf8")
    build().launch(css=css, theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                   show_error=False, share=False)
