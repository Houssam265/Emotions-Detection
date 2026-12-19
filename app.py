"""Lancement local ou dans un Space Gradio."""
import os
from pathlib import Path
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
import gradio as gr
from src.data import FR
from src.inference import NAMES, available, classify, recommended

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


def result_html(scores=None, note=""):
    order = sorted(FR, key=scores.get, reverse=True) if scores else FR
    top = order[0]
    title = top if scores else "En attente du texte"
    rows = ""
    for label in order:
        pct = 100 * scores[label] if scores else 0
        value = f"{pct:.1f} %".replace(".", ",") if scores else "—"
        rows += f"""<div class="row-score"><span>{label}</span><i>
        <b style="width:{pct:.3f}%;background:{COLORS[FR.index(label)]}"></b></i>
        <strong>{value}</strong></div>"""
    return f"""<section class="panel" aria-live="polite">
    <div class="eyebrow">Émotion dominante</div>
    <h2>{title}</h2>{rows}
    <p class="hint">{note or 'Probabilités du modèle, sans calibration supplémentaire.'}</p>
    </section>"""


def analyze(text, model):
    try:
        scores, note = classify(text, model)
    except ValueError as error:
        gr.Warning(str(error))
        return result_html(), {}
    return result_html(scores, note), scores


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
        gr.Examples(examples=SAMPLES, inputs=text, label="Phrases à essayer",
                    examples_per_page=7)
        gr.HTML("""<aside>GoEmotions · Anglais uniquement · Une prédiction décrit les indices
        présents dans le texte. L’ironie et le contexte absent peuvent changer son sens.</aside>""")
        run.click(analyze, [text, model], [view, data], api_name="analyser")
        text.submit(analyze, [text, model], [view, data], api_name=False)
        clear.click(lambda: ("", result_html(), {}), outputs=[text, view, data], api_name=False)
        for component in (text, model):
            component.change(lambda: (result_html(), {}), outputs=[view, data],
                             queue=False, api_name=False)
    return demo


if __name__ == "__main__":
    css = Path(__file__).with_name("style.css").read_text(encoding="utf8")
    build().launch(css=css, theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"),
                   show_error=False, share=False)
