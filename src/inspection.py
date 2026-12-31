"""Diagnostics locaux. Les variantes de texte ne sont jamais écrites sur disque."""
import re
from .data import FR
from .inference import available, classify, clean, load

WORD = re.compile(r"[a-zA-Z]+(?:['’][a-zA-Z]+)*")
MAX_WORDS = 12


def comparison(text):
    text = clean(text)
    rows = {}
    for name in available():
        try:
            rows[name] = classify(text, name)
        except ValueError as exc:
            rows[name] = (None, str(exc), True)
    return rows


def influence(text, name):
    """Variation signée du score initial après suppression d'une occurrence."""
    text = clean(text)
    original, _, _ = classify(text, name)
    label = max(original, key=original.get)
    words = list(WORD.finditer(text))
    if len(words) < 2:
        raise ValueError("Il faut au moins deux mots pour étudier leur influence.")
    selected = words[:MAX_WORDS]
    variants = [" ".join((text[:m.start()] + text[m.end():]).split()) for m in selected]
    if name in ("logpool", "fusion", "robust"):
        from .robust import scale, pool
        model = load(name)
        words_p, context = model.branches(variants)
        scores = scale(pool(words_p, context, model.config), model.config["temperature"])
        after = scores[:, FR.index(label)]
    else:
        after = []
        for variant in variants:
            try:
                after.append(classify(variant, name)[0][label])
            except ValueError:
                after.append(None)
    changes = [(m.group(), i+1, original[label]-float(score))
               for i,(m,score) in enumerate(zip(selected,after)) if score is not None]
    return label, original[label], sorted(changes, key=lambda row:-abs(row[2])), len(words)
