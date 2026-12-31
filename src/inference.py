"""Inférence locale, sans transfert des messages."""
import json
import unicodedata
from functools import lru_cache
from .data import CLASSES, FR, MODELS, RESULTS

NAMES = {"logpool": "Fusion · mixte", "fusion": "Fusion · BiLSTM et BERT", "robust": "BiLSTM · ensemble léger",
         "baseline": "TF-IDF + régression logistique", "bilstm": "BiLSTM + GloVe",
         "bert": "BERT-base-cased", "stories": "Récits · situations vécues"}
PROFILES = MODELS / "robust" / "config.json"
LIMIT_CHARS = 1000


def available():
    paths = {"baseline": MODELS / "baseline.joblib", "bilstm": MODELS / "bilstm.pt",
             "bert": MODELS / "bert" / "model.safetensors"}
    options = [name for name, path in paths.items() if path.is_file()]
    if PROFILES.exists():
        profiles = json.loads(PROFILES.read_text(encoding="utf8"))
        for key, cfg in profiles.items():
            if key not in NAMES or (cfg["context_ratio"] and "bert" not in options):
                continue
            kinds = ("context","words") if cfg["context_ratio"] else ("words",)
            if all((PROFILES.parent / f"{kind}_{s}.pt").is_file()
                   for kind in kinds for s in cfg["seeds"]):
                options.insert(0,key)
        if ("logpool" in options and (RESULTS / "stories.json").is_file()
                and (RESULTS / "stories_evaluation.json").is_file()
                and all((PROFILES.parent / f"stories_{s}.pt").is_file()
                        for s in profiles["logpool"]["seeds"])):
            options.insert(1, "stories")
    return options


def recommended():
    def key(name):
        path = RESULTS / f"{name}.json"
        return json.loads(path.read_text(encoding="utf8"))["config"]["dev_f1"] if path.exists() else 0.
    # Le F1 du profil Récits porte sur une validation différente.
    return max((m for m in available() if m != "stories"), key=key, default=None)


def clean(text):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Saisissez une phrase en anglais.")
    if len(text) > LIMIT_CHARS:
        raise ValueError("Le texte dépasse 1 000 caractères. Choisissez un extrait plus court.")
    text = " ".join(text.split())
    if any(unicodedata.category(c) in {"Cc", "Cs", "Cf"} and c != "\u200d" for c in text):
        raise ValueError("Le texte contient un caractère de contrôle. Vérifiez le copier-coller.")
    if not any(c.isalpha() and c.isascii() for c in text):
        raise ValueError("Ajoutez quelques mots en anglais. Les symboles seuls ne suffisent pas.")
    return text


@lru_cache(maxsize=7)
def load(name):
    if name not in available():
        raise ValueError("Poids indisponibles pour ce modèle.")
    if name == "baseline":
        import joblib
        return joblib.load(MODELS / "baseline.joblib")
    import torch
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if name in ("fusion","robust","logpool","stories"):
        from .robust import Ensemble, context_model
        if name == "stories":
            config = json.loads((RESULTS/"stories.json").read_text(encoding="utf8"))["config"]
        else:
            config = json.loads(PROFILES.read_text(encoding="utf8"))[name]
        return Ensemble(config, *(context_model() if config["context_ratio"] else ()))
    if name == "bilstm":
        from .bilstm import load as load_bilstm
        return load_bilstm()
    from transformers import AutoTokenizer, BertForSequenceClassification
    path = MODELS / "bert"
    model = BertForSequenceClassification.from_pretrained(path).eval()
    if tuple(model.config.id2label[i] for i in range(7)) != CLASSES:
        raise ValueError("Ordre des classes BERT incompatible.")
    return model, AutoTokenizer.from_pretrained(path)


def classify(text, name):
    """Renvoie les scores par émotion, un message et un indicateur d'incertitude."""
    text = clean(text)
    loaded = load(name)
    note, uncertain = "", False
    if name in ("fusion","robust","logpool","stories"):
        p, note, uncertain = loaded.classify(text)
        if name == "stories":
            note = ("Profil pour récits personnels, calibré sur crowd-enVENT. " + note).strip()
    elif name == "baseline":
        vector = loaded[0].transform([text])
        if vector.nnz == 0:
            raise ValueError("Aucun mot reconnu. Essayez une autre formulation en anglais.")
        p = loaded[1].predict_proba(vector)[0]
    else:
        import torch
        with torch.inference_mode():
            if name == "bilstm":
                from .bilstm import Words, MAX_LEN, tokens
                net, vocab = loaded
                words = Words([text], vocab).data
                if words.max().item() <= 1:
                    raise ValueError("Aucun mot reconnu. Essayez une autre formulation en anglais.")
                if len(tokens(text, limit=None)) > MAX_LEN:
                    note = f"Analyse limitée aux {MAX_LEN} premiers jetons."
                logits = net(words)
            else:
                from .bert import LIMIT
                net, tokenizer = loaded
                if len(tokenizer(text, verbose=False)["input_ids"]) > LIMIT:
                    note = f"Entrée tronquée à {LIMIT} jetons, marqueurs compris."
                inputs = tokenizer(text, truncation=True, max_length=LIMIT, return_tensors="pt")
                logits = net(**inputs).logits
            p = logits.softmax(-1)[0].tolist()
    return dict(zip(FR, map(float, p))), note, uncertain
