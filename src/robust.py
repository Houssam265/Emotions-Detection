"""Modèles complémentaires et opérations identiques en apprentissage et inférence."""
import json
import re
import numpy as np
import torch
from torch import nn
from .bilstm import BiLSTM, Words, tokens, MAX_LEN
from .data import CLASSES, MODELS, RESULTS

SEEDS = (42, 137, 2026)
BUNDLE = MODELS / "robust"
# Les émoticônes restent un seul symbole, sans imposer de classe à la phrase.
SMILES = re.compile(r"[:=;]-?[)D]+")
FROWNS = re.compile(r"[:=]-?[(]+")


def normalize(text):
    return FROWNS.sub(" ☹ ", SMILES.sub(" ☺ ", text.replace("’", "'")))


class ContextHead(nn.Module):
    """Projette chaque jeton de BERT puis combine maximum, moyenne et attention."""
    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Dropout(.2),
                                     nn.Linear(768, 128), nn.GELU())
        self.attention = nn.Linear(128, 1)
        self.head = nn.Sequential(nn.Dropout(.35), nn.Linear(128*3, len(CLASSES)))

    def forward(self, x, mask):
        z = self.project(x)
        valid = mask.bool().unsqueeze(-1)
        weights = self.attention(z).masked_fill(~valid, -1e4).softmax(1)
        mean = (z * valid).sum(1) / valid.sum(1).clamp_min(1)
        peak = z.masked_fill(~valid, -1e4).amax(1)
        return self.head(torch.cat((mean, peak, (z * weights).sum(1)), dim=-1))


def load_member(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(state["labels"]) != CLASSES:
        raise ValueError("L'ordre des émotions ne correspond pas au modèle.")
    model = (BiLSTM(state["model"]["embedding.weight"], .30)
             if state["kind"] == "words" else ContextHead())
    model.load_state_dict(state["model"])
    return model.eval(), state.get("vocab")


def scale(prob, temperature):
    """Calibration scalaire conservant l'ordre des classes."""
    x = np.log(np.clip(np.asarray(prob, dtype=np.float64), 1e-12, 1.)) / temperature
    ex = np.exp(x - x.max(axis=-1, keepdims=True))
    return ex / ex.sum(axis=-1, keepdims=True)


def combine(words, context, ratio):
    return words if ratio == 0 else (1-ratio)*words + ratio*context


def pool(words, context, config):
    """Interpolation géométrique entre moyenne arithmétique et produit pondéré."""
    ratio = config["context_ratio"]
    arithmetic = combine(words, context, ratio)
    alpha = config.get("log_weight", 0.)
    if not alpha:
        return arithmetic
    def log(p):
        return np.log(np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1.))
    geometric = (1-ratio)*log(words) + ratio*log(context)
    logits = (1-alpha)*log(arithmetic) + alpha*geometric + np.asarray(config["offset"])
    values = np.exp(logits-logits.max(axis=-1, keepdims=True))
    return values / values.sum(axis=-1, keepdims=True)


def context_model():
    """Les onze premiers blocs doivent provenir de la révision d'origine."""
    from .bert import REVISION, pretrained
    from .inference import load
    report = RESULTS / "bert.json"
    cfg = json.loads(report.read_text(encoding="utf8"))["config"] if report.exists() else {}
    if (cfg.get("mode") == "last" and cfg.get("revision") == REVISION
            and (MODELS / "bert/model.safetensors").exists()):
        model, tokenizer = load("bert")
    else:
        model, tokenizer = pretrained(.2)
    return model.eval(), tokenizer


class Ensemble:
    """Fusion des probabilités avant calibration, pour une phrase ou un lot."""
    def __init__(self, config, encoder=None, tokenizer=None):
        self.config = config
        self.words = [load_member(BUNDLE/f"words_{seed}.pt") for seed in config["seeds"]]
        self.lexicon = self.words[0][1]
        if any(vocab != self.lexicon for _,vocab in self.words):
            raise ValueError("Les vocabulaires des modèles divergent.")
        self.context = []
        if config["context_ratio"]:
            if encoder is None or tokenizer is None:
                raise ValueError("Restaurer BERT avec python -m src.restore_bert.")
            self.context = [load_member(BUNDLE/f"context_{seed}.pt")[0] for seed in config["seeds"]]
            self.encoder = encoder.bert
            self.tokenizer = tokenizer

    @torch.inference_mode()
    def branches(self, texts):
        ids = Words([normalize(t) for t in texts], self.lexicon).data
        words = torch.stack([m(ids).softmax(-1) for m,_ in self.words]).mean(0).numpy()
        context = None
        if self.context:
            from .bert import LIMIT
            encoded = self.tokenizer(texts, padding=True, truncation=True, max_length=LIMIT,
                                     return_tensors="pt")
            # Même précision que le cache. Les blocs déjà ajustés ne sont pas utilisés.
            h = self.encoder(**encoded, output_hidden_states=True).hidden_states[11].half().float()
            mask = encoded.attention_mask
            context = torch.stack([m(h, mask).softmax(-1) for m in self.context]).mean(0).numpy()
        return words, context

    def classify(self, text):
        """Renvoie les probabilités, un message et un indicateur d'incertitude."""
        seq = tokens(normalize(text), limit=None)
        notes = []
        if len(seq) > MAX_LEN:
            notes.append(f"Le BiLSTM lit les {MAX_LEN} premiers jetons.")
        known = sum(w in self.lexicon for w in seq[:MAX_LEN] if w.isalpha())
        if self.context:
            from .bert import LIMIT
            if len(self.tokenizer(text, verbose=False)["input_ids"]) > LIMIT:
                notes.append(f"BERT lit au maximum {LIMIT} jetons, marqueurs compris.")
        if not known:
            if not self.context:
                raise ValueError("Aucun mot reconnu. Essayez une phrase en anglais.")
            notes.append("Aucun mot connu du BiLSTM. Interprétation incertaine.")
        words, context = self.branches([text])
        p = scale(pool(words, context, self.config), self.config["temperature"])[0]
        uncertain = not known or bool(p.max() < self.config["threshold"])
        if uncertain and known:
            notes.append("Prédiction incertaine. Ajoutez du contexte si possible.")
        return p, " ".join(notes), uncertain
