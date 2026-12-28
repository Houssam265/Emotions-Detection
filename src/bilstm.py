"""BiLSTM avec GloVe 6B, vecteurs de 50 dimensions."""
import argparse
import gzip
import hashlib
import re
import shutil
import urllib.request
from collections import Counter
import numpy as np
import torch
from torch import nn
from .data import CLASSES, DATA, MODELS, read
from .training import init, fit, predict
from .evaluate import evaluate

URL = "https://github.com/piskvorky/gensim-data/releases/download/glove-wiki-gigaword-50/glove-wiki-gigaword-50.gz"
GLOVE_SHA = "5c55f98957aa9fed8d2ac5fb1dcff57af3b23c5a3ee7af3f7945f8d49198eb24"
MAX_LEN = 40


def tokens(text, limit=MAX_LEN):
    return re.findall(r"[a-z]+|'\w+|\d+|[^\w\s]", text.lower().replace("’", "'"))[:limit]


def vocabulary(texts):
    counts = Counter(word for text in texts for word in tokens(text))
    vocab = {"<pad>": 0, "<unk>": 1}
    for word, n in counts.most_common():
        if n >= 2:
            vocab[word] = len(vocab)
    return vocab


def embeddings(vocab):
    path = DATA / "glove.gz"
    if not path.exists():
        with urllib.request.urlopen(URL, timeout=120) as response, path.open("wb") as out:
            shutil.copyfileobj(response, out)
    with path.open("rb") as raw:
        if hashlib.file_digest(raw, "sha256").hexdigest() != GLOVE_SHA:
            raise ValueError("Copie GloVe incomplète ou modifiée.")
    matrix = torch.randn(len(vocab), 50) * .12
    matrix[0].zero_()
    covered = 0
    with gzip.open(path, "rt", encoding="utf8") as file:
        next(file)
        for line in file:
            w, _, v = line.partition(" ")
            if w in vocab and vocab[w] > 1:
                matrix[vocab[w]] = torch.from_numpy(np.fromstring(v, dtype=np.float32, sep=" "))
                covered += 1
    return matrix, covered


class Words:
    def __init__(self, texts, vocab):
        rows = [[vocab.get(w, 1) for w in tokens(text)] or [1] for text in texts]
        self.data = torch.tensor([r + [0]*(MAX_LEN-len(r)) for r in rows])

    def __len__(self):
        return len(self.data)

    def take(self, ids, device):
        return (self.data[ids].to(device),)


class BiLSTM(nn.Module):
    def __init__(self, matrix, dropout):
        super().__init__()
        self.embedding = nn.Embedding.from_pretrained(matrix, freeze=False, padding_idx=0)
        self.rnn = nn.LSTM(50, 64, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(256, len(CLASSES))

    def forward(self, ids):
        mask = (ids != 0).unsqueeze(-1)
        out, _ = self.rnn(self.dropout(self.embedding(ids)))
        average = (out * mask).sum(1) / mask.sum(1).clamp_min(1)
        peak = out.masked_fill(~mask, -1e4).amax(1)
        return self.head(self.dropout(torch.cat((average, peak), dim=1)))


def load(path=None):
    state = torch.load(path or MODELS / "bilstm.pt", map_location="cpu", weights_only=True)
    model = BiLSTM(state["model"]["embedding.weight"], state["config"]["dropout"])
    model.load_state_dict(state["model"])
    return model.eval(), state["vocab"]


def setup(epochs=10, lr=.003, dropout=.3, power=.5):
    """Données, modèle et réglages dans l'ordre fixé par la graine."""
    device = init()
    x, y, _ = read("train")
    dev, valid, _ = read("dev")
    vocab = vocabulary(x)
    matrix, covered = embeddings(vocab)
    cfg = dict(lr=lr, dropout=dropout, weight_power=power, epochs=epochs, batch=128,
               patience=2, vocab_size=len(vocab), covered=covered, max_len=MAX_LEN, seed=42)
    print(device, cfg, flush=True)
    run = (BiLSTM(matrix, dropout), Words(x, vocab), Words(dev, vocab), y, valid, cfg, device)
    return run, vocab


def train(name="bilstm", **settings):
    run, vocab = setup(**settings)
    cfg, device = run[-2:]
    path = MODELS / f"{name}.pt"

    def save(net, config):
        torch.save(dict(model=net.state_dict(), vocab=vocab, config=config), path)

    history = fit(*run, name, save)
    if name == "bilstm":
        best, _ = load(path)
        proba = predict(best.to(device), Words(read("test")[0], vocab), 128, device)
        evaluate(name, proba, history, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=.003)
    parser.add_argument("--dropout", type=float, default=.3)
    parser.add_argument("--power", type=float, default=.5)
    parser.add_argument("--name", choices=["bilstm", "ablation", "ablation_lr",
                                         "ablation_dropout", "ablation_poids"], default="bilstm")
    train(**vars(parser.parse_args()))
