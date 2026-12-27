"""BERT-base-cased. Mode complet ou ajustement du dernier bloc sur CPU."""
import argparse
import hashlib
import time
import numpy as np
import torch
from torch import nn
from transformers import AutoTokenizer, BertForSequenceClassification
from .data import DATA, MODELS, CLASSES, read
from .training import init, fit, predict
from .evaluate import evaluate

SOURCE = "google-bert/bert-base-cased"
REVISION = "cd5ef92a9fb2f889e972770a36d4ed042daf221e"
LIMIT = 48
LOCAL = DATA / "bert-base-cased"


def pretrained(dropout):
    kwargs = {"revision": REVISION}
    if (LOCAL / "model.safetensors").exists():
        with (LOCAL / "model.safetensors").open("rb") as file:
            digest = hashlib.file_digest(file, "sha256").hexdigest()
        if digest != "1d8bdcee6021e2c25f0325e84889b61c2eb26b843eef5659c247af138d64f050":
            raise RuntimeError("Fichier BERT local incomplet ou corrompu.")
        source = str(LOCAL)
    else:
        source = SOURCE
    tokenizer = AutoTokenizer.from_pretrained(source, **kwargs)
    model = BertForSequenceClassification.from_pretrained(
        source, **kwargs, num_labels=len(CLASSES), classifier_dropout=dropout,
        id2label=dict(enumerate(CLASSES)), label2id={k: i for i, k in enumerate(CLASSES)},
        use_safetensors=True)
    return model, tokenizer


class Encoded:
    def __init__(self, texts, tokenizer):
        encoded = tokenizer(texts, truncation=True, max_length=LIMIT,
                            padding="max_length", return_tensors="pt")
        self.ids = encoded.input_ids
        self.mask = encoded.attention_mask

    def __len__(self):
        return len(self.ids)

    def take(self, ids, device):
        length = int(self.mask[ids].sum(1).max())
        return self.ids[ids, :length].to(device), self.mask[ids, :length].to(device)


class Full(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.net = model

    def forward(self, ids, mask):
        return self.net(input_ids=ids, attention_mask=mask).logits


class Cached:
    """Les onze premiers blocs restent figés. Stockage sur disque par longueur."""
    @torch.no_grad()
    def __init__(self, encoded, model, split, device):
        self.mask = encoded.mask
        lengths = self.mask.sum(1).numpy()
        self.offsets = np.r_[0, lengths.cumsum()]
        signature = hashlib.sha256(REVISION.encode())
        signature.update(encoded.ids.numpy().tobytes())
        path = DATA / f"bert11_{split}_{LIMIT}_{signature.hexdigest()[:12]}.npy"
        shape = (int(self.offsets[-1]), int(model.config.hidden_size))
        if not path.exists():
            tmp = path.with_suffix(".tmp")
            matrix = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16, shape=shape)
            encoder = model.bert.eval().to(device)
            # Retirer le dernier bloc uniquement pendant le calcul des représentations.
            block = encoder.encoder.layer.pop(-1)
            start = time.monotonic()
            try:
                for step, ids in enumerate(torch.argsort(self.mask.sum(1)).split(48)):
                    x, mask = encoded.take(ids, device)
                    hidden = encoder(input_ids=x, attention_mask=mask).last_hidden_state.cpu().numpy()
                    for i, h in zip(ids.tolist(), hidden):
                        matrix[self.offsets[i]:self.offsets[i+1]] = h[:lengths[i]]
                    if step % 40 == 0:
                        print(split, step*48, "/", len(encoded),
                              round(time.monotonic()-start, 1), "s", flush=True)
            finally:
                encoder.encoder.layer.append(block)
            matrix.flush()
            del matrix
            tmp.replace(path)
        self.matrix = np.load(path, mmap_mode="r")
        if self.matrix.shape != shape:
            raise ValueError(f"Cache incompatible, supprimer {path} et recommencer.")

    def __len__(self):
        return len(self.mask)

    def take(self, ids, device):
        mask = self.mask[ids]
        width = int(mask.sum(1).max())
        x = np.zeros((len(ids), width, self.matrix.shape[1]), dtype=np.float32)
        for row, i in enumerate(ids.tolist()):
            a, b = self.offsets[i:i+2]
            x[row, :b-a] = self.matrix[a:b]
        return torch.from_numpy(x).to(device), mask[:, :width].to(device)


class LastBlock(nn.Module):
    """Seul [CLS] est classé. Les autres sorties du dernier bloc sont inutiles."""
    def __init__(self, model):
        super().__init__()
        self.block = model.bert.encoder.layer[-1]
        self.pooler = model.bert.pooler
        self.dropout = model.dropout
        self.classifier = model.classifier

    def forward(self, x, mask):
        block = self.block
        attn = block.attention.self
        cls = x[:, :1]
        batch, _, dim = x.shape

        def heads(t):
            return t.view(batch, -1, attn.num_attention_heads, attn.attention_head_size).transpose(1, 2)

        context = nn.functional.scaled_dot_product_attention(
            heads(attn.query(cls)), heads(attn.key(x)), heads(attn.value(x)),
            attn_mask=mask[:, None, None, :].bool(),
            dropout_p=attn.dropout.p if self.training else 0.)
        z = block.attention.output(context.transpose(1, 2).reshape(batch, 1, dim), cls)
        hidden = block.output(block.intermediate(z), z)
        return self.classifier(self.dropout(self.pooler(hidden)))


def setup(mode="last", epochs=None, lr=None, dropout=.2, power=.5, batch=None):
    """Données, modèle et réglages dans l'ordre fixé par la graine."""
    device = init()
    last = mode == "last"
    cfg = dict(mode=mode, seed=42, max_len=LIMIT, lr=lr or (8e-5 if last else 2e-5),
               epochs=epochs or (5 if last else 3), batch=batch or (128 if last else 16),
               patience=2, dropout=dropout, weight_power=power, revision=REVISION)
    print(device, cfg, flush=True)
    model, tokenizer = pretrained(dropout)
    x, y, _ = read("train")
    dev, valid, _ = read("dev")

    def encode(texts, split):
        data = Encoded(texts, tokenizer)
        return Cached(data, model, split, device) if last else data

    train_data, dev_data = encode(x, "train"), encode(dev, "dev")
    net = LastBlock(model) if last else Full(model)
    cfg["trainable"] = sum(p.numel() for p in net.parameters())
    return (net, train_data, dev_data, y, valid, cfg, device), model, tokenizer


def train(**settings):
    run, model, tokenizer = setup(**settings)
    cfg, device = run[-2:]
    out = MODELS / "bert"
    tokenizer.save_pretrained(out)

    def save(net, config):
        model.save_pretrained(out, safe_serialization=True)

    history = fit(*run, "bert", save)
    model = BertForSequenceClassification.from_pretrained(out).to(device)
    # Le test suit exactement le chemin d’inférence de Gradio, sans cache float16.
    test = Encoded(read("test")[0], tokenizer)
    order = torch.argsort(test.mask.sum(1))
    test.ids = test.ids[order]
    test.mask = test.mask[order]
    probs = predict(Full(model), test, min(cfg["batch"], 48), device)
    probs = probs[torch.argsort(order).numpy()]
    evaluate("bert", probs, history, cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["full", "last"], default="last")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--dropout", type=float, default=.2)
    parser.add_argument("--power", type=float, default=.5)
    parser.add_argument("--batch", type=int)
    train(**vars(parser.parse_args()))
