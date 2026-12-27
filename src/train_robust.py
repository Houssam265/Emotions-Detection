"""Comparaisons contrôlées sur la validation. Le test est évalué séparément."""
import argparse
import time
import numpy as np
import torch
from torch import nn
from sklearn.model_selection import StratifiedGroupKFold
from . import bilstm
from .corpus import prepare, key
from .data import CLASSES, DATA, RESULTS, read, save_json
from .robust import SEEDS, BUNDLE, ContextHead, normalize
from .training import init, batches, measure, predict

CACHE = DATA / "robust"


def validation_split(texts, labels):
    """Un tiers de la validation est réservé à la calibration après sélection."""
    folds = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=187)
    return next(folds.split(texts, labels, groups=[key(t) for t in texts]))


class CombinedCache:
    """Réutilise les représentations BERT de chaque source sans refaire l'encodage."""
    def __init__(self, base, keep, additional):
        self.entries = [(base, i) for i in keep]
        if additional is not None:
            self.entries.extend((additional, i) for i in range(len(additional)))

    def __len__(self):
        return len(self.entries)

    def take(self, ids, device):
        rows = []
        for i in ids.tolist():
            cache, j = self.entries[i]
            a, b = cache.offsets[j:j+2]
            rows.append(cache.matrix[a:b])
        lengths = torch.tensor([len(x) for x in rows])
        width = int(lengths.max())
        x = np.zeros((len(rows), width, 768), np.float32)
        for i, row in enumerate(rows):
            x[i, :len(row)] = row
        mask = torch.arange(width)[None,:] < lengths[:,None]
        return torch.from_numpy(x).to(device), mask.to(device)


def contextual_data(train, dev, extra, device):
    from .bert import Encoded, Cached
    from .robust import context_model
    base, tok = context_model()
    return tuple(Cached(Encoded(x, tok), base, name, device)
                 for x, name in ((train,"train"), (dev,"dev"), (extra,"extra")))


def fit_one(kind, seed, augmented, train, labels, primary_size, dev, target,
            selection, vocab=None, matrix=None, replay=False):
    device = init(seed)
    name = f"{kind}_{seed}" if augmented else f"control_{kind}_{seed}"
    model = (bilstm.BiLSTM(matrix.clone(), .30) if kind == "words" else ContextHead()).to(device)
    lr = .003 if kind == "words" else .0015
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    y = torch.tensor(labels, device=device)
    counts = torch.bincount(y[:primary_size], minlength=7).float()
    weight = (counts.mean()/counts).pow(.32)
    criterion = nn.CrossEntropyLoss(weight=weight, reduction="none")
    history, best, stale = [], -1., 0
    for epoch in range(1, 9):
        start = time.monotonic()
        model.train()
        total = 0.
        # Réduire progressivement l'influence des autres domaines.
        aux_weight = .50 if epoch <= 2 else .20
        for ids in batches(len(y), 128, shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*train.take(ids, device))
            source = torch.where(ids.to(device) < primary_size, 1., aux_weight)
            loss = (criterion(logits, y[ids]) * source).mean()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += float(loss.detach())*len(ids)
        prob = predict(model, dev, 128, device)
        dev_loss, score = measure(prob[selection], np.asarray(target)[selection], weight.cpu())
        train_loss, train_f1 = measure(predict(model, train, 128, device), labels, weight.cpu())
        row = dict(epoch=epoch, loss=total/len(y), train_loss=train_loss, dev_loss=dev_loss,
                   train_f1=train_f1, selection_f1=score,
                   seconds=round(time.monotonic()-start,1))
        history.append(row)
        print(name, row, flush=True)
        if score > best:
            best, stale, best_epoch = score, 0, epoch
            if not replay:
                state = dict(kind=kind, model=model.state_dict(), labels=list(CLASSES), vocab=vocab)
                path = (BUNDLE if augmented else CACHE) / f"{name}.pt"
                tmp = path.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(path)
                np.save(CACHE / f"{name}.npy", prob)
        else:
            stale += 1
        if stale == 2:
            break
    save_json(RESULTS/("curves" if replay else "robust")/f"{name}.json",
              dict(seed=seed, augmented=augmented, lr=lr, best_epoch=best_epoch,
                   selection_f1=best, history=history))


def train(kind, replay=False):
    """Avec replay, rejoue les trois graines publiées sans remplacer poids ni résultats."""
    device = init()
    BUNDLE.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    keep, extra, _ = prepare()
    texts, labels, _ = read("train")
    dev, target, _ = read("dev")
    selection, _ = validation_split(dev, target)
    x_extra, y_extra = map(list, zip(*extra))
    if kind == "context":
        base, valid, other = contextual_data(texts, dev, x_extra, device)
    for augmented in ((True,) if replay else (True, False)):
        y = [labels[i] for i in keep] + (y_extra if augmented else [])
        matrix, vocab = None, None
        if kind == "words":
            x = [normalize(texts[i]) for i in keep]
            if augmented:
                x.extend(map(normalize, x_extra))
            vocab = bilstm.vocabulary(x)
            init(42)
            matrix, _ = bilstm.embeddings(vocab)
            samples = bilstm.Words(x, vocab)
            valid = bilstm.Words(list(map(normalize, dev)), vocab)
        else:
            samples = CombinedCache(base, keep, other if augmented else None)
        for seed in (SEEDS if augmented else SEEDS[:1]):
            fit_one(kind, seed, augmented, samples, y, len(keep), valid, target, selection,
                    vocab, matrix, replay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=["words", "context"])
    train(parser.parse_args().kind)
