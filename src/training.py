"""Entraînement commun aux modèles PyTorch."""
import random
import time
import numpy as np
import torch
from torch import nn
from .data import CLASSES, MODELS, RESULTS, save_json
from .evaluate import macro


def init(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    MODELS.mkdir(exist_ok=True)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def batches(size, batch, shuffle=False):
    indices = torch.randperm(size) if shuffle else torch.arange(size)
    return indices.split(batch)


@torch.no_grad()
def predict(model, inputs, batch, device):
    model.eval()
    return torch.cat([model(*inputs.take(ids, device)).softmax(-1).cpu()
                      for ids in batches(len(inputs), batch)]).numpy()


def fit(model, train, dev, y, valid, cfg, device, name, save):
    """Sélection sur le F1 macro de validation. Le test est inaccessible ici."""
    model.to(device)
    target = torch.tensor(y)
    counts = torch.bincount(target, minlength=len(CLASSES)).float()
    weights = (counts.mean() / counts).pow(cfg["weight_power"])
    criterion = nn.CrossEntropyLoss(weight=weights.to(device))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=cfg["lr"], weight_decay=0.01)
    history, best, wait = [], -1., 0
    for epoch in range(1, cfg["epochs"] + 1):
        start = time.monotonic()
        model.train()
        total = 0.
        for ids in batches(len(y), cfg["batch"], True):
            optimizer.zero_grad(set_to_none=True)
            logits = model(*train.take(ids, device))
            loss = criterion(logits, target[ids].to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.item() * len(ids)
        prob = predict(model, dev, cfg["batch"], device)
        score = macro(valid, prob.argmax(1))
        row = dict(epoch=epoch, loss=total/len(y), dev_f1=score,
                   seconds=round(time.monotonic()-start, 1))
        print(name, row, flush=True)
        history.append(row)
        if score > best:
            best, wait = score, 0
            cfg.update(best_epoch=epoch, dev_f1=best)
            save(model, cfg)
        else:
            wait += 1
        save_json(RESULTS / f"{name}_validation.json", dict(config=cfg, history=history))
        if wait >= cfg["patience"]:
            break
    return history
