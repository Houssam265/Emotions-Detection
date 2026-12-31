"""Adaptation des têtes BERT à des descriptions de situations en anglais.

Exécution indépendante de l'entraînement des six configurations généralistes.
Les tests sont évalués après fixation des paramètres et des seuils.
"""
import argparse
import csv
import json
import copy
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from . import bilstm
from .bert import Encoded, Cached
from .corpus import checksum, counts
from .coverage import class_cutoffs, coverage_report
from .data import ROOT, RESULTS, CLASSES, save_json
from .events import datasets, SOURCES
from .reliability import summary, quality, calibrate
from .robust import BUNDLE, context_model, load_member, normalize, pool, scale, story_mix
from .train_robust import CombinedCache
from .training import init, predict, batches


def train_one(seed, cache, labels, splits, device):
    init(seed)
    net = load_member(BUNDLE/f"context_{seed}.pt")[0].to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0006, weight_decay=.01)
    train_ids = splits["train"]
    valid = splits["selection"]
    train = CombinedCache(cache,train_ids,None)
    dev = CombinedCache(cache,valid,None)
    y = torch.tensor(labels[train_ids],device=device)
    history, best_loss, best_epoch = [], float("inf"), 0
    for epoch in range(1, 13):
        net.train()
        loss_sum = 0.
        for ids in batches(len(train),64,shuffle=True):
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(*train.take(ids,device)), y[ids])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            optimizer.step()
            loss_sum += float(loss.detach())*len(ids)
        p = predict(net,dev,96,device)
        nll = quality(labels[valid],p)["nll"]
        history.append(dict(epoch=epoch,train_loss=loss_sum/len(y),selection_loss=nll,
                            selection_f1=summary(labels[valid],p)["f1_macro"]))
        if nll < best_loss:
            best_loss, best_epoch = nll, epoch
            best_state = copy.deepcopy(net.state_dict())
        elif epoch-best_epoch >= 3:
            break
    net.load_state_dict(best_state)
    print("Graine",seed,"époque retenue",best_epoch,history[best_epoch-1],flush=True)
    return net.eval(), dict(seed=seed,best_epoch=best_epoch,history=history)


def scores(texts, cache, base, heads, device):
    """La même sortie du bloc 11 sert aux têtes d'origine et aux têtes adaptées."""
    members = [load_member(BUNDLE/f"words_{s}.pt") for s in base["seeds"]]
    word_data = bilstm.Words([normalize(t) for t in texts],members[0][1])
    w = np.mean([predict(m.to(device),word_data,96,device) for m,_ in members],axis=0)
    c = np.mean([predict(load_member(BUNDLE/f"context_{s}.pt")[0].to(device),cache,96,device)
                 for s in base["seeds"]],axis=0)
    a = np.mean([predict(m,cache,96,device) for m in heads],axis=0)
    return pool(w,c,base), a


def select_ratio(y, raw, adapted):
    trials = []
    for weight in (0.,.25,.5,.75,1.):
        stats = summary(y,story_mix(raw,adapted,weight))
        trials.append(dict(weight=weight,**stats))
    best = max(trials,key=lambda v:v["f1_macro"])
    return best["weight"],trials


def paired_interval(y, old, new, authors, repetitions=2000):
    """IC de l'écart de F1 macro en rééchantillonnant les auteurs, pas les lignes."""
    _, groups = np.unique(authors,return_inverse=True)
    n = int(groups.max()+1)
    k = len(CLASSES)
    active = np.unique(y)
    matrices = np.zeros((n,2,k,k),dtype=np.int32)
    for i, model in enumerate((old,new)):
        np.add.at(matrices,(groups,i,y,model.argmax(1)),1)
    rng = np.random.default_rng(42)
    deltas = []
    for _ in range(repetitions):
        sample = matrices[rng.integers(n,size=n)].sum(0)
        denom = sample.sum(1)+sample.sum(2)
        f1 = 2*sample.diagonal(axis1=1,axis2=2)/np.maximum(denom,1)
        means = f1[:,active].mean(1)
        deltas.append(means[1]-means[0])
    return np.quantile(deltas,[.025,.975]).tolist()


def evaluate_pair(y, general, adapted, base, config, authors):
    old = scale(general,base["temperature"])
    raw = story_mix(general,adapted,config["story_ratio"])
    new = scale(raw,config["temperature"])
    stats = dict(support=counts(y),reference=summary(y,old),stories=summary(y,new),
                 quality=quality(y,new,config["threshold"]))
    if authors is not None:
        stats["paired_delta_ci"] = paired_interval(y,old,new,authors)
    return new, stats


def train():
    device = init()
    rows, split, _, other = datasets()
    base = json.loads((BUNDLE/"config.json").read_text(encoding="utf8"))["logpool"]
    encoder, tok = context_model()
    texts, y, authors = zip(*rows)
    y = np.asarray(y)
    cache = Cached(Encoded(list(texts),tok),encoder,"events",device)
    heads, history = zip(*(train_one(seed,cache,y,split,device) for seed in base["seeds"]))
    sel, cal, test = (split[k] for k in ("selection","calibration","test"))
    raw, adapted = scores(texts,cache,base,heads,device)
    ratio, trials = select_ratio(y[sel],raw[sel],adapted[sel])
    blended = story_mix(raw,adapted,ratio)
    temperature, cut = calibrate(y[cal],blended[cal])
    limits = class_cutoffs(y[cal],blended[cal])
    config = {**base, "story_ratio":ratio, "temperature":temperature,"threshold":cut,
              "dev_f1":summary(y[sel],blended[sel])["f1_macro"]}
    print("Réglages figés", config, flush=True)
    before = json.loads((RESULTS/"corpus.json").read_text(encoding="utf8"))["combined"]
    stats = dict(sources=SOURCES, histories=history, candidates=trials, splits={
        k:dict(counts=counts(y[ids]),n=len(ids),authors=len({authors[i] for i in ids}))
        for k,ids in split.items()})
    train_counts = stats["splits"]["train"]["counts"]
    stats["combined"] = {c:before[c]+train_counts[c] for c in CLASSES}
    prob, stats["crowd"] = evaluate_pair(y[test],raw[test],adapted[test],base,config,np.asarray(authors)[test])
    stats["prediction_sets"] = dict(limits=limits,temperature=temperature,
        test=coverage_report(y[test],blended[test],limits))
    print("Test crowd-enVENT",stats["crowd"]["stories"],flush=True)
    other_text, gold = zip(*other)
    independent = Cached(Encoded(list(other_text),tok),encoder,"isear",device)
    g,a = scores(other_text,independent,base,heads,device)
    _,stats["isear"] = evaluate_pair(np.array(gold),g,a,base,config,None)
    print("Test ISEAR",stats["isear"]["stories"],flush=True)
    pred = prob.argmax(1)
    labels = list(range(len(CLASSES)))
    metrics = dict(model="stories",config=config,
        report=classification_report(y[test],pred,labels=labels,target_names=CLASSES,
                                     output_dict=True,zero_division=0),
        confusion=confusion_matrix(y[test],pred,labels=labels).tolist(),
        accuracy=stats["crowd"]["stories"]["accuracy"],f1_macro=stats["crowd"]["stories"]["f1_macro"])
    with (RESULTS/"stories_predictions.csv").open("w",encoding="utf8",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id","reference","prediction",*CLASSES])
        for index,truth,guess,scores_row in zip(test,y[test],pred,prob):
            writer.writerow([f"event-{index}",CLASSES[truth],CLASSES[guess],*map(float,scores_row)])
    path = RESULTS/"poids_sha256.json"
    manifest = json.loads(path.read_text(encoding="utf8"))
    for seed,head in zip(base["seeds"],heads):
        target = BUNDLE/f"stories_{seed}.pt"
        torch.save(dict(kind="context",labels=list(CLASSES),model=head.cpu().state_dict()),target)
        manifest[target.relative_to(ROOT).as_posix()] = checksum(target)
    save_json(path,manifest)
    save_json(RESULTS/"stories_evaluation.json",stats)
    save_json(RESULTS/"stories.json",metrics)
    print("Évaluation et export terminés.",flush=True)


def verify():
    """Rejouer les deux tests avec les poids publiés, sans ajustement ni réécriture."""
    device = init()
    base = json.loads((BUNDLE/"config.json").read_text(encoding="utf8"))["logpool"]
    config = json.loads((RESULTS/"stories.json").read_text(encoding="utf8"))["config"]
    published = json.loads((RESULTS/"stories_evaluation.json").read_text(encoding="utf8"))
    heads = [load_member(BUNDLE/f"stories_{s}.pt")[0].to(device) for s in config["seeds"]]
    encoder, tok = context_model()
    rows, split, _, other = datasets(write_report=False)
    for key, name, samples, ids in (("crowd","events",rows,split["test"]),
                                    ("isear","isear",other,np.arange(len(other)))):
        texts = [r[0] for r in samples]
        y = np.asarray([r[1] for r in samples])[ids]
        authors = np.asarray([r[2] for r in samples])[ids] if key == "crowd" else None
        cache = Cached(Encoded(texts,tok), encoder, name, device)
        general, adapted = scores(texts,cache,base,heads,device)
        prob, stats = evaluate_pair(y,general[ids],adapted[ids],base,config,authors)
        expected = published[key]
        if stats["support"] != expected["support"]:
            raise ValueError(f"Effectifs différents sur {key}.")
        for model in ("reference","stories"):
            actual, saved = stats[model], expected[model]
            for metric in ("f1_macro","accuracy","f1_rare"):
                np.testing.assert_allclose(actual[metric], saved[metric], atol=1e-4)
            for label, value in saved["f1"].items():
                np.testing.assert_allclose(actual["f1"][label],value,atol=1e-4)
            print(f"{key} · {model} · {len(ids)} textes · F1 macro {actual['f1_macro']:.2%}",flush=True)
        if key == "crowd":
            np.testing.assert_allclose(stats["paired_delta_ci"],expected["paired_delta_ci"],atol=1e-4)
            with (RESULTS/"stories_predictions.csv").open(encoding="utf8") as f:
                saved = [[float(row[k]) for k in CLASSES] for row in csv.DictReader(f)]
            np.testing.assert_allclose(prob, saved, atol=2e-4)
    print("Scores reproduits sur les deux corpus.",flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify",action="store_true",help="Vérifier les scores sans réentraîner.")
    if parser.parse_args().verify:
        verify()
    else:
        train()
