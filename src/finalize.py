"""Figer la sélection, calibrer sur une partition dédiée et évaluer les modèles."""
import csv
import json
import time
import numpy as np
from . import bilstm
from .analysis import bootstrap
from .data import CLASSES, RESULTS, ROOT, read, save_json
from .evaluate import evaluate, reports
from .corpus import prepare, counts, checksum
from .reliability import calibrate, select, select_log_pool, summary, quality, wilson
from .robust import BUNDLE, SEEDS, combine, scale, pool, Ensemble
from .train_robust import CACHE, validation_split
from .training import init, predict


def configure():
    texts, y, _ = read("dev")
    y = np.asarray(y)
    choice, calibration = validation_split(texts, y)
    means = {}
    comparison = {}
    for kind in ("words", "context"):
        members = [np.load(CACHE / f"{kind}_{i}.npy") for i in SEEDS]
        control = np.load(CACHE / f"control_{kind}_42.npy")
        means[kind] = np.mean(members, axis=0)
        comparison[kind] = {
            "control_42":summary(y[choice], control[choice]),
            "augmented":{str(seed):summary(y[choice],p[choice]) for seed,p in zip(SEEDS,members)},
            "ensemble":summary(y[choice],means[kind][choice])}
    w, c = means["words"], means["context"]
    ratio, trials = select(y[choice], w[choice], c[choice])
    config = {}
    for name, r in (("robust",0.), ("fusion",ratio)):
        if name=="fusion" and r==0:
            continue
        p = combine(w, c, r)
        temperature, cutoff = calibrate(y[calibration], p[calibration])
        config[name] = dict(seeds=list(SEEDS), context_ratio=r, temperature=temperature,
                            threshold=cutoff, dev_f1=summary(y,p)["f1_macro"])
    frequencies = json.loads((RESULTS/"corpus.json").read_text(encoding="utf8"))["goemotions"]
    params, grid = select_log_pool(y[choice], w[choice], c[choice], [frequencies[k] for k in CLASSES])
    p = pool(w, c, params)
    temperature, cutoff = calibrate(y[calibration], p[calibration])
    config["logpool"] = dict(seeds=list(SEEDS), **params, temperature=temperature,
                             threshold=cutoff, dev_f1=summary(y,p)["f1_macro"])
    save_json(RESULTS/"logpool_selection.json", dict(candidates=grid, chosen=params))
    save_json(RESULTS/"selection.json", dict(selection=counts(y[choice]), calibration=counts(y[calibration]),
              comparisons=comparison, candidates=trials, models=config))
    print("Réglages retenus sur validation",config,flush=True)
    return config


def batch_predict(model, texts):
    # Réduire le remplissage en groupant les longueurs proches, puis restaurer l'ordre.
    order = np.argsort([len(t) for t in texts],kind="stable")
    w, c = [], []
    start = time.monotonic()
    for i in range(0, len(order), 48):
        words, context = model.branches([texts[j] for j in order[i:i+48]])
        w.append(words)
        if context is not None:
            c.append(context)
        if i%960==0:
            print("Inférence",i,"/",len(order),round(time.monotonic()-start,1),"s",flush=True)
    restore = np.argsort(order)
    return np.concatenate(w)[restore], np.concatenate(c)[restore] if c else None


def read_predictions(name):
    with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as f:
        return np.array([[float(row[k]) for k in CLASSES] for row in csv.DictReader(f)])


def assess(y, p, cfg):
    adjusted = scale(p,cfg["temperature"])
    before, after = quality(y,p), quality(y,adjusted,cfg["threshold"])
    observed = {}
    for j, name in enumerate(CLASSES):
        pred = adjusted.argmax(1)==j
        n = int(pred.sum())
        hits = int((pred & (np.asarray(y)==j)).sum())
        observed[name] = dict(n=n,correct=hits,precision_ci=wilson(hits,n),
                              recall_ci=wilson(hits,int((np.asarray(y)==j).sum())))
    return adjusted, dict(before=before, after=after, by_class=observed)


def finalize():
    init()
    configs = configure()
    from .robust import context_model
    encoder, tokenizer = context_model()
    model = Ensemble(configs["logpool"],encoder,tokenizer)
    texts, y, _ = read("test")
    _, _, challenge = prepare()
    other, gold = map(list,zip(*challenge))
    words, context = batch_predict(model, texts+other)
    metrics = {}
    old = reports()
    reliability = {name:quality(y,read_predictions(name)) for name in old}
    standard, vocab = bilstm.load()
    reference = predict(standard, bilstm.Words(other,vocab),128,"cpu")
    outside = dict(support=counts(gold), bilstm=summary(gold, reference))
    for name,cfg in configs.items():
        raw = pool(words,context,cfg)
        prob, reliability[name] = assess(y,raw[:len(y)],cfg)
        metrics[name] = evaluate(name, prob, [{"dev_f1":cfg["dev_f1"]}], cfg)
        outside[name] = summary(gold,scale(raw[len(y):],cfg["temperature"]))
    save_json(RESULTS/"reliability.json",reliability)
    save_json(RESULTS/"external_test.json",outside)
    from .coverage import audit
    audit()
    runs = {**old,**metrics}
    bootstrap(runs)
    with (RESULTS/"comparison_all.csv").open("w",encoding="utf8",newline="") as file:
        writer=csv.writer(file)
        writer.writerow(["model","dev_macro","test_macro","accuracy","fear_f1","disgust_f1","ece","nll","brier"])
        for name, run in runs.items():
            q = reliability[name]
            q = q.get("after",q)
            writer.writerow([name,run["config"]["dev_f1"],run["f1_macro"],run["accuracy"],
                run["report"]["fear"]["f1-score"],run["report"]["disgust"]["f1-score"],
                q["ece"],q["nll"],q["brier"]])
    # Même représentation sur chaque plateforme pour la vérification de l'empreinte.
    (BUNDLE/"config.json").write_text(json.dumps(configs, indent=2) + "\n",
                                      encoding="utf8", newline="\n")
    hashes = RESULTS/"poids_sha256.json"
    manifest = json.loads(hashes.read_text(encoding="utf8")) if hashes.exists() else {}
    for path in sorted(BUNDLE.iterdir()):
        if path.is_file() and path.suffix in (".pt", ".json"):
            manifest[path.relative_to(ROOT).as_posix()] = checksum(path)
    save_json(hashes,manifest)
    print("Évaluation terminée.",flush=True)


if __name__=="__main__":
    finalize()
