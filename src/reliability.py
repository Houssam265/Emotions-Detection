"""Choix de la fusion, calibration et mesures de fiabilité."""
import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score, log_loss
from .data import CLASSES
from .robust import combine, scale

RARE = [CLASSES.index("fear"), CLASSES.index("disgust")]


def validate(prob, n):
    p = np.asarray(prob, dtype=float)
    if (p.shape != (n, len(CLASSES)) or not np.isfinite(p).all()
            or np.any(p < 0) or np.any(p > 1) or not np.allclose(p.sum(1), 1, atol=1e-5)):
        raise ValueError("Probabilités invalides.")
    return p / p.sum(1, keepdims=True)


def summary(y, prob):
    p = validate(prob, len(y))
    y = np.asarray(y)
    pred = p.argmax(1)
    scores = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    active = np.unique(y)
    return dict(f1_macro=float(scores[active].mean()), accuracy=float((pred==y).mean()),
                f1_rare=float(scores[RARE].mean()),
                f1={CLASSES[i]:float(scores[i]) for i in active})


def wilson(hits, total):
    """Intervalle binomial de Wilson à 95 %, informatif même sur les petites classes."""
    if total == 0:
        return [None, None]
    z = 1.959963984540054
    p = hits / total
    mid = (p + z*z/(2*total))/(1+z*z/total)
    half = z*np.sqrt((p*(1-p) + z*z/(4*total))/total)/(1+z*z/total)
    return [max(0., float(mid-half)), min(1., float(mid+half))]


def quality(y, prob, threshold=None):
    """ECE sur dix intervalles, Brier multiclasse et perte logarithmique."""
    y = np.asarray(y)
    p = validate(prob, len(y))
    conf = p.max(1)
    correct = (p.argmax(1)==y)
    bins = np.minimum((conf*10).astype(int), 9)
    calibration, ece = [], 0.
    for i in range(10):
        mask = bins == i
        if mask.any():
            acc, confidence = float(correct[mask].mean()), float(conf[mask].mean())
            ece += abs(acc-confidence)*mask.mean()
            calibration.append(dict(bin=i, n=int(mask.sum()), accuracy=acc, confidence=confidence))
    stats = dict(ece=float(ece), bins=calibration,
                 nll=float(log_loss(y,p,labels=range(len(CLASSES)))),
                 brier=float(np.square(p-np.eye(len(CLASSES))[y]).sum(1).mean()))
    if threshold is not None:
        keep = conf >= threshold
        stats["selective"] = dict(threshold=threshold, coverage=float(keep.mean()), n=int(keep.sum()),
                                  accuracy=float(correct[keep].mean()) if keep.any() else None,
                                  interval=wilson(int(correct[keep].sum()),int(keep.sum())))
    return stats


def calibrate(y, prob):
    p = validate(prob, len(y))
    labels = range(len(CLASSES))
    result = minimize_scalar(lambda t:log_loss(y, scale(p,t),labels=labels),
                             bounds=(.5, 4), method="bounded")
    temperature = float(result.x)
    adjusted = scale(p, temperature)
    # Seuil exploratoire. La précision réellement observée est mesurée sur le test.
    threshold = 1.01
    for cut in range(50, 96, 5):
        m = adjusted.max(1) >= cut/100
        hits = int((adjusted[m].argmax(1)==np.asarray(y)[m]).sum())
        if m.sum() >= 100 and wilson(hits, int(m.sum()))[0] >= .8:
            threshold = cut/100
            break
    return temperature, threshold


def select(y, words, context):
    """Le critère combine 80 % du F1 macro et 20 % du F1 moyen peur/dégoût."""
    trials = []
    for ratio in (0., .25, .5, .75, 1.):
        stats = summary(y, combine(words, context, ratio))
        trials.append(dict(context_ratio=ratio, **stats,
                           objective=.8*stats["f1_macro"]+.2*stats["f1_rare"]))
    best = max(trials, key=lambda item:item["objective"])
    return best["context_ratio"], trials
