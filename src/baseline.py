"""La validation sélectionne la force de régularisation et la pondération."""
import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits
from .data import MODELS, read
from .evaluate import macro, evaluate


def train():
    x, y, _ = read("train")
    dev, target, _ = read("dev")
    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                          token_pattern=r"(?u)\b\w+\b|[!?]+", dtype=np.float64)
    features = vec.fit_transform(x)
    valid = vec.transform(dev)
    best, history = -1, []
    with threadpool_limits(limits=2):
        for weight in (None, "balanced"):
            for c in (1., 4., 12.):
                clf = LogisticRegression(C=c, class_weight=weight, random_state=42,
                                         max_iter=350, tol=2e-4)
                clf.fit(features, y)
                trial = dict(C=c, weight=weight, dev_f1=macro(target, clf.predict(valid)),
                             iterations=int(clf.n_iter_[0]))
                print(trial, flush=True)
                history.append(trial)
                if trial["dev_f1"] > best:
                    best, chosen = trial["dev_f1"], trial
                    model = Pipeline([("tfidf", vec), ("classifier", clf)])
    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "baseline.joblib", compress=3)
    evaluate("baseline", model.predict_proba(read("test")[0]), history,
             {**chosen, "n_features": features.shape[1], "sklearn": sklearn.__version__})


if __name__ == "__main__":
    train()
