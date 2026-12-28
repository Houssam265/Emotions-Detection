"""Rejoue les entraînements publiés pour mesurer perte et F1 à chaque époque.

Les poids et les résultats publiés ne sont pas modifiés. Les mesures vont dans results/curves/.
"""
import argparse
import json
from .data import RESULTS, save_json


def compare(name, history, key):
    """Écart maximal avec l'historique publié, sur la perte et sur le F1."""
    path = RESULTS / (f"{name}.json" if key == "dev_f1" else f"robust/{name}.json")
    published = json.loads(path.read_text(encoding="utf8"))["history"]
    gap = max(abs(a[k]-b[k]) for a, b in zip(history, published) for k in ("loss", key))
    print(name, "époques", len(history), "/", len(published), "écart maximal", round(gap, 6), flush=True)


def replay(name):
    if name in ("words", "context"):
        from .robust import SEEDS
        from .train_robust import train
        train(name, replay=True)
        for seed in SEEDS:
            path = RESULTS / "curves" / f"{name}_{seed}.json"
            compare(path.stem, json.loads(path.read_text(encoding="utf8"))["history"], "selection_f1")
        return
    from .training import fit
    if name == "bilstm":
        from .bilstm import setup
    else:
        from .bert import setup
    run = setup()[0]
    history = fit(*run, name)
    save_json(RESULTS / "curves" / f"{name}.json", dict(config=run[-2], history=history))
    compare(name, history, "dev_f1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("models", nargs="+", choices=["bilstm", "bert", "words", "context"])
    for model in parser.parse_args().models:
        replay(model)
