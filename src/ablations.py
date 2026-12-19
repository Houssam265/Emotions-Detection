"""Expériences secondaires. Seule la validation est consultée."""
from .bilstm import train


if __name__ == "__main__":
    train(name="ablation_poids", power=0.)
    train(name="ablation_lr", lr=.002)
    train(name="ablation_dropout", dropout=.15)
    train(name="ablation", epochs=5, power=0., lr=.002, dropout=.15)
