"""Corpus complémentaire, sans modification des partitions officielles."""
import csv
import hashlib
import random
import re
import shutil
import tarfile
import unicodedata
import urllib.request
from collections import Counter, defaultdict
from .data import CLASSES, DATA, RESULTS, read, save_json

FILES = {
    "meld_train.csv": (
        "https://raw.githubusercontent.com/declare-lab/MELD/master/data/MELD/train_sent_emo.csv",
        "d2fa2d6529cf03cac2989efec05c9b27d8fd2f4c8fc5974c7ae88aa537fa02db"),
    "empatheticdialogues.tar.gz": (
        "https://dl.fbaipublicfiles.com/parlai/empatheticdialogues/empatheticdialogues.tar.gz",
        "56f234d77b7dd1f005fd365bb17769cfe346c3c84295b69bc069c8ccb83be03d")
}
# Une description de situation par dialogue, jamais les réponses de l'interlocuteur.
CONTEXT = {
    "joyful":"joy", "grateful":"joy", "excited":"joy", "proud":"joy",
    "angry":"anger", "annoyed":"anger", "furious":"anger",
    "sad":"sadness", "devastated":"sadness", "disappointed":"sadness",
    "terrified":"fear", "afraid":"fear", "surprised":"surprise", "disgusted":"disgust",
}
# Plafonds par classe dans l’ordre de CLASSES. Le neutre est déjà très fréquent.
LIMITS = {"meld": (250, 300, 300, 300, 300, 300, 250),
          "empathetic": (550, 550, 550, 1300, 550, 650, 0)}


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download():
    DATA.mkdir(exist_ok=True)
    for name, (url, sha) in FILES.items():
        path = DATA / name
        if path.exists() and checksum(path) == sha:
            continue
        tmp = path.with_suffix(".tmp")
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        if checksum(tmp) != sha:
            raise ValueError(f"Source incomplète ou modifiée : {name}")
        tmp.replace(path)


def key(text):
    """Regroupe également les variantes de casse, d’espace et de ponctuation."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"\w+", normalized)) or normalized.strip()


def empathetic(part):
    seen = set()
    with tarfile.open(DATA / "empatheticdialogues.tar.gz") as archive:
        with archive.extractfile(f"empatheticdialogues/{part}.csv") as stream:
            header = next(stream).decode().strip().split(",")
            if header[:4] != ["conv_id", "utterance_idx", "context", "prompt"]:
                raise ValueError("Schéma EmpatheticDialogues inconnu")
            for line in stream:
                uid, _, context, prompt, _ = line.decode("utf8").split(",", 4)
                if context not in CONTEXT or uid in seen:
                    continue
                seen.add(uid)
                yield prompt.replace("_comma_", ",").strip(), CLASSES.index(CONTEXT[context])


def meld():
    with (DATA/"meld_train.csv").open(encoding="utf8", newline="") as f:
        for row in csv.DictReader(f):
            yield row["Utterance"].strip(), CLASSES.index(row["Emotion"])


def unique(rows, forbidden):
    """Retire entièrement les groupes annotés de manière contradictoire."""
    groups = defaultdict(list)
    for i, (text, label) in enumerate(rows):
        k = key(text)
        if k and k not in forbidden:
            groups[k].append((i, text, label))
    return [group[0] for group in groups.values() if len({r[2] for r in group}) == 1]


def counts(y):
    stats = Counter(y)
    return {name: stats[i] for i, name in enumerate(CLASSES)}


def prepare(*, write_report=True):
    download()
    train, labels, _ = read("train")
    dev, _, _ = read("dev")
    test, _, _ = read("test")
    # Validation et test sont exclus de l'entraînement. Seuls leurs textes sont lus, jamais leurs labels.
    forbidden = {key(t) for t in dev + test}
    keep = [i for i, _, _ in unique(zip(train, labels), forbidden)]
    forbidden.update(map(key, train))
    challenge = [(t, y) for _, t, y in unique(empathetic("test"), forbidden)]
    forbidden.update(key(t) for t, _ in challenge)
    stats = {"goemotions": counts(labels[i] for i in keep), "removed_train": len(train)-len(keep),
             "external_test": counts(y for _,y in challenge)}
    extra = []
    for source, rows in (("meld", meld()), ("empathetic", empathetic("train"))):
        candidates = unique(rows, forbidden)
        random.Random(42).shuffle(candidates)
        used = Counter()
        for _, t, y in candidates:
            if used[y] >= LIMITS[source][y] or not re.search("[a-zA-Z]", t) or len(key(t).split()) < 3:
                continue
            extra.append((t, y))
            forbidden.add(key(t))
            used[y] += 1
        stats[source] = counts(used.elements())
    stats["combined"] = counts([labels[i] for i in keep] + [y for _,y in extra])
    stats["extra"] = len(extra)
    stats["sources"] = FILES
    if write_report:
        save_json(RESULTS/"corpus.json", stats)
    print("GoEmotions", len(keep), "ajouts", len(extra), stats["combined"], flush=True)
    return keep, extra, challenge


if __name__ == "__main__":
    prepare()
