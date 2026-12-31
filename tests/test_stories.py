"""Vérifier les séparations et reproduire le F1 du profil Récits."""
import csv
import json
import unittest
import numpy as np
from sklearn.metrics import confusion_matrix
from src import corpus, events
from src.data import DATA, RAW, SHA, CLASSES, FR, RESULTS, read
from src.inference import available, classify, recommended
from src.reliability import summary
from src.robust import story_mix
from src.train_stories import paired_interval, select_ratio


class StoryTests(unittest.TestCase):
    def test_mixture(self):
        base = np.eye(7)
        adapted = np.roll(base, 1, axis=1)
        np.testing.assert_array_equal(story_mix(base, adapted, 0), base)
        np.testing.assert_array_equal(story_mix(base, adapted, 1), adapted)
        with self.assertRaises(ValueError):
            story_mix(base, adapted, -0.2)
        self.assertEqual(select_ratio(np.arange(7), base, adapted)[0], 0)
        self.assertEqual(paired_interval(np.arange(7), base, base, [1,2,2,3,4,5,5], 50), [0., 0.])

    def test_out_of_domain_predictions_count_as_errors(self):
        y = np.array([CLASSES.index(c) for c in events.COMMON])
        scores = np.eye(7)[y]
        scores[0] = np.eye(7)[CLASSES.index("neutral")]
        result = summary(y, scores)
        self.assertEqual(result["accuracy"], .8)
        self.assertEqual(result["f1_macro"], .8)
        self.assertEqual(set(result["f1"]), set(events.COMMON))

    @unittest.skipUnless((RESULTS/"stories.json").exists(), "Profil Récits absent")
    def test_published_metrics(self):
        from src.presentation import sensitivity, prediction_set
        metrics = json.loads((RESULTS/"stories.json").read_text(encoding="utf8"))
        stats = json.loads((RESULTS/"stories_evaluation.json").read_text(encoding="utf8"))
        with (RESULTS/"stories_predictions.csv").open(encoding="utf8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), stats["splits"]["test"]["n"])
        self.assertEqual(len({r["id"] for r in rows}), len(rows))
        y = np.array([CLASSES.index(r["reference"]) for r in rows])
        p = np.array([[float(r[k]) for k in CLASSES] for r in rows])
        np.testing.assert_array_equal(p.argmax(1), [CLASSES.index(r["prediction"]) for r in rows])
        self.assertEqual(confusion_matrix(y, p.argmax(1)).tolist(), metrics["confusion"])
        self.assertEqual(summary(y,p), stats["crowd"]["stories"])
        self.assertEqual(metrics["f1_macro"], summary(y,p)["f1_macro"])
        self.assertIn(f"{len(rows)} / {len(rows)}", sensitivity("stories",0))
        self.assertIn("Hypothèses", prediction_set(dict(zip(FR,p[0])), "stories"))
        self.assertNotEqual(recommended(), "stories")

    @unittest.skipUnless(all((DATA/n).is_file() for n in (*events.SOURCES,*corpus.FILES))
                         and all((RAW/n).is_file() for n in SHA), "Corpus locaux requis")
    def test_disjoint_partitions_and_inference(self):
        rows, split, extra, other = events.datasets(write_report=False)
        authors, ids = set(), set()
        for part in split.values():
            group = {rows[i][2] for i in part}
            self.assertTrue(authors.isdisjoint(group))
            self.assertTrue(ids.isdisjoint(part))
            authors.update(group)
            ids.update(part)
        self.assertEqual(ids, set(range(len(rows))))
        previous = {corpus.key(t) for part in ("train","dev","test") for t in read(part)[0]}
        previous.update(corpus.key(t) for t,_ in extra)
        new = {corpus.key(r[0]) for r in rows}
        independent = {corpus.key(t) for t,_ in other}
        self.assertEqual(len(new), len(rows))
        self.assertEqual(len(independent), len(other))
        self.assertTrue(new.isdisjoint(previous))
        self.assertTrue(independent.isdisjoint(new | previous))
        if "stories" in available():
            with (RESULTS/"stories_predictions.csv").open(encoding="utf8") as f:
                saved = list(csv.DictReader(f))
            for index, row in zip(split["test"][:3], saved):
                self.assertEqual(row["id"], f"event-{index}")
                scores, note, _ = classify(rows[index][0], "stories")
                self.assertIn("crowd-enVENT", note)
                np.testing.assert_allclose([scores[k] for k in FR],
                                           [float(row[k]) for k in CLASSES], atol=2e-4)
