"""Tests de séparation, de calibration et de cohérence des mesures."""
import csv
import json
import unittest
from unittest.mock import patch

import numpy as np
import torch
from src import corpus
from src.data import CLASSES, DATA, RESULTS, read
from src.reliability import validate, wilson, summary, quality, calibrate, select
from src.robust import BUNDLE, ContextHead, scale, normalize
from src.train_robust import validation_split


class CorpusTests(unittest.TestCase):
    def test_duplicate_handling(self):
        rows = [("Hello!!",0),("hello",1),("I am here",2),("I am here",2),("HELLO WORLD",4)]
        self.assertEqual(corpus.unique(rows,{"hello world"}),[(2,"I am here",2)])
        self.assertEqual(corpus.key("  Scared?! "),corpus.key("SCARED"))
        self.assertNotEqual(normalize("Fine :("),normalize("Fine :)"))

    def test_validation_separation(self):
        x,y,_ = read("dev")
        choice,cal = validation_split(x,y)
        self.assertEqual(set(choice).union(cal),set(range(len(y))))
        self.assertTrue({corpus.key(x[i]) for i in choice}.isdisjoint(corpus.key(x[i]) for i in cal))
        self.assertEqual(set(np.array(y)[cal]),set(range(7)))

    @unittest.skipUnless(all((DATA/f).exists() for f in corpus.FILES),"Corpus externes non téléchargés")
    def test_no_overlap(self):
        with patch.object(corpus, "save_json"):
            indices, extra, external = corpus.prepare()
        train = read("train")[0]
        train_keys = [corpus.key(train[i]) for i in indices]+[corpus.key(t) for t,_ in extra]
        self.assertEqual(len(train_keys),len(set(train_keys)))
        reserved = read("dev")[0]+read("test")[0]+[t for t,_ in external]
        self.assertTrue(set(train_keys).isdisjoint(map(corpus.key,reserved)))
        self.assertEqual(len(extra),5894)
        self.assertEqual(len(external),1196)
        labels = read("train")[1]
        actual = corpus.counts([labels[i] for i in indices] + [y for _,y in extra])
        published = json.loads((RESULTS/"corpus.json").read_text(encoding="utf8"))
        self.assertEqual(actual, published["combined"])


class ReliabilityTests(unittest.TestCase):
    def test_prediction_sets(self):
        from src.coverage import class_cutoffs, coverage_report
        y = np.repeat(np.arange(7), 10)
        raw = np.eye(7)[y]
        limits = class_cutoffs(y, raw)
        self.assertEqual(limits, [1.0]*7)
        self.assertEqual(coverage_report(y,raw,limits)["mean_size"],1.)
        self.assertEqual(class_cutoffs(y[:3],raw[:3]),[0.]*7)
        with self.assertRaises(ValueError):
            class_cutoffs(y,raw,1.1)

    def test_coverage_from_predictions(self):
        from src.coverage import coverage_report
        if not (RESULTS/"coverage.json").exists():
            self.skipTest("Évaluation des ensembles absente")
        _,y,_=read("test")
        for name,entry in json.loads((RESULTS/"coverage.json").read_text()).get("models",{}).items():
            with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as f:
                p=np.array([[float(row[c]) for c in CLASSES] for row in csv.DictReader(f)])
            actual=coverage_report(y,scale(p,1/entry["temperature"]),entry["limits"])
            self.assertEqual(actual,entry["test"])

    @unittest.skipUnless((BUNDLE/"config.json").exists(), "Ensembles non entraînés")
    def test_bundle(self):
        manifest = json.loads((RESULTS/"poids_sha256.json").read_text(encoding="utf8"))
        config = json.loads((BUNDLE/"config.json").read_text(encoding="utf8"))
        files = {"config.json"}
        for name, cfg in config.items():
            metadata = json.loads((RESULTS/f"{name}.json").read_text(encoding="utf8"))
            self.assertEqual(metadata["config"], cfg)
            for seed in cfg["seeds"]:
                files.add(f"words_{seed}.pt")
                if cfg["context_ratio"]:
                    files.add(f"context_{seed}.pt")
        for filename in files:
            self.assertEqual(corpus.checksum(BUNDLE/filename), manifest[f"models/robust/{filename}"])

    def test_padding_has_no_effect(self):
        torch.manual_seed(12)
        model = ContextHead().eval()
        batch = torch.randn(2,7,768)
        mask = torch.tensor([[1,1,1,0,0,0,0],[1,1,1,1,1,1,1]])
        with torch.no_grad():
            logits = model(batch,mask)
            short = model(batch[:1,:3],mask[:1,:3])
        torch.testing.assert_close(logits[:1],short,atol=1e-6,rtol=1e-5)

    def test_temperature_and_loss(self):
        truth = np.array([0]*70+[1]*30)
        p = np.tile([.99,.0095,.0001,.0001,.0001,.0001,.0001],(100,1))
        temperature,cut = calibrate(truth,p)
        q = scale(p,temperature)
        self.assertGreater(temperature,1)
        np.testing.assert_array_equal(p.argmax(1),q.argmax(1))
        np.testing.assert_allclose(q.sum(1),1)
        self.assertLess(quality(truth,q)["nll"],quality(truth,p)["nll"])
        self.assertIsNone(quality(truth,q,cut)["selective"]["accuracy"])

    def test_bounds_and_bad_scores(self):
        self.assertEqual(wilson(0,0),[None,None])
        low,high=wilson(59,80)
        self.assertLess(low,59/80)
        self.assertGreater(high,59/80)
        for p in ([[-1,2,0,0,0,0,0]], [[np.nan]*7], [[0]*7], [[1,0]]):
            with self.assertRaises(ValueError):
                validate(p,1)

    def test_pool(self):
        from src.robust import pool
        from src.reliability import select_log_pool
        y = np.arange(7)
        w = np.eye(7)
        c = np.roll(w,1,axis=1)
        cfg, trials = select_log_pool(y,w,c,np.ones(7))
        self.assertEqual(len(trials), 48)
        self.assertEqual(cfg, max(trials,key=lambda row:row["objective"])["params"])
        combined = pool(w,c,cfg)
        self.assertTrue(np.all(np.isfinite(combined)))
        np.testing.assert_allclose(combined.sum(axis=1),1.)
        np.testing.assert_array_equal(pool(w,c,dict(context_ratio=.5)), (w+c)/2)
        with self.assertRaises(ValueError):
            select_log_pool(y,w,c,np.zeros(7))

    def test_metrics_and_choice(self):
        y=np.arange(7)
        p=np.eye(7)
        self.assertEqual(quality(y,p)["ece"],0)
        self.assertEqual(quality(y,p)["brier"],0)
        ratio,trials=select(y,np.roll(p,1,axis=1),p)
        self.assertGreater(ratio,.5)
        self.assertEqual(len(trials),5)
        self.assertEqual(summary(y[:6],p[:6])["f1_macro"],1)

    def test_prediction_files(self):
        for name in ("fusion", "robust", "logpool"):
            path = RESULTS/f"{name}.json"
            if not path.exists():
                continue
            metrics = json.loads(path.read_text())
            with (RESULTS/f"{name}_predictions.csv").open(encoding="utf8") as f:
                rows=list(csv.DictReader(f))
            _,y,ids=read("test")
            self.assertEqual(ids,[row["id"] for row in rows])
            p=np.array([[float(row[c]) for c in CLASSES] for row in rows])
            self.assertAlmostEqual(summary(y,p)["f1_macro"],metrics["f1_macro"])
            reliability=json.loads((RESULTS/"reliability.json").read_text())
            stats = quality(y,p,metrics["config"]["threshold"])
            self.assertAlmostEqual(stats["ece"],reliability[name]["after"]["ece"])
            self.assertEqual(stats["selective"],reliability[name]["after"]["selective"])
            intervals=json.loads((RESULTS/"bootstrap_all.json").read_text())["models"][name]["by_class"]
            for label in ("fear","disgust"):
                score = metrics["report"][label]
                self.assertEqual(score["support"],y.count(CLASSES.index(label)))
                low,high = intervals[label]["f1_ci"]
                self.assertLessEqual(low,score["f1-score"])
                self.assertGreaterEqual(high,score["f1-score"])


if __name__ == "__main__":
    unittest.main()
