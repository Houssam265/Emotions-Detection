import importlib.util
import unittest
import json
import numpy as np
from src.data import CLASSES, FR, RESULTS, read, regroup, label_map
from src.inference import available, classify, clean
from src.evaluate import macro, reports

TORCH = importlib.util.find_spec("torch") is not None
HF = importlib.util.find_spec("transformers") is not None


class DataTests(unittest.TestCase):
    def test_mapping(self):
        read("dev")
        mapping = label_map()
        self.assertEqual(len(mapping), 28)
        self.assertEqual(set(mapping), set(range(7)))
        self.assertEqual(regroup("0,17", mapping), CLASSES.index("joy"))
        self.assertEqual(regroup("27", mapping), CLASSES.index("neutral"))
        self.assertIsNone(regroup("0,27", mapping))
        self.assertIsNone(regroup("2,11", mapping))

    def test_splits(self):
        seen = set()
        for name, size in zip(("train","dev","test"), (39555,4946,4968)):
            x, y, ids = read(name)
            self.assertEqual(len(x), size)
            self.assertEqual(len(set(ids)), size)
            self.assertFalse(seen.intersection(ids))
            seen.update(ids)
            self.assertEqual(set(y), set(range(7)))
        info = json.loads((RESULTS / "data.json").read_text(encoding="utf8"))
        self.assertEqual(info["train"]["counts"]["disgust"], 498)
        self.assertEqual(info["test"]["exact_matches_train"], 35)

    def test_macro_accounts_for_absent_classes(self):
        self.assertAlmostEqual(macro([1,1], [1,1]), 1/7)

    def test_saved_metrics(self):
        for name, run in reports(extended=True).items():
            with self.subTest(name=name):
                matrix = np.array(run["confusion"])
                self.assertEqual(matrix.shape, (7, 7))
                self.assertEqual(matrix.sum(), 4968)
                self.assertAlmostEqual(run["accuracy"], matrix.trace()/matrix.sum())
                f1 = 2*matrix.diagonal() / (matrix.sum(0)+matrix.sum(1))
                self.assertAlmostEqual(f1.mean(), run["f1_macro"])
                self.assertEqual(run["config"]["dev_f1"], max(x["dev_f1"] for x in run["history"]))


class InferenceTests(unittest.TestCase):
    def test_bad_input(self):
        for bad in ("", "   ", None, "x"*1001, "\x00hello", "!!😭", "\u202ehi"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                clean(bad)

    def test_case_and_emoji(self):
        self.assertEqual(clean("  What\nNOW?! 😮 "), "What NOW?! 😮")

    def test_models(self):
        for name in available():
            with self.subTest(name=name):
                scores, _, _ = classify("I am so happy today!", name)
                self.assertEqual(tuple(scores), FR)
                self.assertAlmostEqual(sum(scores.values()), 1, places=5)
                self.assertGreaterEqual(min(scores.values()), 0)

    def test_inference_matches_test_predictions(self):
        from src.analysis import predictions
        x, _, ids = read("test")
        for name in available():
            if name not in reports(extended=True):
                continue
            references = predictions(name)
            with self.subTest(name=name):
                for i in (3, 274, 1544, 3717, 4901):
                    scores, _, _ = classify(x[i], name)
                    self.assertEqual(FR.index(max(scores, key=scores.get)), references[ids[i]][1])

    def test_truncation_is_reported(self):
        for name in set(available()).intersection({"bilstm","bert","fusion","robust","logpool"}):
            with self.subTest(name=name):
                _, note, _ = classify("I feel great today. " * 24, name)
                self.assertTrue(note)

    def test_uncertainty_flag(self):
        for name in set(available()).intersection({"fusion", "robust", "logpool"}):
            threshold = reports(extended=True)[name]["config"]["threshold"]
            for text in ("I am so happy today!", "Maybe that is fine."):
                with self.subTest(name=name, text=text):
                    scores, note, uncertain = classify(text, name)
                    self.assertEqual(uncertain, max(scores.values()) < threshold)
                    self.assertEqual(uncertain, "incertaine" in note)

    @unittest.skipUnless(TORCH, "PyTorch requis")
    def test_measure_matches_pytorch(self):
        import torch
        from src.training import measure
        torch.manual_seed(3)
        logits, y = torch.randn(40, 7), torch.arange(40) % 7
        weights = torch.rand(7) + .1
        loss, f1 = measure(logits.softmax(-1).numpy(), y.numpy(), weights)
        expected = torch.nn.functional.cross_entropy(logits, y, weight=weights).item()
        self.assertAlmostEqual(loss, expected, places=5)
        self.assertAlmostEqual(f1, macro(y.numpy(), logits.argmax(1).numpy()))

    @unittest.skipUnless(TORCH, "PyTorch requis")
    def test_bilstm(self):
        import torch
        from src.bilstm import BiLSTM, Words, vocabulary
        texts = ["hi hi", "!!!", ""]
        lexicon = vocabulary(texts)
        self.assertNotIn("unseen", lexicon)
        ids = Words(texts, lexicon).data
        model = BiLSTM(torch.zeros(len(lexicon), 50), .3).eval()
        logits = model(ids)
        self.assertEqual(tuple(logits.shape), (3, 7))
        self.assertTrue(torch.isfinite(logits).all())
        logits.mean().backward()
        self.assertIsNotNone(model.rnn.weight_ih_l0.grad)

    @unittest.skipUnless(TORCH and HF, "PyTorch et Transformers requis")
    def test_bert_cache_preserves_example_order(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        import torch
        from transformers import BertConfig, BertForSequenceClassification
        from src.bert import LastBlock, Cached, Encoded
        cfg = BertConfig(vocab_size=30, hidden_size=32, num_hidden_layers=2,
                         intermediate_size=64, num_attention_heads=4, num_labels=7)
        model = BertForSequenceClassification(cfg).eval()
        sample = Encoded.__new__(Encoded)
        sample.ids = torch.tensor([[1, 2, 3, 4], [6, 7, 0, 0], [1, 5, 2, 0]])
        sample.mask = sample.ids.ne(0).long()
        order = torch.tensor([2, 0, 1])
        with tempfile.TemporaryDirectory() as tmp, patch("src.bert.DATA", Path(tmp)):
            cached = Cached(sample, model, "test", "cpu")
            net = LastBlock(model).eval()
            actual = net(*cached.take(order, "cpu"))
            expected = model(*sample.take(order, "cpu")).logits
            torch.testing.assert_close(actual, expected, atol=3e-5, rtol=1e-4)
            del cached

    @unittest.skipUnless(TORCH and HF, "PyTorch et Transformers requis")
    def test_bert_last_matches_full(self):
        import torch
        from transformers import BertConfig, BertForSequenceClassification
        from src.bert import LastBlock
        model = BertForSequenceClassification(BertConfig(
            vocab_size=30, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            num_attention_heads=4, num_labels=7)).eval()
        ids = torch.tensor([[2, 3, 5, 0], [2, 4, 7, 5]])
        mask = ids.ne(0).long()
        out = model(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        last = LastBlock(model).eval()
        logits = last(out.hidden_states[-2].detach(), mask)
        torch.testing.assert_close(out.logits, logits, atol=1e-6, rtol=1e-5)
        logits.sum().backward()
        self.assertIsNotNone(last.block.attention.self.query.weight.grad)
        self.assertIsNone(model.bert.embeddings.word_embeddings.weight.grad)


if __name__ == "__main__":
    unittest.main()
