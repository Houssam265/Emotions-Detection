"""Tests de l'API Gradio par de vraies requêtes HTTP sur un serveur local."""
import importlib.util
import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
from src import journal
from src.data import FR
from src.inference import available

GRADIO = importlib.util.find_spec("gradio") is not None


@unittest.skipUnless(GRADIO and available(), "Gradio et un modèle requis")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import app
        from gradio_client import Client
        cls.folder = tempfile.TemporaryDirectory()
        cls.log = Path(cls.folder.name) / "requetes.jsonl"
        with patch.dict(os.environ, {"EMOTIONS_LOG": str(cls.log)}):
            journal.configure()
        cls.demo = app.build()
        _, url, _ = cls.demo.launch(prevent_thread_lock=True, share=False, quiet=True,
                                    server_name="127.0.0.1")
        cls.client = Client(url, verbose=False)

    @classmethod
    def tearDownClass(cls):
        cls.demo.close()
        with patch.dict(os.environ, {"EMOTIONS_LOG": "0"}):
            journal.configure()
        cls.folder.cleanup()

    def ask(self, text, model="baseline"):
        return self.client.predict(text, model, api_name="/analyser")

    def rows(self):
        return [json.loads(line) for line in self.log.read_text(encoding="utf8").splitlines()]

    def test_every_model(self):
        for model in available():
            with self.subTest(model=model):
                html, scores = self.ask("I miss my friend so much.", model)
                self.assertEqual(set(scores), set(FR))
                self.assertAlmostEqual(sum(scores.values()), 1, places=5)
                self.assertEqual(max(scores, key=scores.get), "Tristesse")
                self.assertIn("<h2>Tristesse</h2>", html)

    def test_rejected_inputs(self):
        for text in ("", "   ", "x"*1001, "!!😭", "\u202ehi"):
            with self.subTest(text=text[:10]):
                html, scores = self.ask(text)
                self.assertEqual(scores, {})
                self.assertIn("En attente du texte", html)
                self.assertEqual(self.rows()[-1]["statut"], "refus")

    def test_html_is_not_reflected(self):
        html, scores = self.ask("<script>alert('happy')</script> I am happy")
        self.assertTrue(scores)
        self.assertNotIn("<script", html)

    def test_unknown_model(self):
        with self.assertRaises(Exception):
            self.ask("I am happy", "inconnu")

    def test_parallel_requests(self):
        texts = ["I miss my friend so much.", "I'm terrified of what might happen."]*4
        with ThreadPoolExecutor(4) as pool:
            answers = [max(s, key=s.get) for _, s in pool.map(self.ask, texts)]
        self.assertEqual(answers, ["Tristesse", "Peur"]*4)

    def test_log_has_no_text(self):
        before = len(self.log.read_text(encoding="utf8").splitlines()) if self.log.exists() else 0
        self.ask("My secret zebra makes me happy")
        rows = self.rows()
        self.assertEqual(len(rows), before+1)
        self.assertEqual(rows[-1]["caracteres"], 30)
        self.assertEqual(rows[-1]["modele"], "baseline")
        self.assertIn(rows[-1]["emotion"], FR)
        self.assertGreater(rows[-1]["duree_ms"], 0)
        self.assertNotIn("zebra", self.log.read_text(encoding="utf8"))


class JournalTests(unittest.TestCase):
    def test_can_be_disabled(self):
        with patch.dict(os.environ, {"EMOTIONS_LOG": "0"}):
            self.assertIsNone(journal.configure())
        journal.record("baseline", "hello", .1)


if __name__ == "__main__":
    unittest.main()
