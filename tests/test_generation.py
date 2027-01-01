"""Regression tests for the saved text generation notebook.

Place this file next to test_cosine_ranking.py in tests/ for unittest discovery.
It can also run from Downloads with the project root as the working directory.
No training cells or saved model files are needed.
"""

import ast
import inspect
import io
import json
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import scipy.spatial.distance


BOOK = "3 - generate paragraph.ipynb"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "tests" else Path.cwd()
if HERE.name != "tests" and not (ROOT / BOOK).is_file():
    ROOT = Path.home() / "Projets" / "revision-llm"
CONTEXT_FUNCTIONS = (
    "create_seed", "generate_phrase", "define_phrases_candidates", "generate_paragraphe"
)
FUNCTIONS = (*CONTEXT_FUNCTIONS, "select_next_phrase")


def read_generation_code():
    """Extract the five definitions in notebook order. Inspect the example without running it."""
    notebook = json.loads((ROOT / BOOK).read_text(encoding="utf-8"))
    definitions, examples, seen = [], {}, set()
    for cell in notebook["cells"]:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        if not any(key in source for key in (*FUNCTIONS, "WORD_CONTEXT_SIZE")):
            continue
        if source.lstrip().startswith(("%", "!")):
            continue
        for node in ast.parse(source, filename=BOOK).body:
            if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
                if node.name in seen:
                    raise AssertionError(f"Duplicate definition of {node.name}")
                seen.add(node.name)
                definitions.append(node)
            if not isinstance(node, ast.Assign):
                continue
            targets = {v.id for v in ast.walk(node.targets[0]) if isinstance(v, ast.Name)}
            if targets == {"WORD_CONTEXT_SIZE"}:
                if not isinstance(node.value, ast.Constant) or node.value.value != 30:
                    raise AssertionError("WORD_CONTEXT_SIZE should be 30")
                definitions.append(node)
            call = node.value
            if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
                if call.func.id == "create_seed" and "sentences_seed" in targets:
                    examples["create_seed"] = call
                if call.func.id == "generate_paragraphe" and "text" in targets:
                    examples["generate_paragraphe"] = call

    missing = set(FUNCTIONS) - seen
    if missing:
        raise AssertionError(f"Missing definitions in saved notebook: {sorted(missing)}")
    module = ast.Module(body=definitions, type_ignores=[])
    return compile(module, BOOK, "exec", dont_inherit=True), examples


class GenerationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.code, cls.examples = read_generation_code()

    def setUp(self):
        self.ns = {"np": np, "scipy": scipy}
        exec(self.code, self.ns)
        self.seed = self.ns["create_seed"]
        self.phrase = self.ns["generate_phrase"]
        self.paragraph = self.ns["generate_paragraphe"]
        self.words = [f"word{i}" for i in range(31)]

    def test_example_uses_30_tokens_for_both_calls(self):
        for name in ("create_seed", "generate_paragraphe"):
            with self.subTest(function=name):
                self.assertIn(name, self.examples, "Check the final example in the saved notebook")
                call = self.examples[name]
                bound = inspect.signature(self.ns[name]).bind(
                    *call.args, **{kw.arg: kw.value for kw in call.keywords}
                )
                bound.apply_defaults()
                size = bound.arguments["nb_words_in_seq"]
                if isinstance(size, ast.Name):
                    size = self.ns.get(size.id)
                elif isinstance(size, ast.Constant):
                    size = size.value
                self.assertEqual(size, 30)

    def test_exact_and_long_seeds_keep_the_last_30_tokens(self):
        for length in (30, 31):
            with self.subTest(length=length):
                words = self.words[:length]
                text, tokens = self.seed("  ".join(words))
                self.assertEqual(tokens, words[-30:])
                self.assertEqual(text, " ".join(tokens))

    def test_short_seeds_raise_value_error(self):
        for length in (0, 1, 14, 15, 29):
            with self.subTest(length=length), self.assertRaises(ValueError):
                self.seed(" ".join(self.words[:length]))

    def install_predictor(self, output):
        """Use deterministic predictions and keep a record of each input tensor."""
        labels = [f"P{i:02d}" for i in range(1, 18)]
        words = list(dict.fromkeys(self.words + labels + list(output) + ["encore", "."]))
        vocab = {word: i for i, word in enumerate(words)}
        stream = iter(output)

        def predict(x, verbose=0):
            row = np.zeros((1, len(words)))
            row[0, vocab[next(stream, "encore")]] = 1.0
            return row

        predictor = Mock(side_effect=predict)
        self.ns.update(model=SimpleNamespace(predict=predictor), vocab_size=len(words),
                       vocabulary_inv=words, vocab=vocab,
                       sample=lambda predictions, temperature: int(np.argmax(predictions)))
        return predictor

    def test_prediction_stops_after_punctuation_and_keeps_it(self):
        for mark in (".", "?", "!"):
            with self.subTest(mark=mark):
                expected = ["mara", "hésite", mark]
                predict = self.install_predictor(expected)
                text, context = self.phrase(self.words[:30], max_words=80)
                self.assertEqual(predict.call_count, 3)
                self.assertEqual(text.split(), expected)
                self.assertEqual(context, self.words[3:30] + expected)

    def test_max_words_includes_the_last_token(self):
        for limit in (1, 5, 80):
            with self.subTest(limit=limit):
                predict = self.install_predictor([])
                text, _ = self.phrase(self.words[:30], max_words=limit)
                self.assertEqual(predict.call_count, limit)
                self.assertEqual(text.split(), ["encore"] * limit)
        self.install_predictor(["encore"] * 4 + ["."])
        text, window = self.phrase(self.words[:30], max_words=5)
        self.assertEqual(text.split(), ["encore"] * 4 + ["."])
        self.assertEqual(window[-1], ".")

    def test_all_context_defaults_are_30(self):
        self.assertEqual(self.ns["WORD_CONTEXT_SIZE"], 30)
        for name in CONTEXT_FUNCTIONS:
            with self.subTest(function=name):
                param = inspect.signature(self.ns[name]).parameters["nb_words_in_seq"]
                self.assertEqual(param.default, 30)
        predict = self.install_predictor(["."])
        self.phrase(self.words[:30])
        x = predict.call_args.args[0]
        self.assertEqual(x.shape[1], 30)
        np.testing.assert_array_equal(x.sum(axis=2), np.ones((1, 30)))

    def run_paragraph(self, seed, sentences, count, **kwargs):
        contexts = []

        def observe(current, verbose=False):
            contexts.append(list(current))
            return None

        self.ns.update(generate_training_vector=observe,
                       d2v_model=SimpleNamespace(infer_vector=lambda tokens: [1., 0.]),
                       model_sequence=SimpleNamespace(predict=lambda *a, **k: [[1., 0.]]))
        with redirect_stdout(io.StringIO()):
            self.paragraph(seed, sentences, nb_phrases=count, nb_candidates_sents=1,
                           verbose=False, **kwargs)
        return contexts

    def test_explicit_context_reaches_word_predictor(self):
        predict = self.install_predictor(["."])
        _, seed = self.seed(" ".join(self.words), nb_words_in_seq=5)
        self.run_paragraph(seed, ["phrase ."] * 15, 1, nb_words_in_seq=5)
        self.assertEqual(predict.call_args.args[0].shape[1], 5)

    def test_context_moves_without_changing_the_original_list(self):
        phrases = [f"P{i:02d} ." for i in range(1, 18)]
        original = phrases[:15]
        sentences = original.copy()
        _, seed = self.seed(" ".join(sentences))
        self.install_predictor(["P16", ".", "P17", ".", "P16", "."])
        first = self.run_paragraph(seed, sentences, 2)
        self.assertEqual(first[0], original)
        self.assertEqual([s.strip() for s in first[1]], phrases[1:16])
        self.assertEqual(sentences, original)
        second = self.run_paragraph(seed, sentences, 1)
        self.assertEqual(second[0], original)
        self.assertEqual(sentences, original)


if __name__ == "__main__":
    print(f"Notebook: {ROOT / BOOK}", flush=True)
    tests = ROOT / "tests"
    if not (ROOT / BOOK).is_file() or not (tests / "test_cosine_ranking.py").is_file():
        raise SystemExit("Open the project root with notebook 3 and tests/test_cosine_ranking.py.")
    loader = unittest.TestLoader()
    suite = loader.discover(str(tests), pattern="test_cosine_ranking.py")
    suite.addTests(loader.loadTestsFromTestCase(GenerationTest))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise SystemExit(1)
