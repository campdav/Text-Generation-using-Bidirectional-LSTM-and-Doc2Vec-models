"""Test the selector in notebook 3 with fixed predictions and recorded encoder inputs."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import scipy.spatial.distance


NOTEBOOK = Path(__file__).resolve().parents[1] / "3 - generate paragraph.ipynb"


def load_selector(encoder):
    """Load just the selector, leaving all training and weight-loading cells untouched."""
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    definitions = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        source = "".join(cell["source"])
        if "def select_next_phrase(" not in source:
            continue
        definitions.extend(
            node for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef) and node.name == "select_next_phrase"
        )
    if len(definitions) != 1:
        raise AssertionError(f"Expected a single selector, found {len(definitions)}")
    namespace = {"np": np, "scipy": scipy, "d2v_model": encoder}
    module = ast.Module(body=definitions, type_ignores=[])
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace["select_next_phrase"]


class CosineRankingTest(unittest.TestCase):
    def setUp(self):
        self.seen = []
        self.vectors = {}
        self.predictor = SimpleNamespace(predict=lambda *a, **k: np.array([[1., 0.]]))
        self.select = load_selector(SimpleNamespace(infer_vector=self.record_tokens))

    def record_tokens(self, tokens):
        self.assertIsInstance(tokens, list)
        self.seen.append(list(tokens))
        return self.vectors[tuple(tokens)]

    def test_selects_closest_vector_not_farthest(self):
        self.vectors = {("B",): [0., 1.], ("C",): [-1., 0.], ("A",): [1., 0.]}
        candidates = [[" " + key, ["previous", key]] for key in ("B", "C", "A")]
        choice = self.select(self.predictor, None, candidates)
        self.assertEqual(choice, candidates[2])

    def test_ties_keep_first_candidate(self):
        self.vectors = {("first",): [1., 1.], ("second",): [1., -1.]}
        candidates = [[" first", ["first"]], [" second", ["second"]]]
        self.assertEqual(self.select(self.predictor, None, candidates), candidates[0])

    def check_sentence(self, tokens, window):
        self.vectors[tuple(tokens)] = [1., 0.]
        candidate = [" " + " ".join(tokens), window.copy()]
        result = self.select(self.predictor, None, [candidate])
        self.assertEqual(self.seen, [tokens])
        self.assertEqual(result[0], " " + " ".join(tokens))
        self.assertEqual(result[1], window)

    def test_short_sentence_excludes_previous_context(self):
        previous = "qui se racle la gorge . — c’ est un peu de temps !".split()
        tokens = "panicaut se tourne vers silvi .".split()
        self.assertEqual(len(previous + tokens), 20)
        self.check_sentence(tokens, previous + tokens)

    def test_long_sentence_keeps_its_beginning(self):
        tokens = [f"word{i}" for i in range(27)] + ["."]
        self.check_sentence(tokens, tokens[-20:])

    def test_sentence_exactly_as_long_as_window(self):
        tokens = [f"word{i}" for i in range(19)] + ["?"]
        self.check_sentence(tokens, tokens)


if __name__ == "__main__":
    unittest.main()
