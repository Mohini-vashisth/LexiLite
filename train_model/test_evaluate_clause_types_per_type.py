"""
Tests for the pure parts of evaluate_clause_types_per_type.py (no model, no
network). Run from the repo root:

    python3 -m unittest discover -s train_model -p "test_evaluate_clause_types_per_type.py"
"""
import importlib.util
import os
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("pt", os.path.join(HERE, "evaluate_clause_types_per_type.py"))
pt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pt)

TYPE = pt.base.TYPES[0]


def row(text, *types):
    return {"contract": "C", "chunk_index": 0, "text": text, "types": list(types), "split": "train"}


class PickMethodTests(unittest.TestCase):
    def test_keeps_embeddings_when_the_llm_is_not_clearly_better(self):
        self.assertEqual(pt.pick_method(0.80, 0.84), "embeddings")
        self.assertEqual(pt.pick_method(0.80, 0.85), "embeddings")   # exactly the margin: still close
        self.assertEqual(pt.pick_method(0.80, 0.70), "embeddings")

    def test_switches_to_the_llm_only_when_it_beats_the_margin(self):
        self.assertEqual(pt.pick_method(0.60, 0.80), "llm")


class SampleTests(unittest.TestCase):
    def setUp(self):
        self.rows = [row(f"pos {i}", TYPE) for i in range(400)] + [row(f"neg {i}") for i in range(400)]

    def test_takes_150_positives_and_150_others_by_default(self):
        picked = pt.sample_for_type(self.rows, TYPE, set())
        self.assertEqual(sum(1 for i in picked if TYPE in self.rows[i]["types"]), 150)
        self.assertEqual(sum(1 for i in picked if TYPE not in self.rows[i]["types"]), 150)

    def test_is_repeatable_and_skips_example_chunks(self):
        examples = {"pos 0", "pos 1", "neg 0"}
        first = pt.sample_for_type(self.rows, TYPE, examples)
        self.assertEqual(first, pt.sample_for_type(self.rows, TYPE, examples))
        self.assertFalse(any(self.rows[i]["text"] in examples for i in first))

    def test_a_rare_type_uses_all_it_has(self):
        rows = [row(f"pos {i}", TYPE) for i in range(20)] + [row(f"neg {i}") for i in range(400)]
        picked = pt.sample_for_type(rows, TYPE, set())
        self.assertEqual(sum(1 for i in picked if TYPE in rows[i]["types"]), 20)


if __name__ == "__main__":
    unittest.main()
