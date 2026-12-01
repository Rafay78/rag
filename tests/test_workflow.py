from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import rag

import numpy as np

from context import make_prompt
from embeddings import extract_chunks
from retrieval import rank, retrieve
from sample import make_sample


class WordTokenizer:
    def __call__(self, text, **kwargs):
        words = list(re.finditer(r"\S+", text))
        return {
            "input_ids": list(range(len(words))),
            "offset_mapping": [word.span() for word in words],
        }


class PromptTests(unittest.TestCase):
    def test_skips_duplicate_and_oversized_passages(self):
        long = {"page": 1, "text": "word " * 80}
        short = {"page": 2, "text": "Tools come back in 48 hours."}
        prompt = make_prompt("How long?", [long, short, short], WordTokenizer(), budget=48)
        self.assertNotIn("[Page 1]", prompt)
        self.assertEqual(prompt.count("[Page 2]"), 1)
        self.assertTrue(prompt.endswith("Answer:"))


class RankingTests(unittest.TestCase):
    def test_preserves_order_on_ties_and_caps_results(self):
        vectors = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
        chunks = [{"page": page, "text": str(page)} for page in (1, 2, 3)]
        hits = rank(vectors, np.array([1.0, 0.0]), chunks, top_k=10)
        self.assertEqual([hit["page"] for hit in hits], [1, 3, 2])
        self.assertEqual([hit["score"] for hit in hits], [1.0, 1.0, 0.0])


class PdfTests(unittest.TestCase):
    def test_sample_passages_keep_pdf_page_numbers(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "handbook.pdf"
            make_sample(path)
            chunks = extract_chunks(path, WordTokenizer())
        self.assertEqual([chunk["page"] for chunk in chunks], list(range(1, 10)))
        self.assertIn("Tuesdays at 6 p.m.", chunks[2]["text"])

    def test_small_chunks_overlap_without_crossing_pages(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "handbook.pdf"
            make_sample(path)
            chunks = extract_chunks(path, WordTokenizer(), size=12, overlap=3)
        first_page = [chunk["text"].split() for chunk in chunks if chunk["page"] == 1]
        self.assertGreater(len(first_page), 1)
        self.assertEqual(first_page[0][-3:], first_page[1][:3])
        self.assertTrue(all(len(chunk["text"].split()) <= 12 for chunk in chunks))


class IndexTests(unittest.TestCase):
    def test_rejects_malformed_index_before_model_loading(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "broken.npz"
            np.savez(path, metadata="{}", vectors=np.ones((1, 2)))
            with self.assertRaisesRegex(ValueError, "metadata is incomplete"):
                retrieve(path, "Where is the workshop?")


class CliTests(unittest.TestCase):
    def test_retrieval_json_has_sources_without_generation(self):
        hits = [{"page": 3, "text": "Tuesday", "score": 0.9}]
        output = StringIO()
        with (
            patch("sys.argv", ["rag.py", "When?", "--retrieve-only", "--json"]),
            patch("rag.retrieve", return_value=("sample.pdf", hits)),
            patch("rag.generate") as generate,
            redirect_stdout(output),
        ):
            rag.main()
        generate.assert_not_called()
        self.assertEqual(json.loads(output.getvalue()), {
            "source": "sample.pdf", "answer": None, "passages": hits,
        })
