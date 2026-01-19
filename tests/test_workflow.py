import re
import unittest

from context import make_prompt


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
