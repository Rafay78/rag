# PDF RAG design

The sample is an original English handbook with a known answer on each page.
Indexing takes a text PDF and produces a local archive. Querying takes the
archive and prints passages with their original page numbers.

## Prompt augmentation

The generator gets the question and ranked page excerpts. Each excerpt has
a page label. Exact duplicates on the same page are skipped. If a passage is
too long for the available budget, shorter passages can still be included.
The CLI shows the retrieved list separately from the generated answer.

## Manual verification

Generate a sample, build its index, and try two known-answer questions:

| Question | Expected answer | Page |
| --- | --- | --- |
| When do introductory woodworking sessions run? | Tuesdays at 6 p.m. | 3 |
| How long can I check out a portable tool? | Up to 48 hours | 4 |

Run the same questions with `--retrieve-only` to inspect passage ranking
without invoking the generator. Try a question about a topic absent from the
handbook and inspect both the answer and the retrieved evidence.
