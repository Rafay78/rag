# PDF RAG

Ask questions about a text-based English PDF using a small local embedding model and a local answer generator. The CLI prints the retrieved passages and their page numbers so you can check the answer against the source.

## Quick start

Use Python 3.11. The first run needs network access to download model weights from Hugging Face. After caching, inference runs on your CPU and your PDF stays local.

```sh
git clone https://github.com/Rafay78/rag.git
cd rag
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python sample.py
python embeddings.py sample.pdf
python rag.py "When do introductory woodworking sessions run?"
```

In PowerShell, activate the environment with `.venv\Scripts\Activate.ps1`. The expected answer is Tuesdays at 6 p.m., supported by page 3 of the generated nine-page makerspace handbook.

To use your own PDF or inspect retrieval alone:

```sh
python embeddings.py /path/to/document.pdf --output document.npz
python rag.py --index document.npz --top-k 3 --retrieve-only "What does the document say about returns?"
```

## How it works

1. **Embedding.** Extract text page by page with pypdf. Split it into overlapping, token-sized passages and encode them with [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2). Save normalized embeddings and page metadata in a local NumPy archive.
2. **Retrieval.** Embed the question with the same model. Rank passages by cosine similarity using a dot product.
3. **Augmentation and generation.** Pack top-ranked passages into a prompt with page labels and a token budget. Use [FLAN-T5-small](https://huggingface.co/google/flan-t5-small) to generate an answer.

Scanned pages need OCR before indexing. The prototype indexes one PDF at a time, and the printed similarity scores rank passages rather than measuring answer confidence. Check generated answers against the retrieved text.

## January 2026 reconstruction

The January author dates mark reconstructed milestones. The committer dates record when this work was assembled.

| Milestone | Work |
| --- | --- |
| Jan 4 | Generate the original sample PDF |
| Jan 9 | Extract, chunk, and embed PDF pages |
| Jan 15 | Build token-budgeted context augmentation |
| Jan 22 | Add cosine retrieval and page references |
| Jan 29 | Connect retrieval to local generation and document the workflow |

The sequence uses techniques available by January 2026. See the linked model cards for the embedding and generation models.

## Troubleshooting and checks

- Use `--batch-size 8` on the indexing command if the default batch is too large for your machine.
- Rebuild the index after replacing the source PDF or if loading reports incompatible metadata.
- Add `--json` to the query command for structured output. With `--retrieve-only`, the answer field is null.
- Run `python -m unittest discover -s tests -v` to check PDF extraction, chunk overlap, ranking, prompt limits, and CLI output. These checks do not download models.

The expanded reconstruction adds a substantive milestone for every missing
January author date. Those additions build on the merged weekly baseline,
so Git ancestry shows the weekly milestones first. Committer dates record when
the reconstruction was assembled.
