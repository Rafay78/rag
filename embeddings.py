"""Extract PDF passages and build a portable, local NumPy index."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from pypdf import PdfReader
from pypdf.errors import PdfReadError


EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def load_encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(EMBEDDING_MODEL, device="cpu")


def extract_chunks(pdf: Path, tokenizer, size: int = 200, overlap: int = 40) -> list[dict]:
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size.")
    chunks = []
    try:
        reader = PdfReader(pdf)
        if reader.is_encrypted:
            raise ValueError("Remove PDF encryption before indexing.")
        pages = reader.pages
    except PdfReadError as error:
        raise ValueError(f"Cannot read PDF: {pdf}") from error
    for page_number, page in enumerate(pages, start=1):
        text = " ".join((page.extract_text() or "").split())
        if not text:
            continue
        offsets = tokenizer(
            text, add_special_tokens=False, return_offsets_mapping=True, truncation=False,
        )["offset_mapping"]
        for start in range(0, len(offsets), size - overlap):
            end = min(start + size, len(offsets))
            chunks.append({
                "page": page_number,
                "text": text[offsets[start][0]:offsets[end - 1][1]],
            })
            if end == len(offsets):
                break
    if not chunks:
        raise ValueError("No extractable text. Apply OCR to scanned PDFs first.")
    return chunks


def build_index(pdf: Path, output: Path, batch_size: int = 32) -> int:
    if batch_size < 1:
        raise ValueError("Batch size must be at least 1.")
    if not pdf.is_file():
        raise ValueError(f"PDF file does not exist: {pdf}")
    if pdf.resolve() == output.resolve():
        raise ValueError("Index output must differ from the input PDF.")
    encoder = load_encoder()
    size = min(200, encoder.max_seq_length - encoder.tokenizer.num_special_tokens_to_add())
    chunks = extract_chunks(pdf, encoder.tokenizer, size=size, overlap=min(40, size // 5))
    vectors = encoder.encode(
        [chunk["text"] for chunk in chunks],
        batch_size=batch_size,
        normalize_embeddings=True,
    )
    metadata = {
        "version": 1, "model": EMBEDDING_MODEL, "source": pdf.name, "chunks": chunks,
    }
    temporary = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temporary = Path(stream.name)
            np.savez_compressed(stream, vectors=vectors, metadata=json.dumps(metadata))
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--output", type=Path, default=Path("index.npz"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    try:
        count = build_index(args.pdf, args.output, args.batch_size)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Indexed {count} passages in {args.output}.")
