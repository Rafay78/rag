"""Ask a question about an indexed PDF or inspect the retrieved passages."""

import argparse
from pathlib import Path

from context import make_prompt
from retrieval import retrieve


GENERATION_MODEL = "google/flan-t5-small"


def generate(question: str, hits: list[dict]) -> str:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(GENERATION_MODEL)
    prompt = make_prompt(question, hits, tokenizer)
    model = AutoModelForSeq2SeqLM.from_pretrained(GENERATION_MODEL).eval()
    inputs = tokenizer(prompt, return_tensors="pt")
    output = model.generate(**inputs, max_new_tokens=96, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--index", type=Path, default=Path("index.npz"))
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--retrieve-only", action="store_true")
    args = parser.parse_args()
    question = args.question.strip()
    if not question:
        parser.error("question must contain text")
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    try:
        source, hits = retrieve(args.index, question, args.top_k)
        if not args.retrieve_only:
            print(generate(question, hits))
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"\nRetrieved passages from {source}")
    for hit in hits:
        print(f"Page {hit['page']} ({hit['score']:.3f}): {hit['text']}")


if __name__ == "__main__":
    main()
