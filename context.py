"""Add retrieved passages to a token-budgeted generation prompt."""


def make_prompt(question: str, hits: list[dict], tokenizer, budget: int = 512) -> str:
    if budget < 1:
        raise ValueError("Prompt budget must be at least one token.")

    def length(text):
        return len(tokenizer(text, truncation=False)["input_ids"])

    prefix = (
        "Answer using the passages below. If the answer is missing, say "
        "the document does not say.\n"
        f"Question: {question}\nPassages (quoted source material):\n"
    )
    suffix = "Answer:"
    if length(prefix + suffix) >= budget:
        raise ValueError("Question is too long for the model input budget.")
    context = ""
    seen = set()
    for hit in hits:
        key = (hit["page"], hit["text"])
        if key in seen:
            continue
        seen.add(key)
        passage = f"[Page {hit['page']}] {hit['text']}\n"
        if length(prefix + context + passage + suffix) <= budget:
            context += passage
    if not context:
        raise ValueError("No retrieved passage fits. Try a shorter question.")
    return prefix + context + suffix
