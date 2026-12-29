"""Day 33 · Chop shop

RAG retrieves chunks, not documents, so how you cut decides what can be found.
You'll write two splitters, search with the keyword score in corpus.py, and measure hit rate:
the share of questions whose answer text is inside one of the top-k chunks.

Run `python quest.py 33` after each TODO.
"""
from quests.day33.corpus import HANDBOOK, QUESTIONS, score  # noqa: F401


def fixed_chunks(text: str, size: int = 200, overlap: int = 0) -> list[str]:
    """TODO 33.1 · Cut text into pieces of `size` characters. Each new piece starts `size - overlap`
    characters after the previous one. Drop pieces that are only whitespace."""
    chunks = []
    for start in range(0, len(text), size - overlap):
        piece = text[start: start + size]
        if piece.strip():
            chunks.append(piece)
    return chunks


def recursive_chunks(text: str, size: int = 400) -> list[str]:
    """TODO 33.2 · Split on paragraphs ("\\n\\n") first. A paragraph longer than `size` is split on ". "
    (keep the full stop on each sentence), and sentences are joined back while they fit in `size`.
    Strip each chunk and drop empty ones. Every chunk must be at most `size` characters."""
    chunks = []
    paragraphs = text.split("\n\n")
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue 
        if len(para) <= size:
            chunks.append(para)

        else:
            current_chunk = ""
            sentences = para.split(". ")
            for s in sentences:
                if not s.endswith("."):
                    s = s + "."

                if current_chunk == "":
                    current_chunk = s 
                elif len(current_chunk) + 1 + len(s) <= size:
                    current_chunk += " " + s 
                else:
                    chunks.append(current_chunk)
                    current_chunk = s 
            if current_chunk:
                chunks.append(current_chunk)

    return chunks 


def search(chunks: list[str], query: str, k: int = 3) -> list[str]:
    """TODO 33.3 · The k chunks with the highest score(query, chunk), best first.
    On ties, keep the original chunk order (sorted() is stable)."""
    ranked = sorted(chunks, key=lambda item: score(query, item), reverse=True)
    return ranked[:k]


def hit_rate(chunks: list[str], k: int = 3) -> float:
    """TODO 33.4 · For every (question, answer) in QUESTIONS, is the answer text inside any of
    search(chunks, question, k)? Return the share that hit (0 to 1)."""
    hit = 0
    for question, answer in QUESTIONS:
        top_chunks = search(chunks, question, k)
        for chunk in top_chunks:
            if answer in chunk:
                hit += 1
                break
    return hit / len(QUESTIONS) if QUESTIONS else 0.0 