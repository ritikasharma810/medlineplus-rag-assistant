import re
from langchain_text_splitters import RecursiveCharacterTextSplitter

def chunk_text(text: str, chunk_size: int = 900, chunk_overlap: int = 150) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

def _tokenize(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return [t for t in s.split() if len(t) >= 3]

def keyword_rank_chunks(question: str, chunks: list[dict], k: int = 4) -> list[dict]:
    """
    Simple lexical ranking by keyword overlap.
    chunks: list of dicts {text, title, url}
    """
    q_tokens = set(_tokenize(question))
    scored = []

    for c in chunks:
        c_tokens = set(_tokenize(c["text"]))
        overlap = len(q_tokens.intersection(c_tokens))
        scored.append((overlap, c))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [c for score, c in scored[:k]]
