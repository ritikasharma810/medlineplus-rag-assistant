from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from medline_tools import search_medlineplus, fetch_medline_article
from rag_utils import chunk_text, keyword_rank_chunks

load_dotenv()

def vanilla_rag_answer(question: str) -> dict:
    # 1) Search (FILTER: top 3)
    hits = search_medlineplus(question, max_results=3)
    if not hits:
        return {"answer": "No MedlinePlus results found.", "sources": []}

    # 2) Fetch pages (FILTER: max chars per page)
    pages = [fetch_medline_article(h["url"], max_chars=10000) for h in hits]

    # 3) Chunk with caps (FILTERS)
    all_chunks = []
    total_chunks_cap = 18
    per_page_chunk_cap = 6

    for p in pages:
        chunks = chunk_text(p["text"])
        for c in chunks[:per_page_chunk_cap]:
            all_chunks.append({"text": c, "title": p["title"], "url": p["url"]})

        if len(all_chunks) >= total_chunks_cap:
            all_chunks = all_chunks[:total_chunks_cap]
            break

    # 4) Retrieve top snippets (FILTER: top 4)
    top_chunks = keyword_rank_chunks(question, all_chunks, k=4)

    context = "\n\n".join(
        [f"Source: {c['title']} ({c['url']})\nSnippet: {c['text']}" for c in top_chunks]
    )

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    prompt = f"""
You are a helpful assistant. Answer the healthcare question using ONLY the context.
If something is not in context, say you are not sure.
Be clear and concise.
Add a safety note: "This is not medical advice."

QUESTION:
{question}

CONTEXT:
{context}

Return:
- Answer
- Sources (list URLs used)
"""

    resp = llm.invoke(prompt)

    sources = list({c["url"] for c in top_chunks})
    return {"answer": resp.content, "sources": sources}

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        q = " ".join(sys.argv[1:]).strip()
    else:
        q = input("Ask a healthcare question: ").strip()

    out = vanilla_rag_answer(q)

    print("\n=== VANILLA RAG ANSWER ===\n")
    print(out["answer"])
    print("\n=== SOURCES USED ===")
    for s in out["sources"]:
        print("-", s)
