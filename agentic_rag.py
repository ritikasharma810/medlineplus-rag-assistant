from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

from medline_tools import search_medlineplus, fetch_medline_article
from rag_utils import chunk_text, keyword_rank_chunks

load_dotenv()

def agentic_rag_answer(question: str) -> dict:
    """
    Returns dict:
      { "answer": str, "sources": [urls], "debug": {"queries": [...], "picked_urls": [...]} }
    """
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)

    # 1) Agent proposes 1–2 search queries
    plan = llm.invoke(
        f"""You are an agent that answers healthcare questions using MedlinePlus.
You MUST be budget-efficient:
- Do at most 2 searches
- Fetch at most 2 pages
- Never send huge text; keep context small
Always include sources.
Add: "This is not medical advice."

User question: {question}

Decide 1-2 short search queries. Return only the queries, one per line."""
    ).content

    queries = [q.strip() for q in plan.splitlines() if q.strip()]
    queries = queries[:2] if queries else [question]

    # 2) Search up to 2 times (FILTER: top 5 each)
    search_hits = []
    for q in queries:
        hits = search_medlineplus(q, max_results=5)
        search_hits.extend(hits)

    # De-dup URLs keep order
    seen = set()
    uniq_hits = []
    for h in search_hits:
        if h["url"] in seen:
            continue
        seen.add(h["url"])
        uniq_hits.append(h)

    if not uniq_hits:
        return {"answer": "No MedlinePlus results found. This is not medical advice.", "sources": [], "debug": {"queries": queries, "picked_urls": []}}

    # 3) Agent picks up to 2 URLs to fetch
    options = "\n".join([f"{i+1}. {h['title']} | {h['url']}" for i, h in enumerate(uniq_hits[:10])])

    pick = llm.invoke(
        f"""Pick up to 2 URLs from the list that best answer the user's question.
Return ONLY the URLs, one per line.

Question: {question}

Options:
{options}
"""
    ).content

    urls = []
    for line in pick.splitlines():
        line = line.strip()
        if line.startswith("http"):
            urls.append(line)
        if len(urls) >= 2:
            break

    if not urls:
        urls = [h["url"] for h in uniq_hits[:2]]

    # 4) Fetch + cap (FILTER: 8000 chars), chunk + cap chunks
    gathered_chunks = []
    for u in urls:
        page = fetch_medline_article(u, max_chars=8000)
        chunks = chunk_text(page["text"], chunk_size=900, chunk_overlap=100)[:6]  # cap per page
        for c in chunks:
            gathered_chunks.append({"text": c, "title": page["title"], "url": page["url"]})

    # 5) Retrieve best chunks overall (FILTER: top 5)
    top_chunks = keyword_rank_chunks(question, gathered_chunks, k=5)

    context = "\n\n".join(
        [f"Source: {c['title']} ({c['url']})\nSnippet: {c['text']}" for c in top_chunks]
    )

    sources = list({c["url"] for c in top_chunks})

    # 6) Final answer
    final = llm.invoke(
        f"""Answer the question using ONLY the context.
If unsure, say so.
Add: "This is not medical advice."
Then list sources (URLs).

Question: {question}

Context:
{context}
"""
    ).content

    return {"answer": final, "sources": sources, "debug": {"queries": queries, "picked_urls": urls}}


if __name__ == "__main__":
    while True:
        q = input("\nAsk a healthcare question (or type 'q' to quit): ").strip()
        if q.lower() in {"q", "quit", "exit"}:
            break
        out = agentic_rag_answer(q)
        print("\n=== AGENTIC RAG ANSWER ===\n")
        print(out["answer"])
        print("\n=== SOURCES USED ===")
        for s in out["sources"]:
            print("-", s)
