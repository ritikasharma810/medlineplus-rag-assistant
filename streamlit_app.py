import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from medline_tools import search_medlineplus, fetch_medline_article
from rag_utils import chunk_text, keyword_rank_chunks

load_dotenv()

# Page config
st.set_page_config(
    page_title="MedlinePlus AI Assistant",
    page_icon="💕",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Main background - soft professional pink */
    .stApp {
        background: linear-gradient(135deg, #fff5f7 0%, #ffe8ed 100%);
    }
    
    /* Title styling - elegant pink gradient */
    h1 {
        background: linear-gradient(135deg, #d6336c 0%, #e8527a 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem !important;
        font-weight: 700 !important;
        text-align: center;
        padding: 1.5rem 0;
        letter-spacing: -0.5px;
    }
    
    /* Buttons - medical pink gradient */
    .stButton>button {
        width: 100%;
        background: linear-gradient(135deg, #e8527a 0%, #d6336c 100%);
        color: white;
        border: none;
        padding: 0.9rem 2rem;
        font-size: 1.05rem;
        font-weight: 600;
        border-radius: 10px;
        box-shadow: 0 4px 15px rgba(214, 51, 108, 0.25);
        transition: all 0.3s ease;
    }
    
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(214, 51, 108, 0.35);
        background: linear-gradient(135deg, #d6336c 0%, #c02d61 100%);
    }
    
    /* User message bubble - soft pink */
    .user-message {
        background: white;
        border-left: 4px solid #e8527a;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
    }
    
    /* AI message bubble - white with subtle pink accent */
    .ai-message {
        background: white;
        border: 2px solid #fce4e9;
        border-radius: 10px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.08);
    }
    
    /* Source badges - professional medical pink */
    .source-badge {
        display: inline-block;
        background: linear-gradient(135deg, #fff5f7 0%, #fce4e9 100%);
        border: 2px solid #e8527a;
        border-radius: 8px;
        padding: 0.6rem 1.2rem;
        margin: 0.3rem;
        color: #d6336c;
        text-decoration: none;
        font-size: 0.9rem;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    
    .source-badge:hover {
        background: linear-gradient(135deg, #fce4e9 0%, #f8c7d3 100%);
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(214, 51, 108, 0.2);
    }
    
    /* Text input - clean with pink accent */
    .stTextArea>div>div>textarea {
        background: white;
        border: 2px solid #fce4e9;
        border-radius: 10px;
        color: #333;
        font-size: 1.05rem;
        padding: 1rem;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    .stTextArea>div>div>textarea:focus {
        border-color: #e8527a;
        box-shadow: 0 0 0 3px rgba(232, 82, 122, 0.1);
    }
    
    /* Radio buttons - professional pink theme */
    .stRadio>div {
        background: white;
        border-radius: 10px;
        padding: 1.2rem;
        border: 2px solid #fce4e9;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    .stRadio>div>label>div[data-testid="stMarkdownContainer"]>p {
        color: #d6336c;
        font-weight: 600;
        font-size: 1.05rem;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #fff5f7 0%, #ffe8ed 100%);
        border-right: 3px solid #fce4e9;
    }
    
    section[data-testid="stSidebar"] h3 {
        color: #d6336c;
        font-weight: 700;
    }
    
    /* Info boxes in sidebar */
    .sidebar-info {
        background: white;
        border: 2px solid #fce4e9;
        border-radius: 10px;
        padding: 1.2rem;
        margin: 1rem 0;
        box-shadow: 0 2px 10px rgba(0, 0, 0, 0.05);
    }
    
    .sidebar-info h4 {
        color: #d6336c;
        margin-bottom: 0.8rem;
        font-weight: 700;
    }
    
    .sidebar-info p {
        color: #666;
        line-height: 1.6;
    }
    
    /* Expander (debug info) */
    .streamlit-expanderHeader {
        background: #fff5f7;
        border-radius: 8px;
        color: #d6336c;
        font-weight: 600;
    }
    
    /* Labels and text */
    label {
        color: #d6336c !important;
        font-weight: 600 !important;
    }
    
    /* Divider */
    hr {
        border: none;
        border-top: 2px solid #fce4e9;
        margin: 2rem 0;
    }
    
    /* Comparison mode headers */
    .comparison-header {
        text-align: center;
        padding: 0.75rem;
        border-radius: 10px 10px 0 0;
        font-weight: 700;
        font-size: 1.1rem;
        color: white;
        margin-top: 1rem;
    }
    
    /* Make comparison columns have slight gap */
    div[data-testid="column"] {
        padding: 0 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def vanilla_rag_answer(question: str) -> dict:
    # Convert informal queries to medical terms for better search
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    search_query = llm.invoke(f"""Convert this to a medical search term (1-3 words):
"{question}"
Return ONLY the search term, nothing else.""").content.strip()
    
    hits = search_medlineplus(search_query, max_results=3)
    if not hits:
        # Fallback to original question if refined search fails
        hits = search_medlineplus(question, max_results=3)
    
    if not hits:
        return {"answer": "No MedlinePlus results found.", "sources": []}
    
    pages = [fetch_medline_article(h["url"], max_chars=10000) for h in hits]
    
    all_chunks = []
    for p in pages:
        chunks = chunk_text(p["text"])
        for c in chunks[:6]:
            all_chunks.append({"text": c, "title": p["title"], "url": p["url"]})
        if len(all_chunks) >= 18:
            break
    
    top_chunks = keyword_rank_chunks(question, all_chunks, k=4)
    context = "\n\n".join([f"Source: {c['title']} ({c['url']})\nSnippet: {c['text']}" for c in top_chunks])
    
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    prompt = f"""Answer the healthcare question using ONLY the context.
If unsure, say so. Be clear and concise.
Add: "This is not medical advice."

QUESTION: {question}

CONTEXT: {context}
"""
    resp = llm.invoke(prompt)
    sources = list({c["url"] for c in top_chunks})
    return {"answer": resp.content, "sources": sources}

def agentic_rag_answer(question: str) -> dict:
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    
    plan = llm.invoke(f"""You are a medical search agent. Convert the user's question into 1-2 effective MedlinePlus search queries.
Use clear medical terms (e.g., "I can't breathe" → "shortness of breath" or "breathing problems").
Return ONLY the search queries, one per line. Maximum 2 queries.

User question: {question}

Search queries:""").content
    
    queries = [q.strip() for q in plan.splitlines() if q.strip()][:2] or [question]
    
    search_hits = []
    for q in queries:
        hits = search_medlineplus(q, max_results=5)
        search_hits.extend(hits)
    
    seen = set()
    uniq_hits = []
    for h in search_hits:
        if h["url"] not in seen:
            seen.add(h["url"])
            uniq_hits.append(h)
    
    if not uniq_hits:
        return {"answer": "No results found. This is not medical advice.", "sources": [], "debug": {"queries": queries}}
    
    options = "\n".join([f"{i+1}. {h['title']} | {h['url']}" for i, h in enumerate(uniq_hits[:10])])
    pick = llm.invoke(f"""Pick up to 2 URLs that best answer: {question}
Return ONLY the URLs, one per line.

Options:
{options}""").content
    
    urls = []
    for line in pick.splitlines():
        line = line.strip()
        if line.startswith("http"):
            urls.append(line)
        if len(urls) >= 2:
            break
    
    if not urls:
        urls = [h["url"] for h in uniq_hits[:2]]
    
    gathered_chunks = []
    for u in urls:
        page = fetch_medline_article(u, max_chars=8000)
        chunks = chunk_text(page["text"], chunk_size=900, chunk_overlap=100)[:6]
        for c in chunks:
            gathered_chunks.append({"text": c, "title": page["title"], "url": page["url"]})
    
    top_chunks = keyword_rank_chunks(question, gathered_chunks, k=5)
    context = "\n\n".join([f"Source: {c['title']} ({c['url']})\nSnippet: {c['text']}" for c in top_chunks])
    sources = list({c["url"] for c in top_chunks})
    
    final = llm.invoke(f"""Answer using ONLY the context.
If unsure, say so. Add: "This is not medical advice."
Then list sources.

Question: {question}

Context: {context}""").content
    
    return {"answer": final, "sources": sources, "debug": {"queries": queries, "picked_urls": urls}}

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# Header
st.markdown("""
<div style='text-align: center; padding: 2.5rem 0 1.5rem 0;'>
    <h1 style='font-size: 2.8rem; font-weight: 700; color: #2c3e50; margin: 0; letter-spacing: -0.5px;'>
        <span style='color: #d6336c;'>MedlinePlus</span> AI Assistant
    </h1>
    <div style='margin-top: 0.8rem; display: flex; align-items: center; justify-content: center; gap: 0.5rem;'>
        <span style='color: #7f8c8d; font-size: 1rem;'>🏥</span>
        <p style='color: #7f8c8d; font-size: 1rem; margin: 0;'>Powered by Advanced RAG Technology</p>
    </div>
</div>
""", unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    
    mode = st.radio(
        "Choose RAG Mode:",
        ["⚡ Vanilla RAG (Fast)", "🧠 Agentic RAG (Smart)", "📊 Compare Both"],
        help="Vanilla: Fixed pipeline, faster. Agentic: Adaptive, smarter. Compare: See both side-by-side!"
    )
    
    st.markdown("<div class='sidebar-info'>", unsafe_allow_html=True)
    st.markdown("#### 📋 Example Questions")
    
    examples = [
        "What is diabetes?",
        "How to manage high blood pressure?",
        "What are symptoms of asthma?",
        "Benefits of regular exercise"
    ]
    
    for example in examples:
        if st.button(example, key=example):
            st.session_state.current_question = example
    
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-info'>", unsafe_allow_html=True)
    st.markdown("#### 📖 Mode Guide")
    st.markdown("""
    **⚡ Vanilla RAG:**
    - Fixed search pipeline
    - Faster responses
    - Best for simple questions
    
    **🧠 Agentic RAG:**
    - AI chooses search strategy
    - Smarter article selection
    - Shows debug info
    - Better for complex queries
    
    **📊 Compare Both:**
    - See both responses side-by-side
    - Perfect for understanding differences
    - Shows how each approach works
    """)
    st.markdown("</div>", unsafe_allow_html=True)
    
    st.markdown("<div class='sidebar-info'>", unsafe_allow_html=True)
    st.markdown("#### ⚕️ Disclaimer")
    st.markdown("This tool is for informational purposes only. Always consult healthcare professionals for medical advice.")
    st.markdown("</div>", unsafe_allow_html=True)
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

# Main chat area
st.markdown("---")

# Display chat messages
for msg in st.session_state.messages:
    if msg["role"] == "user":
        st.markdown(f"<div class='user-message'>👤 **You:** {msg['content']}</div>", unsafe_allow_html=True)
    elif msg.get("comparison"):
        # Comparison mode - show both responses side by side
        st.markdown("<h3 style='text-align: center; color: #d6336c; margin: 2rem 0 1rem 0;'>📊 Comparison Results</h3>", unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("<div style='text-align: center; background: linear-gradient(135deg, #e8527a 0%, #d6336c 100%); color: white; padding: 0.5rem; border-radius: 10px 10px 0 0; font-weight: 600;'>⚡ Vanilla RAG</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='ai-message'>{msg['vanilla']['answer']}</div>", unsafe_allow_html=True)
            if msg['vanilla'].get("sources"):
                st.markdown("**📚 Sources:**")
                for source in msg['vanilla']["sources"]:
                    short_name = source.split('/')[-1].replace('.html', '').replace('-', ' ').title()
                    if not short_name:
                        short_name = "Article"
                    st.markdown(f"<a href='{source}' target='_blank' class='source-badge'>🔗 {short_name[:25]}</a>", unsafe_allow_html=True)
        
        with col2:
            st.markdown("<div style='text-align: center; background: linear-gradient(135deg, #d6336c 0%, #c02d61 100%); color: white; padding: 0.5rem; border-radius: 10px 10px 0 0; font-weight: 600;'>🧠 Agentic RAG</div>", unsafe_allow_html=True)
            st.markdown(f"<div class='ai-message'>{msg['agentic']['answer']}</div>", unsafe_allow_html=True)
            if msg['agentic'].get("sources"):
                st.markdown("**📚 Sources:**")
                for source in msg['agentic']["sources"]:
                    short_name = source.split('/')[-1].replace('.html', '').replace('-', ' ').title()
                    if not short_name:
                        short_name = "Article"
                    st.markdown(f"<a href='{source}' target='_blank' class='source-badge'>🔗 {short_name[:25]}</a>", unsafe_allow_html=True)
            if msg['agentic'].get("debug"):
                with st.expander("🔍 Agent Debug Info"):
                    st.markdown("##### 🔎 Search Queries:")
                    for i, query in enumerate(msg['agentic']["debug"].get("queries", []), 1):
                        st.markdown(f"`{i}.` **{query}**")
                    if msg['agentic']["debug"].get("picked_urls"):
                        st.markdown("##### 📄 Articles Selected:")
                        for i, url in enumerate(msg['agentic']["debug"]["picked_urls"], 1):
                            st.markdown(f"`{i}.` {url}")
    else:
        # Regular single mode response
        mode_name = msg.get("mode", "MedlinePlus AI")
        icon = "⚡" if "Vanilla" in mode_name else "🧠"
        st.markdown(f"<div class='ai-message'>{icon} **{mode_name}:**\n\n{msg['content']}</div>", unsafe_allow_html=True)
        if msg.get("sources"):
            st.markdown("**📚 Sources:**")
            cols = st.columns(len(msg["sources"]) if len(msg["sources"]) <= 3 else 3)
            for idx, source in enumerate(msg["sources"]):
                col_idx = idx % 3
                with cols[col_idx]:
                    # Extract a short name from URL
                    short_name = source.split('/')[-1].replace('.html', '').replace('-', ' ').title()
                    if not short_name:
                        short_name = "Article"
                    st.markdown(f"""
                    <a href='{source}' target='_blank' class='source-badge'>
                        🔗 {short_name[:30]}
                    </a>
                    """, unsafe_allow_html=True)
        if msg.get("debug"):
            with st.expander("🔍 Agent Debug Info"):
                st.markdown("##### 🔎 Search Queries the Agent Used:")
                for i, query in enumerate(msg["debug"].get("queries", []), 1):
                    st.markdown(f"`{i}.` **{query}**")
                
                if msg["debug"].get("picked_urls"):
                    st.markdown("##### 📄 Articles the Agent Chose to Read:")
                    st.markdown(f"*Agent selected {len(msg['debug']['picked_urls'])} article(s) from search results*")
                    for i, url in enumerate(msg["debug"]["picked_urls"], 1):
                        st.markdown(f"`{i}.` {url}")

# Input area
st.markdown("---")
col1, col2 = st.columns([4, 1])

with col1:
    question = st.text_area(
        "Ask your health question:",
        value=st.session_state.get("current_question", ""),
        height=100,
        placeholder="Type your healthcare question here...",
        key="question_input"
    )

with col2:
    st.markdown("<br>", unsafe_allow_html=True)
    ask_button = st.button("🚀 Ask", use_container_width=True)

# Handle question submission
if ask_button and question:
    # Clear the prefilled question
    if "current_question" in st.session_state:
        del st.session_state.current_question
    
    # Add user message
    st.session_state.messages.append({"role": "user", "content": question})
    
    # Get answer based on mode
    with st.spinner("🔍 Searching medical information..."):
        try:
            if "Compare" in mode:
                # Comparison mode - run both
                vanilla_result = vanilla_rag_answer(question)
                agentic_result = agentic_rag_answer(question)
                
                # Add comparison message
                st.session_state.messages.append({
                    "role": "assistant",
                    "comparison": True,
                    "vanilla": vanilla_result,
                    "agentic": agentic_result
                })
            elif "Vanilla" in mode:
                result = vanilla_rag_answer(question)
                st.session_state.messages.append({
                    "role": "assistant",
                    "mode": "Vanilla RAG",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "debug": result.get("debug")
                })
            else:  # Agentic
                result = agentic_rag_answer(question)
                st.session_state.messages.append({
                    "role": "assistant",
                    "mode": "Agentic RAG",
                    "content": result["answer"],
                    "sources": result["sources"],
                    "debug": result.get("debug")
                })
        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
    
    st.rerun()

# Show empty state if no messages
if not st.session_state.messages:
    st.markdown("""
    <div style='background: white; border: 3px solid #e8527a; border-radius: 12px; padding: 3rem; margin: 2rem auto; max-width: 700px; text-align: center; box-shadow: 0 8px 30px rgba(214, 51, 108, 0.15);'>
        <h2 style='background: linear-gradient(135deg, #d6336c 0%, #e8527a 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 2.5rem; margin-bottom: 1rem;'>Welcome 🏥</h2>
        <p style='color: #666; font-size: 1.2rem; line-height: 1.8;'>Ask a healthcare question or click an example on the left to get started.</p>
        <p style='color: #666; font-size: 1.1rem; margin-top: 1rem;'>Choose your RAG mode and let AI find trusted medical information for you.</p>
    </div>
    """, unsafe_allow_html=True)