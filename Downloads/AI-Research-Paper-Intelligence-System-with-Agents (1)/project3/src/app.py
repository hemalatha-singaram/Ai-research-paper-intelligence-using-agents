"""
app.py
------
Streamlit front-end for the AI Research Paper Intelligence System.

Two modes:
  - Search: single-query semantic search with summaries + keywords
  - Research Agent: give it a broad topic, it autonomously plans multiple
    search angles, gathers papers, and writes a literature-review report

Run with:
    streamlit run src/app.py
"""

import streamlit as st
from search_engine import PaperSearchEngine
from agents.orchestrator import ResearchAgent

st.set_page_config(
    page_title="AI Research Paper Intelligence System",
    page_icon="📚",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading models and index (first run only)...")
def get_engine():
    return PaperSearchEngine()


# ---------------------------------------------------------------------- #
# Header
# ---------------------------------------------------------------------- #
st.title("📚 AI Research Paper Intelligence System")
st.caption(
    "Semantic search over 50,000 ArXiv Machine Learning papers — "
    "powered by Sentence-Transformers, FAISS, BART and KeyBERT."
)

tab_search, tab_agent = st.tabs(["🔍 Search", "🤖 Research Agent"])

# ======================================================================== #
# TAB 1: Single-query semantic search (Project 2)
# ======================================================================== #
with tab_search:
    with st.sidebar:
        st.header("⚙️ Search Settings")
        top_k = st.slider("Number of results", min_value=1, max_value=10, value=5)
        show_summary = st.checkbox("Generate AI summary", value=True)
        show_keywords = st.checkbox("Extract keywords", value=True)
        st.markdown("---")
        st.markdown(
            "**How search works**\n\n"
            "1. Your query is embedded with `all-MiniLM-L6-v2`\n"
            "2. FAISS finds the closest papers by cosine similarity\n"
            "3. BART summarizes each abstract\n"
            "4. KeyBERT extracts the key phrases"
        )

    query = st.text_input(
        "🔍 Search research papers",
        placeholder="e.g. deep learning for medical image analysis",
    )

    search_clicked = st.button("Search", type="primary")

    if search_clicked and query.strip():
        engine = get_engine()
        with st.spinner("Searching and analyzing papers..."):
            results = engine.search(query, k=top_k)
            for r in results:
                if show_summary:
                    r["summary"] = engine.summarize(r["abstract"])
                if show_keywords:
                    r["keywords"] = engine.extract_keywords(r["abstract"])

        st.success(f"Found {len(results)} relevant papers")

        for r in results:
            with st.container(border=True):
                col1, col2 = st.columns([5, 1])
                with col1:
                    st.subheader(f"{r['rank']}. {r['title']}")
                with col2:
                    st.metric("Similarity", f"{r['score']:.2f}")

                if show_summary and "summary" in r:
                    st.markdown(f"**🧠 AI Summary:** {r['summary']}")

                with st.expander("View full abstract"):
                    st.write(r["abstract"])

                if show_keywords and "keywords" in r:
                    kw_tags = "  ".join(
                        f"`{kw}` ({score:.2f})" for kw, score in r["keywords"]
                    )
                    st.markdown(f"**🏷️ Keywords:** {kw_tags}")

    elif search_clicked:
        st.warning("Please enter a search query.")
    else:
        st.info("Enter a query above and click **Search** to explore the paper database.")

# ======================================================================== #
# TAB 2: Autonomous Research Agent (Project 3)
# ======================================================================== #
with tab_agent:
    st.markdown(
        "Give the agent a **broad** research topic. It will autonomously break it "
        "into multiple focused angles, search the corpus for each, check whether "
        "it's found enough ground to cover the topic, and write a structured "
        "literature-review report."
    )

    with st.expander("ℹ️ How the agent works"):
        st.markdown(
            "1. **Planner Agent** — breaks your topic into ~5 focused sub-queries "
            "(using a small local LLM, `flan-t5-small`)\n"
            "2. **Retrieval Agent** — searches the FAISS index for each sub-query, "
            "tracking unique papers found\n"
            "3. **Orchestrator** — checks paper coverage; if too low, asks the "
            "Planner for more angles (autonomous decision loop)\n"
            "4. **Analyst Agent** — synthesizes findings per angle and detects "
            "cross-cutting themes vs. niche/gap signals\n"
            "5. **Writer Agent** — compiles everything into a Markdown report"
        )

    topic = st.text_input(
        "🎯 Broad research topic",
        placeholder="e.g. attention mechanisms in NLP",
        key="agent_topic",
    )

    col1, col2 = st.columns(2)
    with col1:
        min_coverage = st.slider("Target unique papers", 5, 30, 10)
    with col2:
        papers_per_query = st.slider("Papers per search angle", 2, 8, 4)

    run_clicked = st.button("Run Research Agent", type="primary")

    if run_clicked and topic.strip():
        engine = get_engine()
        agent = ResearchAgent(engine, min_coverage=min_coverage)

        with st.spinner("Agent is planning, searching, and synthesizing... this can take a minute."):
            report = agent.run(topic, papers_per_query=papers_per_query, verbose=False)

        st.success("Report generated!")
        st.markdown(report)
        st.download_button(
            "⬇️ Download report as Markdown",
            data=report,
            file_name=f"agent_report_{topic.replace(' ', '_')}.md",
            mime="text/markdown",
        )

    elif run_clicked:
        st.warning("Please enter a research topic.")
    else:
        st.info("Enter a broad topic above and click **Run Research Agent**.")
