"""
analyst_agent.py
------------------
Turns a raw pile of retrieved papers into structured insight:
- a synthesized summary per sub-topic (using the existing BART summarizer)
- the common keyword themes running across ALL sub-topics (signals a
  well-established research direction)
- keywords unique to only one sub-topic (signals a narrower / more novel
  niche worth flagging as a potential research gap)
"""

from collections import Counter
from typing import List, Dict


class AnalystAgent:
    """
    Given the papers retrieved for each sub-query, produces:
      1. a short synthesized narrative per sub-topic
      2. a cross-cutting theme analysis (common vs. niche keywords)
    Reuses the same summarizer / keyword extractor already loaded by the
    PaperSearchEngine so no extra models need to be loaded twice.
    """

    def __init__(self, search_engine):
        self.engine = search_engine

    def synthesize_subtopic(self, sub_query: str, papers: List[dict]) -> Dict:
        """Summarize + extract keywords for one sub-topic's papers."""
        if not papers:
            return {
                "sub_query": sub_query,
                "synthesis": "No new papers found for this angle.",
                "keywords": [],
                "papers": [],
            }

        # Concatenate the top abstracts into one block so the summarizer
        # produces a synthesis ACROSS papers, not just one paper's summary.
        combined_text = " ".join(p["abstract"] for p in papers[:3])[:2000]

        try:
            synthesis = self.engine.summarize(combined_text, max_length=100, min_length=30)
        except Exception:
            synthesis = combined_text[:200] + "..."

        try:
            keywords = self.engine.extract_keywords(combined_text, top_n=6)
        except Exception:
            keywords = []

        return {
            "sub_query": sub_query,
            "synthesis": synthesis,
            "keywords": [kw for kw, _ in keywords],
            "papers": [{"title": p["title"], "score": p["score"]} for p in papers],
        }

    def cross_cutting_themes(self, subtopic_results: List[Dict]) -> Dict:
        """
        Look at keyword sets across every sub-topic to spot:
        - COMMON themes: keywords appearing in 2+ sub-topics -> the field's
          established, well-covered ideas
        - NICHE / GAP signals: keywords appearing in only 1 sub-topic ->
          potential under-explored angles worth digging into further
        """
        keyword_counter = Counter()
        keyword_to_subtopics = {}

        for result in subtopic_results:
            for kw in result["keywords"]:
                kw_norm = kw.lower().strip()
                keyword_counter[kw_norm] += 1
                keyword_to_subtopics.setdefault(kw_norm, set()).add(result["sub_query"])

        common_themes = [kw for kw, count in keyword_counter.items() if count >= 2]
        niche_signals = [kw for kw, count in keyword_counter.items() if count == 1]

        return {
            "common_themes": common_themes,
            "niche_signals": niche_signals[:10],  # cap for readability
        }
