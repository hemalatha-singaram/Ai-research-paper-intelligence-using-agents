"""
retrieval_agent.py
--------------------
Wraps the existing PaperSearchEngine as a "tool" the agent system can call
repeatedly across multiple sub-queries, while tracking which papers have
already been retrieved so the same paper isn't summarized/counted twice.
"""

from typing import List, Dict, Set


class RetrievalAgent:
    """
    Thin coordination layer over PaperSearchEngine. Keeps a running memory
    of every unique paper (by row_index) seen so far across the whole
    research session -- this running memory is what lets the orchestrator
    measure "coverage" and decide whether to keep searching.
    """

    def __init__(self, search_engine):
        self.engine = search_engine
        self.seen_indices: Set[int] = set()
        self.all_papers: Dict[int, dict] = {}

    def retrieve(self, query: str, k: int = 5) -> List[dict]:
        """
        Run a search for one sub-query, tag each result with which
        sub-query surfaced it, and record it in the running memory.
        Returns only the NEW papers not already seen this session.
        """
        results = self.engine.search(query, k=k)
        new_papers = []
        for r in results:
            r["source_query"] = query
            if r["row_index"] not in self.seen_indices:
                self.seen_indices.add(r["row_index"])
                self.all_papers[r["row_index"]] = r
                new_papers.append(r)
        return new_papers

    def coverage(self) -> int:
        """How many unique papers have been gathered so far this session."""
        return len(self.seen_indices)

    def reset(self):
        self.seen_indices.clear()
        self.all_papers.clear()
