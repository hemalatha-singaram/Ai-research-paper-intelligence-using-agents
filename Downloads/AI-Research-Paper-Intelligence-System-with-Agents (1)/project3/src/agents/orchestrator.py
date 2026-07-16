"""
orchestrator.py
------------------
The ResearchAgent ties every specialized agent together into one autonomous
pipeline:

    Planner -> Retriever -> [coverage check -> Planner again if needed]
             -> Analyst -> Writer

The "coverage check" loop is what makes this agentic rather than a fixed
script: the system decides for itself, based on how many unique papers it
has actually found, whether to generate more search angles before moving
on to synthesis.

Usage:
    from agents.orchestrator import ResearchAgent
    from search_engine import PaperSearchEngine

    engine = PaperSearchEngine()
    agent = ResearchAgent(engine)
    report_markdown = agent.run("attention mechanisms in NLP")
"""

from .planner_agent import PlannerAgent
from .retrieval_agent import RetrievalAgent
from .analyst_agent import AnalystAgent
from .writer_agent import WriterAgent


class ResearchAgent:
    """
    Autonomous multi-agent research assistant. Coordinates planning,
    retrieval, analysis, and report writing to turn one broad topic into a
    structured literature review with minimal human input.
    """

    def __init__(self, search_engine, use_llm_planner: bool = True, min_coverage: int = 10, max_rounds: int = 3):
        self.planner = PlannerAgent(use_llm=use_llm_planner)
        self.retriever = RetrievalAgent(search_engine)
        self.analyst = AnalystAgent(search_engine)
        self.writer = WriterAgent()

        # Coverage target: how many unique papers we'd like to have found
        # before we're satisfied the topic has been explored well enough.
        self.min_coverage = min_coverage
        self.max_rounds = max_rounds

    def run(self, topic: str, papers_per_query: int = 4, verbose: bool = True) -> str:
        self.retriever.reset()

        # --- Step 1: Plan ---
        sub_queries = self.planner.plan(topic, n=5)
        if verbose:
            print(f"[Planner] Broke '{topic}' into {len(sub_queries)} angles:")
            for q in sub_queries:
                print(f"  - {q}")

        subtopic_results = []
        asked_queries = []
        rounds = 0

        # --- Step 2: Retrieve, with an autonomous "do we need more?" loop ---
        while rounds < self.max_rounds:
            for query in sub_queries:
                if query in asked_queries:
                    continue
                asked_queries.append(query)

                if verbose:
                    print(f"[Retriever] Searching: '{query}'")
                new_papers = self.retriever.retrieve(query, k=papers_per_query)

                if verbose:
                    print(f"[Analyst] Synthesizing {len(new_papers)} new paper(s) for '{query}'")
                result = self.analyst.synthesize_subtopic(query, new_papers)
                subtopic_results.append(result)

            rounds += 1

            # --- Decision point: has enough ground been covered? ---
            coverage = self.retriever.coverage()
            if verbose:
                print(f"[Orchestrator] Coverage so far: {coverage} unique papers (target: {self.min_coverage})")

            if coverage >= self.min_coverage or rounds >= self.max_rounds:
                break

            # Not enough coverage yet -- ask the planner for more angles.
            more_queries = self.planner.expand(topic, existing=asked_queries, n=2)
            if not more_queries:
                if verbose:
                    print("[Orchestrator] Planner has no new angles to offer. Stopping.")
                break

            if verbose:
                print(f"[Orchestrator] Coverage too low. Expanding with: {more_queries}")
            sub_queries = more_queries

        # --- Step 3: Cross-cutting theme analysis ---
        theme_analysis = self.analyst.cross_cutting_themes(subtopic_results)

        # --- Step 4: Write the final report ---
        report = self.writer.write_report(
            topic=topic,
            subtopic_results=subtopic_results,
            theme_analysis=theme_analysis,
            total_papers_reviewed=self.retriever.coverage(),
        )

        return report
