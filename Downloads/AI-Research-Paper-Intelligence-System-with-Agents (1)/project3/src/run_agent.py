"""
run_agent.py
--------------
Command-line entry point for the Agentic Research Assistant.

Usage:
    python src/run_agent.py "attention mechanisms in NLP"

Generates a Markdown literature review and saves it to
`data/agent_report_<topic>.md`.
"""

import sys
import os
import re

from search_engine import PaperSearchEngine
from agents.orchestrator import ResearchAgent


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def main():
    if len(sys.argv) < 2:
        print('Usage: python src/run_agent.py "your broad research topic"')
        sys.exit(1)

    topic = " ".join(sys.argv[1:])

    print("Loading search engine (this loads the embedding, summarization, and keyword models)...")
    engine = PaperSearchEngine()

    agent = ResearchAgent(engine)
    report = agent.run(topic)

    out_dir = os.path.join(os.path.dirname(__file__), "..", "data")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"agent_report_{slugify(topic)}.md")

    with open(out_path, "w") as f:
        f.write(report)

    print(f"\nReport saved to: {out_path}\n")
    print("=" * 70)
    print(report)


if __name__ == "__main__":
    main()
