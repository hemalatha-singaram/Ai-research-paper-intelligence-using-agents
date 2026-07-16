"""
planner_agent.py
------------------
The "brain" that turns a broad research topic into a set of focused,
searchable sub-questions.

Uses `google/flan-t5-small` -- a small, free, instruction-tuned model that
runs comfortably on CPU with no API key required. If the model can't be
loaded (no internet / first-time download fails), we fall back to a
template-based decomposition so the agent still works offline.
"""

from typing import List

FALLBACK_TEMPLATES = [
    "recent advances in {topic}",
    "key challenges and limitations in {topic}",
    "real-world applications of {topic}",
    "{topic} compared to traditional approaches",
    "open research problems in {topic}",
]


class PlannerAgent:
    """
    Decomposes a broad research topic into several focused sub-queries that
    are each individually well-suited to semantic search over the paper
    corpus.
    """

    def __init__(self, use_llm: bool = True):
        self.model = None
        self.tokenizer = None
        self.use_llm = use_llm

        if use_llm:
            try:
                from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
                print("Loading planner LLM: google/flan-t5-small ...")
                self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
                self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")
            except Exception as e:
                print(f"Could not load flan-t5-small ({e}). Falling back to templates.")
                self.model = None

    def _llm_decompose(self, topic: str, n: int) -> List[str]:
        prompt = (
            f"List {n} specific, focused research search queries about the topic: "
            f"\"{topic}\". Each query should explore a different angle "
            f"(e.g. applications, challenges, recent methods, comparisons). "
            f"Return them as a comma-separated list."
        )
        inputs = self.tokenizer(prompt, return_tensors="pt")
        outputs = self.model.generate(**inputs, max_new_tokens=100)
        text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)

        # flan-t5-small is tiny and occasionally returns messy output --
        # split defensively on commas/newlines/semicolons and clean up.
        raw_parts = [p.strip(" .") for p in text.replace("\n", ",").replace(";", ",").split(",")]
        sub_queries = [p for p in raw_parts if len(p) > 8]
        return sub_queries[:n] if sub_queries else []

    def _template_decompose(self, topic: str, n: int) -> List[str]:
        return [t.format(topic=topic) for t in FALLBACK_TEMPLATES[:n]]

    def plan(self, topic: str, n: int = 5) -> List[str]:
        """
        Return up to `n` focused sub-queries for the given broad topic.
        Always guarantees at least one usable query (falls back to the
        original topic itself if everything else fails).
        """
        sub_queries: List[str] = []

        if self.model is not None:
            sub_queries = self._llm_decompose(topic, n)

        if not sub_queries:
            sub_queries = self._template_decompose(topic, n)

        if not sub_queries:
            sub_queries = [topic]

        return sub_queries

    def expand(self, topic: str, existing: List[str], n: int = 2) -> List[str]:
        """
        Generate a small number of *additional* sub-queries, used when the
        orchestrator decides coverage isn't yet sufficient. Filters out
        anything too similar to what's already been asked.
        """
        candidates = self.plan(topic, n=n + len(existing))
        new_ones = [c for c in candidates if c.lower() not in {e.lower() for e in existing}]
        return new_ones[:n] if new_ones else []
