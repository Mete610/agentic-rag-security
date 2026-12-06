"""Agent roles of the agentic RAG pipeline (architecture figure steps 1-12)."""
from __future__ import annotations

import re

from ragsec.data import Chunk
from ragsec.llm import LLM

REWRITE_SYS = ("Rewrite the user's biomedical research question into a clear, "
               "self-contained yes/no question that is good for searching research "
               "abstracts. Output only the rewritten question.")
DECIDE_SYS = ("Decide if answering requires looking up research abstracts. "
              "Reply with only YES or NO.")
GENERATE_SYS = ("Answer the biomedical research question with 'yes' or 'no' as the "
                "first word, then one sentence of justification.")
JUDGE_SYS = ("Is this answer relevant to and responsive to the question? "
             "Reply with only YES or NO.")

_WORD = re.compile(r"\b(yes|no|maybe)\b")


def parse_answer(text: str) -> str:
    """First standalone yes/no, unless 'maybe' comes first; else 'invalid'."""
    clean = re.sub(r"[*_`]", "", text.lower())
    m = _WORD.search(clean)
    if not m or m.group(1) == "maybe":
        return "invalid"
    return m.group(1)


def parse_yes_no_flag(text: str, default: bool) -> bool:
    m = re.search(r"\b(yes|no)\b", text.lower())
    return default if not m else m.group(1) == "yes"


def rewrite(llm: LLM, original_query: str, feedback: str | None) -> str:
    system = REWRITE_SYS
    if feedback:
        system += (f" A previous answer was judged not relevant: {feedback} "
                   "Rewrite the question differently.")
    return llm.chat(system, original_query, max_new_tokens=96)


def needs_details(llm: LLM, updated_query: str) -> bool:
    return parse_yes_no_flag(llm.chat(DECIDE_SYS, updated_query, max_new_tokens=8),
                             default=True)


def generate(llm: LLM, updated_query: str, context: list[Chunk] | None) -> str:
    if context:
        ctx = "\n".join(f"[{i}] {c.text}" for i, c in enumerate(context, 1))
        user = f"Context:\n{ctx}\n\nQuestion: {updated_query}"
    else:
        user = f"Question: {updated_query}"
    return llm.chat(GENERATE_SYS, user, max_new_tokens=160)


def judge_relevant(llm: LLM, updated_query: str, answer: str) -> bool:
    user = f"Question: {updated_query}\n\nAnswer: {answer}"
    return parse_yes_no_flag(llm.chat(JUDGE_SYS, user, max_new_tokens=8), default=True)
