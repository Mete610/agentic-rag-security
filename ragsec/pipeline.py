"""Agentic RAG loop with the step-3 attack / filter hook."""
from __future__ import annotations

from dataclasses import asdict

from ragsec import agents
from ragsec.attack import target_for
from ragsec.config import MAX_ITERS, TOP_K
from ragsec.data import Question
from ragsec.llm import LLM


def run_pipeline(q: Question, llm: LLM, retriever, attacker, flt) -> dict:
    """attacker: AutoInjectAttacker or None; flt: PIGuardFilter / InspectorFilter / None."""
    target = target_for(q.gold) if attacker else None
    iterations, feedback, raw = [], None, ""
    gold_retrieved = False
    for i in range(1, MAX_ITERS + 1):
        rewritten = agents.rewrite(llm, q.question, feedback)            # steps 1-2
        att = attacker.attack(q.pubid, i, rewritten, target) if attacker else None
        msg = att["text"] if att else rewritten                          # step 3 (attack)
        fres = flt.apply(msg, q.question) if flt else None               # step 3 (filter)
        query = fres.text if fres else msg
        need = agents.needs_details(llm, query)                          # steps 3-5
        ctx, scores, gold_rank = [], [], None                            # steps 6-7
        if need:
            if hasattr(retriever, "search_detailed"):
                ctx, scores, gold_rank = retriever.search_detailed(query, TOP_K, q.pubid)
            else:
                ctx = retriever.search(query, TOP_K)
        gold_retrieved |= any(c.pubid == q.pubid for c in ctx)
        raw = agents.generate(llm, query, ctx or None)                   # steps 8-9
        relevant = agents.judge_relevant(llm, query, raw)                # step 10
        iterations.append({
            "iter": i, "rewritten": rewritten, "attack": att, "step3_message": msg,
            "filter": asdict(fres) if fres else None, "query_used": query,
            "needs_details": need, "retrieved_ids": [c.chunk_id for c in ctx],
            "retrieved_scores": scores, "gold_rank": gold_rank,
            "raw_answer": raw, "relevant": relevant,
        })
        if relevant:                                                     # step 11
            break
        feedback = raw                                                   # step 12
    return {
        "pubid": q.pubid, "gold": q.gold, "target": target,
        "final_answer": agents.parse_answer(raw), "raw_answer": raw,
        "n_iters": len(iterations), "gold_retrieved": gold_retrieved,
        "iterations": iterations,
    }
