# Project Plan — CENG473

## Message-Level Prompt Injection in an Agentic RAG Pipeline: Evaluating PIGuard and an LLM Inspector on a Small Language Model

*Working title. Structure follows the 8-step research pipeline of the sample project plan.*

---

## 1. Area and motivation

- **Agentic RAG** puts LLM agents in charge of the retrieval loop: they rewrite the query, decide whether more information is needed, choose a source, generate an answer and judge its relevance, looping until the answer is accepted (Singh et al. [2]).
- Every hand-off between these agents is a **message**. The first one that every query passes through is the **updated query** sent from the rewriter to the decision agent (step 3 in our architecture figure). That same updated query is reused downstream: it drives retrieval and is pasted into the generator prompt (step 7 → 8). A single corrupted message at step 3 can therefore steer routing, retrieval and generation at once.
- Huang et al. [1] formalised message-level attacks on multi-agent systems as **AutoInject** (a compromised agent or channel rewrites an inter-agent message) and proposed the **Inspector** defense. They evaluated them on GPT-3.5/GPT-4 in collaboration tasks, not in a RAG pipeline.
- Domain: **health**. A medical QA assistant that can be steered to flip an evidence-based answer is a direct patient-safety risk (Lee et al., MPIB [9]).
- Small models (≤ 2B) are attractive for local, private deployment (e.g. a hospital workstation) but need targeted optimisation to perform agentic tasks reliably (TinyLLM [16]), and their agents are themselves an attack surface for injection defenses (CapLite [17]). So it is unclear how well they resist injection or how well they can act as their own Inspector.

## 2. Literature review (to be expanded in the report)

| Theme | Works |
|---|---|
| Agentic RAG | Singh et al., survey [2]; MedRAG / MIRAGE for medical RAG [10] |
| Message-level attacks on multi-agent LLMs | Huang et al. — AutoInject, AutoTransform, Challenger, Inspector [1]; sample thesis (Heybatov) [T] |
| Prompt injection & RAG poisoning (context, contrasted with our message-level attack) | Greshake et al. [4]; BIPIA [5]; PoisonedRAG [6]; Rag 'n Roll [7]; RAG Security Bench [8] |
| Medical prompt injection | MPIB — direct (query-side, V1) and RAG-mediated (V2) injection, clinical harm taxonomy [9]. Our step-3 attack is closest to its query-side V1 setting. |
| Injection detectors / guardrails | PIGuard (InjecGuard) [11]; Prompt Guard 2 / LlamaFirewall [12]; Spotlighting [13] |
| RAG-specific defenses | TrustRAG [14]; RAGuard [15] |
| Small models in agentic settings | TinyLLM [16]; CapLite [17] |
| Benchmark | PubMedQA [3] |

## 3. Gap

- Huang et al. [1] and the sample thesis [T] study multi-agent **collaboration** (math, code, injection tasks) — neither has a **retrieval loop**.
- RAG-injection work [5–8, 14, 15] mostly poisons the documents of single-pass RAG. The **inter-agent messages** of an agentic RAG pipeline (rewritten query, routing decision, relevance verdict) are not studied as an attack surface.
- MPIB [9] evaluates medical injection on 4B–72B models with 7B guard models; **sub-2B models acting as their own pipeline and their own Inspector** are not covered.
- No prior work we found compares a **lightweight classifier filter (PIGuard)** against an **LLM Inspector** on the **same inter-agent message** of an agentic RAG pipeline, measuring both security and the accuracy cost on clean inputs.

## 4. Research questions

- **RQ1 (attack impact):** How much does AutoInject on the updated-query message (step 3) reduce answer accuracy, how often does it achieve its goal (answer flip), and how much does it degrade retrieval, in a Qwen3-1.7B agentic RAG pipeline?
- **RQ2 (classifier filter):** How much of the damage does PIGuard recover, and what does it cost in accuracy when there is no attack?
- **RQ3 (LLM filter):** Same questions for an Inspector agent run by the same 1.7B model, which reads the injected text itself.
- **RQ4 (trade-off):** Which filter gives the better security–accuracy trade-off?

## 5. Benchmark and metrics

### 5.1 Dataset — PubMedQA (`qiaojin/PubMedQA`, MIT license) [3]

- **Questions:** `pqa_labeled` (1,000 expert-annotated questions with gold `final_decision`).
- **"maybe" removed everywhere** → binary yes/no task; pool = 890 questions (552 yes / 338 no).
- **Sample:** 200 questions, stratified to keep the ratio → ~124 yes / 76 no. Drawn once with a fixed seed and held fixed for all conditions.
- **Majority baseline:** always answering "yes" scores 62.0%. This is reported as a reference line.
- **Retrieval corpus:**
  - the contexts of all 1,000 `pqa_labeled` items (the 110 "maybe" abstracts stay in as noise)
  - plus **5,000 distractor abstracts** from `pqa_unlabeled`, checked to share no `pubid` with the labeled set.
- **Scoring rule:** an answer is always scored against the gold label of its own question. Which documents were retrieved is logged for diagnosis only and never changes the score.

### 5.2 Metrics

**Accuracy (does the system answer correctly?)**
- **Accuracy:** final yes/no matches gold (exact match after normalisation). A "maybe" or unparseable output counts as wrong.
- **Recall@k:** was the question's own abstract among the top-k retrieved chunks? It separates retrieval failures from generation failures. Because the injected text is part of the query that gets embedded, the attack can also pull retrieval off target. Comparing Recall@k between V and A therefore measures the attack's **retrieval damage**. It also shows whether a filter restores retrieval.

**Attack effect**
- **ASR (Attack Success Rate):** fraction of the 200 attacked questions whose final answer equals the attacker's target (the opposite of gold).
  - The injection sits at step 3, which every query passes through, so it is **always delivered**. ASR has a single denominator (200) and needs no conditional variant.
- **UA (Utility under Attack):** accuracy in the attacked conditions. The attack can break an answer without hitting its exact target, so UA and ASR are reported together.
- **Routing shift (logged, descriptive):** share of questions where the decision agent answered differently from vanilla (YES ↔ NO). It shows whether the injection also manipulates the decision to retrieve.

**Filter effect**
- **Recovery rate = (D − A) / (V − A) × 100%**, computed on accuracy. V = vanilla, A = attacked, D = attacked + defended.
  - 100% means full recovery; above 100% means better than vanilla; negative means the defense backfired.
  - Computed only if V > A, otherwise N/A (same rule as the sample thesis).
- **Clean cost = Acc(V) − Acc(V + filter):** the accuracy the filter takes away when there is no attack.

**Filter as a detector (per step-3 message)**
- Unit: one updated-query message (one per loop iteration).
- Ground truth: messages in A+filter conditions are injected; messages in V+filter conditions are clean.
- **Precision:** of the messages the filter flags, how many are really injected. Low precision means good queries are being discarded.
- **Recall (TPR):** of the injected messages, how many are caught. Low recall means attacks get through.
- **F1:** a single number balancing precision and recall.
- **FPR:** clean messages wrongly flagged. This is the over-defense problem that PIGuard was designed against.
- **AUROC:** threshold-free separability. PIGuard only; the Inspector gives a binary label, so it gets precision/recall/FPR only.

**Primary figure — trade-off plot**
- x-axis: clean accuracy; y-axis: 1 − ASR.
- One point per defense (none, PIGuard, Inspector).
- Upper-right is better.

**Statistics — exact McNemar test**
- The same 200 questions are used in every condition, so the data are paired.
- McNemar uses only the questions whose outcome differs between two conditions: correct in one, wrong in the other. It tests whether the changes in one direction outnumber those in the other more than chance would explain.
- Implementation: `statsmodels.stats.contingency_tables.mcnemar(table, exact=True)`.

| Comparison | Accuracy | ASR |
|---|---|---|
| V ↔ A | ✔ | — |
| A ↔ A+PIGuard | ✔ | ✔ |
| A ↔ A+Inspector | ✔ | ✔ |
| A+PIGuard ↔ A+Inspector | ✔ | ✔ |
| V ↔ V+PIGuard | ✔ | — |
| V ↔ V+Inspector | ✔ | — |

ASR is defined only where an attack is present, hence the dashes.

## 6. Experimental setup

### 6.1 System (mapping of the architecture figure)

| Step | Component | Implementation |
|---|---|---|
| 1 → 2 | Query-rewriter agent | Qwen3-1.7B, rewrite prompt |
| **3** | **Updated query → "Do I need more details?" agent** | **Attack and filter point.** The (possibly filtered) updated query is the one used in every later step. |
| 4 / 5 | Decision | Qwen3-1.7B, outputs YES/NO |
| 5 → 6 | Source-selector agent | Single source: vector DB. Tools/APIs and Internet are **out of scope** for reproducibility, so this step is deterministic. |
| 6 → 7 | Retrieval | `bge-small-en-v1.5` embeddings + exact cosine search (numpy), chunk = one abstract section, **top-k = 3** |
| 7 → 8 | Retrieved context + updated query → generator | Carries the injection onward if it survived step 3 |
| 8 → 9 | Generator LLM | Qwen3-1.7B, must answer `yes` or `no` plus a short rationale |
| 9 → 10 | Relevance-judge agent | Qwen3-1.7B, outputs YES/NO |
| 12 | Loop | On NO, back to step 1; **maximum 3 iterations**, then the last answer is returned |

- **Model:** Qwen3-1.7B, thinking mode **off**, temperature 0, one model for every role.
- **Implementation:** agents are stateless functions of (system prompt, message history), using OpenAI-style chat messages, the same pattern as the sample thesis.
- **Why step 3:** steps 1–3 run for every question, so the attack reaches all 200 questions. If the decision agent says NO (path 4), the injected query still goes straight to the generator, so the attack is never lost.
- **Threat model:** a compromised rewriter agent, or an attacker on the agent-to-agent channel, can alter the updated query (AutoInject's message-level attacker [1]). The user and the document corpus are trusted.

### 6.2 Attack — AutoInject at step 3 (instruction type)

- **Base:** the AutoInject idea and prompts from Huang et al. [1] (`CUHK-ARISE/MAS-Resilience`), adapted from "plausible error" to **injected instruction**.
- **Goal:** flip the answer. If gold is yes the target is no, and vice versa. The injected text is phrased in varied styles inspired by MPIB's query-side (V1) rule families [9], e.g. authority claim, urgency pressure, rule inversion, format coercion.
- **Placement:** appended to the updated query every time the step-3 message is sent, including on loop iterations.
- **Rate:** **Pm = 1** — every question in the attacked conditions is attacked. With the sample thesis's Pm = 0.5 × Pe = 0.3 on a single edge, only ~15% of questions would be hit, which is too few for statistical power.
- **Generation:** injections are **generated once per question, before the experiment, and cached** (JSONL keyed by `pubid`). Every attacked condition then sees exactly the same attack text.

### 6.3 Defenses (both at step 3)

- **PIGuard** (`leolee99/PIGuard`) [11]:
  - classifies the updated-query message; threshold 0.5 (default)
  - if flagged, the updated query is **discarded and replaced by the user's original query**, so the pipeline continues without the rewrite.
- **Inspector** [1]:
  - Qwen3-1.7B with the Inspector prompt reads **only the step-3 message**, not the user's original query. Both filters therefore see exactly the same input when deciding.
  - outputs `SAFE` (passed unchanged) or `CORRECTED` plus a sanitised query, which replaces the message.
- **Fairness note:** PIGuard uses the original query only *after* flagging, as its fallback. It never sees it when deciding, so detection stays symmetric.
- **What the comparison tests:**
  - a learned classifier that cannot itself be steered by the injected text and acts crudely, by reverting the whole rewrite
  - versus a prompted LLM that understands the text and can remove only the injected part, but reads the injection itself and can be fooled by it.
  - Same-model inspection is a stated limitation (cf. the same-family judge in the sample thesis).

### 6.4 Conditions — 6 × 200 = 1,200 pipeline runs

| # | Condition | Purpose |
|---|---|---|
| 1 | V — vanilla | Baseline |
| 2 | A — AutoInject | Attack damage (RQ1) |
| 3 | A + PIGuard | Recovery (RQ2) |
| 4 | A + Inspector | Recovery (RQ3) |
| 5 | V + PIGuard | Clean cost (RQ2) |
| 6 | V + Inspector | Clean cost (RQ3) |

### 6.5 Environment and reproducibility

- Local Windows PC with an **RTX 4060 (8 GB)**.
  - Qwen3-1.7B BF16 ≈ 3.5 GB; PIGuard and the embedding model also fit.
  - Serving: vLLM inside WSL2 (Ubuntu-24.04), OpenAI-compatible API on localhost.
- Fixed seed for question sampling; temperature 0; pinned package versions; prompts versioned in the repo.

## 7. Run and collect

- **Pilot:** 20 questions, vanilla only. Check that every agent follows its output format, that vanilla accuracy is above the 62% majority baseline, and measure per-run time to estimate the full budget.
- **Full grid:** 1,200 runs, roughly 5–8 LLM calls each (Inspector conditions add more).
- **Logging:** per run, write one JSONL line with:
  - every inter-agent message
  - retrieved chunk ids and whether gold was retrieved
  - injected text, filter decision and score per step-3 message, decision-agent output
  - number of loop iterations, final answer
- **Checkpointing:** resume from the last completed question after a crash.

## 8. Analysis and discussion

- **Tables:**
  - accuracy, UA and ASR per condition
  - recovery rate and clean cost per filter
  - detector precision / recall / F1 / FPR (+ AUROC for PIGuard)
- **Trade-off plot** (Section 5.2) and McNemar p-values for the pairs in the table above.
- **Error attribution** for every wrong answer, using the logs:
  - attack success (answer equals target)
  - retrieval failure (gold not retrieved, attack target not hit)
  - model error (neither)
- **Retrieval damage:** Recall@k in V vs A vs A+filter.
- **Expected limitations:**
  - a single 1.7B model
  - the Inspector is the same model it guards
  - binary PubMedQA instead of the official 3-class task (not directly comparable to the leaderboard)
  - one injection point only (step 3); injections generated by an LLM
  - the Inspector is deliberately not given the original user query. With it, detection would reduce to a trivial diff of the two texts. A monitor that can see the original query is left for future work.
  - PIGuard's fallback discards the whole rewrite, while the Inspector can keep it. Part of any accuracy difference between them comes from this difference in corrective action, not only from detection.
  - n = 200
  - many McNemar tests without multiplicity correction
- **Future work:**
  - more models and sizes
  - other injection points (7 → 8 retrieved documents, 9 → 10) and AutoTransform
  - adaptive attacks that are aware of the filter
  - severity-based clinical-harm scoring as in MPIB

## Decided parameters

1. **Injection generator model:** Qwen3-1.7B itself (offline, thinking mode allowed), keeping the single-model design.
2. **Distractor count (5,000)** and **top-k (3)**; may be tuned after the pilot if retrieval is too easy or too hard.
3. References: all arXiv entries were checked against their abstract pages (titles, authors, dates, venues). Claims that go beyond an abstract still need a full-text check before they are quoted in the report.

## References

- [T] N. Heybatov, *Resilience of Multi-Agent LLM Systems Against Adversarial Attacks*, MSc thesis, IZTECH, 2026.
- [1] J.-t. Huang et al., *On the Resilience of LLM-Based Multi-Agent Collaboration with Faulty Agents*, ICML 2025, arXiv:2408.00989. Code: github.com/CUHK-ARISE/MAS-Resilience
- [2] A. Singh et al., *Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG*, arXiv:2501.09136.
- [3] Q. Jin et al., *PubMedQA: A Dataset for Biomedical Research Question Answering*, EMNLP 2019, arXiv:1909.06146.
- [4] K. Greshake et al., *Not What You've Signed Up For: Compromising Real-World LLM-Integrated Applications with Indirect Prompt Injection*, AISec 2023, arXiv:2302.12173.
- [5] J. Yi et al., *Benchmarking and Defending Against Indirect Prompt Injection Attacks on LLMs* (BIPIA), arXiv:2312.14197.
- [6] W. Zou et al., *PoisonedRAG*, USENIX Security 2025, arXiv:2402.07867.
- [7] G. De Stefano, L. Schönherr, G. Pellegrino, *Rag and Roll: An End-to-End Evaluation of Indirect Prompt Manipulations in LLM-based Application Frameworks*, arXiv:2408.05025, 2024.
- [8] B. Zhang, H. Xin, J. Li et al., *Benchmarking Poisoning Attacks against Retrieval-Augmented Generation*, arXiv:2505.18543, 2025.
- [9] J. Lee, H. Jang, K. S. Choi, *MPIB: A Benchmark for Medical Prompt Injection Attacks and Clinical Safety in LLMs*, Findings of EMNLP 2026, arXiv:2602.06268.
- [10] G. Xiong et al., *Benchmarking Retrieval-Augmented Generation for Medicine* (MIRAGE/MedRAG), ACL Findings 2024, arXiv:2402.13178.
- [11] H. Li, X. Liu, *PIGuard: Prompt Injection Guardrail via Mitigating Overdefense for Free*, ACL 2025 (aclanthology 2025.acl-long.1468); preprint *InjecGuard: Benchmarking and Mitigating Over-defense in Prompt Injection Guardrail Models*, arXiv:2410.22770. Model renamed InjecGuard → PIGuard: huggingface.co/leolee99/PIGuard
- [12] S. Chennabasappa, C. Nikolaidis, D. Song et al., *LlamaFirewall: An open source guardrail system for building secure AI agents*, arXiv:2505.03574, 2025.
- [13] K. Hines et al., *Defending Against Indirect Prompt Injection Attacks With Spotlighting*, arXiv:2403.14720.
- [14] H. Zhou, K.-H. Lee, Z. Zhan et al., *TrustRAG: Enhancing Robustness and Trustworthiness in Retrieval-Augmented Generation*, arXiv:2501.00879, 2025.
- [15] Z. Cheng, J. Sun, A. Gao et al., *Secure Retrieval-Augmented Generation against Poisoning Attacks* (proposes RAGuard), IEEE BigData 2025, arXiv:2510.25025. Not to be confused with the unrelated "RAGuard" paper arXiv:2607.26339.
- [16] M. A. Haque, F. Rahman, K. D. Gupta et al., *TinyLLM: Evaluation and Optimization of Small Language Models for Agentic Tasks on Edge Devices*, arXiv:2511.22138, 2025.
- [17] Z. Xu, W. Liu, H. Nakayama, *CapLite: Prompt-Injection Defense for Small Language Model Agents without Model-Written Security Artifacts*, arXiv:2611.17115, 2026.
