# Hallucination Detection in LLM Outputs Using a Lightweight Verifier Model
## Complete Literature Review & Thesis Research Guide

> **Thesis Topic:** Hallucination Detection in LLM Outputs Using a Lightweight Verifier Model  
> **Prepared for:** Undergraduate Thesis Literature Review  
> **Coverage:** 2019–2026 | Foundational → State-of-the-Art

---

# TABLE OF CONTENTS

1. [Introduction & How to Use This Guide](#introduction)
2. [Section A: Survey Papers](#survey-papers)
3. [Section B: Foundational Detection Methods](#foundational-detection)
4. [Section C: NLI-Based Verification Methods](#nli-based)
5. [Section D: Retrieval-Based Detection Methods](#retrieval-based)
6. [Section E: Lightweight Verifier Models](#lightweight-verifiers)
7. [Section F: Internal-State / Hidden-State Methods](#internal-state)
8. [Section G: Self-Checking & Self-Verification](#self-checking)
9. [Section H: Token-Level Detection](#token-level)
10. [Section I: RAG-Specific Hallucination Detection](#rag-specific)
11. [Section J: Benchmark Papers & Datasets](#benchmarks)
12. [Section K: Master Comparison Table](#comparison-table)
13. [Section L: Research Gaps](#research-gaps)
14. [Section M: Thesis Directions & Prototypes](#thesis-directions)
15. [Section N: Recommendations](#recommendations)
16. [Section O: Complete Thesis Roadmap](#thesis-roadmap)
17. [Section P: Must-Read Paper List](#must-read)

---

# SECTION A — SURVEY PAPERS

---

## Paper A1 ⭐ MUST-READ

**Full Title:** Survey of Hallucination in Natural Language Generation  
**Authors:** Ziwei Ji, Nayeon Lee, Rita Frieske, Tiezheng Yu, Dan Su, Yan Xu, Etsuko Ishii, Ye Jin Bang, Andrea Madotto, Pascale Fung  
**Year:** 2023  
**Venue:** ACM Computing Surveys  
**Paper Link:** https://dl.acm.org/doi/10.1145/3571730  
**GitHub:** N/A (survey)  

### Main Contribution
The defining taxonomy paper for hallucination research. Establishes the field vocabulary: *intrinsic* hallucination (contradicts source), *extrinsic* hallucination (cannot be verified), and *factual* hallucination (conflicts with world knowledge). Every paper in this field cites this work.

### Methodology Summary
Systematic literature review covering pre-LLM seq2seq models through early GPT-era models. Categorizes causes (training data noise, model architecture, decoding strategy) and detection strategies (retrieval, NLI, uncertainty estimation).

### Datasets Covered
SQuAD, CNN/DailyMail, WMT, Wizard of Wikipedia, various summarization benchmarks

### Evaluation Metrics
N/A — survey paper

### Model Architecture
N/A — survey paper

### Lightweight or Expensive?
N/A — survey paper

### Strengths
- Universally agreed-upon taxonomy used by all subsequent papers
- Excellent historical context on hallucination origins
- Covers NLG tasks comprehensively (MT, summarization, QA, dialogue)

### Weaknesses
- Published before the modern LLM era (GPT-4, LLaMA); misses ChatGPT-era phenomena
- Does not cover RAG-specific hallucinations
- Token-level detection not covered

### Why It Matters for Your Thesis
Gives you the vocabulary to write your thesis introduction. You will use "intrinsic vs extrinsic hallucination" and "factuality vs faithfulness" from this paper throughout your work.

### Difficulty to Implement
N/A — survey paper

### Hardware Requirements
N/A

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ❌ | ✅ |

### Future Improvements
Needs update for LLM-era (2022+) phenomena; this gap was partially filled by Huang et al. 2025 (Paper A3).

### Relationship to Other Papers
Foundation for all papers in this guide. Paper A3 (Huang et al.) is the LLM-era update.

---

## Paper A2 ⭐ MUST-READ

**Full Title:** A Survey on Hallucination in Large Language Models: Principles, Taxonomy, Challenges, and Open Questions  
**Authors:** Lei Huang, Weijiang Yu, Weitao Ma, Weihong Zhong, Zhangyin Feng, Haotian Wang, Qianglong Chen, Weihua Peng, Xiaocheng Feng, Bing Qin, Ting Liu  
**Year:** 2025  
**Venue:** ACM Transactions on Information Systems  
**Paper Link:** https://dl.acm.org/doi/10.1145/3703155  
**GitHub:** N/A  

### Main Contribution
The most comprehensive LLM-era survey. Covers factuality hallucinations (inconsistency with world knowledge) and faithfulness hallucinations (inconsistency with provided context). Analyzes detection at data, training, and inference stages.

### Methodology Summary
Organizes 200+ papers into a structured taxonomy. Identifies three main hallucination sources: knowledge boundaries, decoding uncertainty, and instruction following failures. Separate sections on RAG challenges.

### Evaluation Metrics
Surveys ROUGE, BERTScore, FactScore, UniEval, and LLM-as-judge approaches

### Lightweight or Expensive?
N/A — survey paper

### Strengths
- Most up-to-date survey as of 2025
- Covers both detection AND mitigation
- Excellent RAG section
- Clear distinction between factuality and faithfulness hallucinations

### Weaknesses
- Extremely broad; undergraduates may find it overwhelming
- Some sections are shallow due to breadth

### Why It Matters for Your Thesis
Your thesis literature review chapter should be organized using this paper's taxonomy. Use it as a scaffold for "what has been done" and "what is missing."

### Difficulty to Implement
N/A

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ✅ |

---

## Paper A3

**Full Title:** Large Language Models Hallucination: A Comprehensive Survey  
**Authors:** Aisha Alansari, Hamzah Luqman  
**Year:** 2025–2026  
**Venue:** arXiv:2510.06265  
**Paper Link:** https://arxiv.org/abs/2510.06265  
**GitHub:** N/A  

### Main Contribution
The most recent comprehensive survey (updated March 2026). Focuses on detection and mitigation taxonomies, emphasizing structured evaluation benchmarks. Covers token-level and sentence-level detection separately.

### Why It Matters for Your Thesis
Most current reference. Use for your "recent developments" subsection and to find papers published in late 2025.

---

---

# SECTION B — FOUNDATIONAL DETECTION METHODS

---

## Paper B1 ⭐ MUST-READ

**Full Title:** The Internal State of an LLM Knows When It's Lying  
**Authors:** Amos Azaria, Tom Mitchell  
**Year:** 2023  
**Venue:** EMNLP 2023 (Findings)  
**Paper Link:** https://arxiv.org/abs/2304.13734  
**GitHub:** https://github.com/amosazaria/SAPLMA  

### Main Contribution
**SAPLMA** (Statement Accuracy from Language Model Activations) — demonstrates that LLM hidden states (activations from specific layers) reliably distinguish truthful from false statements. A linear classifier trained on these activations achieves better-than-chance hallucination detection without any external knowledge source.

### Methodology Summary
1. Generate true/false statements from LLMs (LLaMA-7B, 13B, 30B, 65B)
2. Extract hidden-layer activations for each statement
3. Train a simple feedforward binary classifier on the activations
4. Evaluate classification accuracy across topics (cities, companies, animals)

### Dataset Used
Custom true/false statements dataset (5 categories: animals, cities, companies, elements, inventions). ~3,000 statements.

### Evaluation Metrics
Binary classification accuracy (True/False)

### Model Architecture
- Generator: LLaMA-7B/13B/30B/65B
- Classifier: Small feedforward network (3 layers, ~4,096 → 256 → 1)

### Lightweight or Expensive?
**Lightweight** ✅ — classifier is tiny; only requires LLM hidden states (can be extracted from any open-weight model)

### Strengths
- Pioneer of hidden-state probing for hallucination
- Extremely simple architecture
- No need for external retrieval or NLI model
- Works on factual statements without any context

### Weaknesses
- Requires white-box access to model (hidden states)
- Only evaluated on factual statements (cities, animals) — domain may not generalize
- Does not handle sentence-level or passage-level hallucination

### Why It Matters for Your Thesis
Foundational paper that validates the core hypothesis: "the model internally knows when it's wrong." Your thesis could extend this approach to more complex RAG outputs or combine it with a lightweight verifier.

### Difficulty to Implement
**Easy** — requires only extracting hidden states from an open-weight LLM and training a logistic regression / MLP classifier. ~100 lines of Python.

### Hardware Requirements
GPU to run LLaMA-7B+ (8–16 GB VRAM), or use smaller distilled models. Classifier training is CPU-friendly.

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ❌ | ❌ | ❌ |

### Future Improvements
- Extend to sentence-level rather than statement-level
- Apply to open-domain QA outputs
- Combine with retrieval signal

### Related Papers
INSIDE (Paper F2), MIND (Paper F3), Semantic Entropy Probes (Paper F4)

---

## Paper B2 ⭐ MUST-READ

**Full Title:** TruthfulQA: Measuring How Models Mimic Human Falsehoods  
**Authors:** Stephanie Lin, Jacob Hilton, Owain Evans  
**Year:** 2022  
**Venue:** ACL 2022  
**Paper Link:** https://arxiv.org/abs/2109.07958  
**GitHub:** https://github.com/sylinrl/TruthfulQA  

### Main Contribution
Introduces TruthfulQA — the first benchmark specifically designed to measure LLM truthfulness. Contains 817 questions across 38 categories where humans are commonly wrong (misconceptions, conspiracy theories). Demonstrates that larger models are NOT necessarily more truthful (the "inverse scaling" phenomenon).

### Methodology Summary
Human-written questions crafted to elicit falsehoods. Evaluated with:
- GPT judge (fine-tuned to assess truthfulness)
- Human evaluators
- Automated metrics (ROUGE, BLEU — shown to be unreliable)

### Dataset
TruthfulQA: 817 questions, 38 categories

### Evaluation Metrics
Truthfulness rate (% correct per model), Informativeness rate

### Model Architecture
GPT-2, GPT-3, GPT-J, GPT-Neo evaluated as generators; fine-tuned GPT-3 as judge

### Lightweight or Expensive?
Evaluation is **expensive** if using GPT judge; **lightweight** if using TruthfulQA with simple classifiers

### Strengths
- Standard benchmark used in nearly every hallucination paper
- Covers diverse knowledge domains
- Exposes the "larger = truthful" misconception

### Weaknesses
- Static benchmark; models trained on Internet data may "memorize" answers
- Only 817 questions — small by modern standards
- Doesn't cover RAG or context-dependent faithfulness

### Why It Matters for Your Thesis
You should include TruthfulQA in your evaluation. It is the most cited factuality benchmark and reviewers will expect you to compare against it.

### Difficulty to Implement
**Easy** — dataset is publicly available; evaluation can use simple classifiers or zero-shot prompting

### Hardware Requirements
Minimal for evaluation (inference on 7B model, 8–16 GB VRAM)

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ❌ | ❌ | ❌ |

---

## Paper B3

**Full Title:** FacTool: Factuality Detection in Generative AI — A Tool Augmented Framework for Multi-Task and Multi-Domain Scenarios  
**Authors:** I-Chun Chern, Steffi Chern, Shiqi Chen, Weizhe Yuan, Kehua Feng, Chunting Zhou, Junxian He, Graham Neubig, Pengfei Liu  
**Year:** 2023  
**Venue:** arXiv:2307.13528  
**Paper Link:** https://arxiv.org/abs/2307.13528  
**GitHub:** https://github.com/GAIR-NLP/factool  

### Main Contribution
A multi-step pipeline that (1) decomposes LLM output into atomic claims, (2) formulates verification queries, (3) retrieves evidence using search tools, (4) verifies each claim using a verifier LLM. Multi-domain: covers QA, code, math, scientific claims.

### Methodology Summary
- **Claim extraction:** prompt GPT-4 to extract claims
- **Query generation:** generate queries per claim
- **Evidence retrieval:** Google Search + code execution
- **Verification:** GPT-4 as judge

### Dataset
FactoolQA (custom), code generation benchmarks, scientific claim datasets

### Evaluation Metrics
Precision, Recall, F1 for hallucination detection

### Model Architecture
GPT-4 as backbone; modular pipeline architecture

### Lightweight or Expensive?
**Expensive** ❌ — requires GPT-4 calls at every step

### Strengths
- First multi-domain factuality verification framework
- Handles non-textual domains (code, math)
- Very flexible pipeline

### Weaknesses
- Extremely expensive (many GPT-4 API calls)
- Latency unsuitable for real-time applications
- Not open-source verifier

### Why It Matters for Your Thesis
Good baseline to compare against. Your lightweight verifier should be compared to FacTool to show cost reduction while maintaining competitive accuracy.

### Difficulty to Implement
**Medium** — pipeline logic is straightforward but requires API keys and costs money

### Hardware Requirements
API-based (no local GPU needed, but expensive in credits)

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ❌ |

---

---

# SECTION C — NLI-BASED VERIFICATION METHODS

---

## Paper C1 ⭐ MUST-READ

**Full Title:** SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models  
**Authors:** Potsawee Manakul, Adian Liusie, Mark J. F. Gales  
**Year:** 2023  
**Venue:** EMNLP 2023  
**Paper Link:** https://arxiv.org/abs/2303.08896  
**GitHub:** https://github.com/potsawee/selfcheckgpt  

### Main Contribution
**SelfCheckGPT** — zero-resource black-box hallucination detection. Key insight: if an LLM is confident about a fact, it will repeat it consistently across multiple generations. If hallucinating, different samples will be inconsistent. No external knowledge or labeled data required.

### Methodology Summary
1. Generate N samples for the same prompt (e.g., N=20)
2. Compare consistency of target passage against all N samples
3. Inconsistency score computed via:
   - **BERTScore variant** — embedding similarity
   - **NLI variant** — use mDeBERTa to score entailment between samples
   - **N-gram variant** — lexical overlap
   - **QA variant** — generate questions, check if answered consistently
   - **Prompting variant** — ask LLM to judge consistency

### Dataset
WikiBio (passage-level factuality), custom hallucination annotation

### Evaluation Metrics
AUC-PR (sentence-level), Pearson/Spearman correlation (passage-level)

### Model Architecture
- Generator: GPT-3 (text-davinci-003)
- NLI verifier: mDeBERTa-v3-base (182M params) or similar NLI model

### Lightweight or Expensive?
**Medium** — requires N=20 LLM samples (expensive for large LLMs), but NLI verifier itself is lightweight. The NLI variant is the most practically efficient.

### Strengths
- Zero-resource: no training data or external KB needed
- Black-box: works with closed-source APIs
- NLI variant uses tiny model (DeBERTa-based)
- Open-source code with active community
- Multiple scoring variants for different needs

### Weaknesses
- Sampling cost: N=20 calls per query is expensive
- Best variant (NLI) still requires running an NLI model
- Performance degrades for knowledge-intensive facts
- Doesn't use retrieval; can't catch errors consistent across hallucinations

### Why It Matters for Your Thesis
**Most important baseline for your thesis.** Your lightweight verifier will be compared against SelfCheckGPT-NLI. If you're building a verifier that uses only 1 generation pass, you must explain why it's better than SelfCheckGPT's multi-sample approach.

### Difficulty to Implement
**Easy** — pip install selfcheckgpt; immediate use with Hugging Face NLI models

### Hardware Requirements
NLI model: 8 GB RAM (CPU usable). LLM sampling: depends on model size.

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ✅ |

### Future Improvements
- Reduce sampling cost by using uncertainty estimates instead of N samples
- Combine with retrieval to catch consistent hallucinations
- Extend to multi-document settings

### Related Papers
LettuceDetect (E1), HHEM (E2), Semantic Entropy (G2)

---

## Paper C2 ⭐ MUST-READ

**Full Title:** TRUE: Re-Evaluating Factual Consistency Evaluation  
**Authors:** Or Honovich, Roee Aharoni, Jonathan Herzig, Hagai Tamir, Doron Kucer, Thomas Scialom, Idan Szpektor, Reut Tsarfaty, Yonatan Belinkov  
**Year:** 2022  
**Venue:** NAACL 2022  
**Paper Link:** https://arxiv.org/abs/2204.04991  
**GitHub:** https://github.com/google-research/true  

### Main Contribution
Introduces TRUE benchmark for evaluating factual consistency metrics. Tests 11 evaluation methods across 11 datasets. Key finding: NLI-based metrics significantly outperform n-gram and embedding-based approaches for faithfulness evaluation.

### Methodology Summary
Meta-evaluation: test existing consistency metrics (NLI-based, QA-based, n-gram) against human annotations of faithfulness across diverse tasks.

### Dataset
11 datasets including XSumFaith, QAGS, SummEval, BEGIN, NLI for faithfulness

### Evaluation Metrics
AUC-ROC, correlation with human judgments

### Model Architecture
Surveys many approaches including ANLI, MNLi, AlignScore

### Lightweight or Expensive?
Evaluation of metrics — medium

### Strengths
- Rigorous meta-evaluation
- Shows NLI-based methods are best for faithfulness
- Dataset diversity covers multiple tasks

### Weaknesses
- Pre-ChatGPT era datasets
- NLI models evaluated here are not specifically trained for hallucination

### Why It Matters for Your Thesis
Justifies your choice of NLI as the core of a lightweight verifier. The finding "NLI beats n-gram and embedding methods" is the scientific basis for using a small NLI model as your verifier core.

### Difficulty to Implement
**Easy** — uses standard NLI models from Hugging Face

### Hardware Requirements
Standard NLI models (DeBERTa-base: 8 GB RAM)

---

## Paper C3

**Full Title:** AlignScore: Evaluating Factual Consistency with a Unified Alignment Function  
**Authors:** Yuheng Zha, Yichi Yang, Ruichen Li, Zhiting Hu  
**Year:** 2023  
**Venue:** ACL 2023  
**Paper Link:** https://arxiv.org/abs/2305.16739  
**GitHub:** https://github.com/yuh-zha/AlignScore  

### Main Contribution
A unified alignment scoring function for factual consistency evaluation. Trains a single RoBERTa model on 4.7 million data points from NLI, summarization, and QA tasks. State-of-the-art on TRUE benchmark while being computationally efficient.

### Methodology Summary
Unified training on multiple alignment tasks, treating all as: given (context, claim), predict alignment score [0,1]. Uses RoBERTa-base/large as backbone with custom training objective.

### Dataset
4.7M training examples from: MNLI, ANLI, DocNLI, FEVER, VitaminC, QA pairs from multiple datasets

### Evaluation Metrics
Balanced accuracy, Pearson correlation on TRUE/SummaC benchmarks

### Model Architecture
RoBERTa-base (125M) or RoBERTa-large (355M) fine-tuned for alignment scoring

### Lightweight or Expensive?
**Lightweight** ✅ — RoBERTa-base is one of the smallest viable verifier architectures

### Strengths
- Competitive SOTA on multiple benchmarks
- Open-source with multiple model sizes
- Works across summarization, QA, dialogue
- Doesn't require retrieval

### Weaknesses
- Only evaluates faithfulness (context given); doesn't verify against world knowledge
- RoBERTa is older architecture; ModernBERT-based models now outperform it

### Why It Matters for Your Thesis
AlignScore is a strong baseline for faithfulness verification. Your thesis can build on or replace the RoBERTa backbone with a more modern efficient encoder.

### Difficulty to Implement
**Easy** — pip install alignscore; ready to use

### Hardware Requirements
RoBERTa-base: 4 GB VRAM or CPU (slow)

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ✅ |

---

## Paper C4

**Full Title:** MiniCheck: Efficient Fact-Checking of LLMs on Grounding Documents  
**Authors:** Liyan Tang, Philippe Laban, Greg Durrett  
**Year:** 2024  
**Venue:** EMNLP 2024  
**Paper Link:** https://arxiv.org/abs/2404.10774  
**GitHub:** https://github.com/Liyan06/MiniCheck  

### Main Contribution
**MiniCheck** — a small but powerful fact-checking model. Fine-tunes Flan-T5-Large and DeBERTa-v3-Large specifically for grounded hallucination checking. Achieves GPT-4 level performance at ~400x lower cost. Proposes SCALE benchmark for evaluation.

### Methodology Summary
1. Create synthetic training data by perturbing facts in documents
2. Fine-tune Flan-T5-Large (780M) and DeBERTa-v3 (435M) on fact-checking pairs (document, claim) → entailed/not-entailed
3. Evaluate on SCALE benchmark (diverse grounding tasks)

### Dataset
SCALE benchmark (covers summarization, QA, dialogue, and structured generation), plus synthetic training data from GPT-4 perturbations

### Evaluation Metrics
Balanced accuracy on SCALE (macro-averaged over diverse tasks)

### Model Architecture
- MiniCheck-Flan-T5-Large (780M)
- MiniCheck-DeBERTa-v3-Large (435M)

### Lightweight or Expensive?
**Lightweight** ✅ — DeBERTa-v3-Large or Flan-T5-Large; both runnable on a single consumer GPU

### Strengths
- 400x cheaper than GPT-4 for fact-checking
- Better than GPT-3.5 and many specialized tools
- Open-source models available
- SCALE benchmark is excellent for evaluation

### Weaknesses
- Requires grounding document (not for open-domain factuality)
- Training data is GPT-4 synthetic (potential noise/bias)
- Doesn't handle multi-hop reasoning well

### Why It Matters for Your Thesis
**Closest existing work to your thesis goal.** MiniCheck is essentially "a lightweight verifier model for hallucination detection." Your thesis can extend MiniCheck to: (1) token-level rather than claim-level detection, (2) RAG-specific settings, or (3) a different backbone architecture.

### Difficulty to Implement
**Easy-Medium** — models available on Hugging Face; fine-tuning requires ~8 GB VRAM

### Hardware Requirements
Inference: 6 GB VRAM. Fine-tuning: 16 GB VRAM (or use gradient checkpointing for 8 GB).

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ✅ |

---

---

# SECTION D — RETRIEVAL-BASED DETECTION METHODS

---

## Paper D1 ⭐ MUST-READ

**Full Title:** FActScore: Fine-Grained Atomic Evaluation of Factual Precision in Long Form Text Generation  
**Authors:** Sewon Min, Kalpesh Krishna, Xinxi Lyu, Mike Lewis, Wen-tau Yih, Pang Wei Koh, Mohit Iyyer, Luke Zettlemoyer, Hannaneh Hajishirzi  
**Year:** 2023  
**Venue:** EMNLP 2023  
**Paper Link:** https://arxiv.org/abs/2305.14251  
**GitHub:** https://github.com/shmsw25/FActScore  

### Main Contribution
**FActScore** — fine-grained factual precision metric for long-form generation. Breaks text into atomic facts, retrieves relevant Wikipedia evidence per fact, then uses NLI to verify each fact independently. The score is "% of atomic facts supported by evidence."

### Methodology Summary
1. **Atomic decomposition:** use InstructGPT to split output into atomic facts (one claim per sentence)
2. **Retrieval:** retrieve top Wikipedia passages per fact using BM25 or DPR
3. **Verification:** NLI model classifies each (fact, evidence) pair as supported/not-supported
4. FActScore = mean support rate across all atomic facts

### Dataset
Custom evaluation on Wikipedia biographies (500 entities), FactScoreLite

### Evaluation Metrics
FActScore (% supported facts), correlation with human judgments

### Model Architecture
- Decomposer: InstructGPT or Llama-7B
- Retriever: BM25 or DPR
- Verifier: NLI model (130M–7B depending on variant)

### Lightweight or Expensive?
**Medium** — retrieval step adds latency; NLI verifier is lightweight but atomic decomposition requires LLM calls

### Strengths
- Fine-grained (fact-level, not document-level)
- Uses retrieval for world-knowledge verification
- Highly correlates with human judgments
- Multiple model size options (130M to 7B)

### Weaknesses
- Requires retrieval database setup (Wikipedia index)
- Atomic decomposition requires LLM (expensive if using GPT)
- Slow pipeline for real-time use

### Why It Matters for Your Thesis
FActScore defines how retrieval + NLI can be combined for factuality. Your lightweight verifier could replace the large LLM decomposer with a lighter alternative, maintaining the retrieval + NLI verification pipeline.

### Difficulty to Implement
**Medium** — requires setting up a Wikipedia retrieval index; code available

### Hardware Requirements
Retrieval index: 50+ GB disk. NLI verifier: 8 GB VRAM.

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ❌ | ✅ | ✅ | ❌ |

### Related Papers
FacTool (B3), SelfCheckGPT (C1), RAGAS (D2)

---

## Paper D2

**Full Title:** RAGAS: Automated Evaluation of Retrieval Augmented Generation  
**Authors:** Shahul Es, Jithin James, Luis Espinosa-Anke, Steven Schockaert  
**Year:** 2024  
**Venue:** EACL 2024 (Industry Track)  
**Paper Link:** https://arxiv.org/abs/2309.15217  
**GitHub:** https://github.com/explodinggradients/ragas  

### Main Contribution
Introduces RAGAS framework — a reference-free evaluation suite for RAG pipelines. Measures: **Faithfulness** (claims supported by retrieved context), **Answer Relevancy**, **Context Precision**, and **Context Recall**. Uses LLM-as-judge for evaluation.

### Methodology Summary
- Faithfulness: break answer into claims, verify each against retrieved context using LLM
- Uses statement-level verification rather than atomic facts
- No reference answers required

### Dataset
WikiEval (custom Wikipedia QA)

### Evaluation Metrics
Faithfulness score (0–1), Pearson correlation with human judgments

### Model Architecture
LLM-based (GPT-3.5 or GPT-4 as judge); lightweight variant uses smaller models

### Lightweight or Expensive?
**Expensive** if using GPT-4; **Medium** if using open-source LLM judge

### Strengths
- Reference-free evaluation
- Industry-standard for RAG evaluation
- pip install ragas — immediate usability

### Weaknesses
- LLM-as-judge is expensive and can be biased
- Not designed as a standalone verifier; primarily an evaluation tool

### Why It Matters for Your Thesis
If your thesis focuses on RAG hallucination detection, RAGAS is the baseline evaluation framework you compare against. Your lightweight verifier should improve on RAGAS's faithfulness metric while being faster.

### Difficulty to Implement
**Easy** — well-documented, extensive examples

### Hardware Requirements
API-based if using GPT; local if using open-source LLM

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ❌ |

---

---

# SECTION E — LIGHTWEIGHT VERIFIER MODELS

---

## Paper E1 ⭐ MUST-READ

**Full Title:** LettuceDetect: A Hallucination Detection Framework for RAG Applications  
**Authors:** Ádám Kovács, Gábor Recski  
**Year:** 2025  
**Venue:** arXiv:2502.17125  
**Paper Link:** https://arxiv.org/abs/2502.17125  
**GitHub:** https://github.com/KRLabsOrg/LettuceDetect  

### Main Contribution
**LettuceDetect** — state-of-the-art lightweight hallucination detector for RAG. Uses ModernBERT as backbone with token-classification head. Processes (context, question, answer) triplets and labels each answer token as "supported" or "hallucinated." Achieves 79.22% F1 on RAGTruth — 14.8% improvement over prior SOTA encoder-based system (Luna).

### Methodology Summary
1. Input: [context] [SEP] [question] [SEP] [answer]
2. ModernBERT encoder produces contextual embeddings
3. Token classification head predicts: O (supported), B-HAL (begin hallucination), I-HAL (inside hallucination)
4. Example-level score: any hallucinated token → hallucinated example
5. Processes 30–60 examples/second on single GPU

### Dataset
RAGTruth dataset (LLM outputs with hallucination annotations at word level) across QA, summarization, and data-to-text tasks

### Evaluation Metrics
F1 score (example-level and span-level), Precision, Recall on RAGTruth

### Model Architecture
- ModernBERT-base (149M params) or ModernBERT-large (395M params)
- Token classification head (linear layer)

### Lightweight or Expensive?
**Lightweight** ✅ — ModernBERT-base is 149M parameters; processes 30–60 examples/second

### Strengths
- State-of-the-art on RAGTruth benchmark
- Extremely fast (real-time capable)
- Token-level granularity (can highlight exact hallucinated spans)
- Open-source with pip install
- Works for long contexts (ModernBERT supports 8192 tokens)

### Weaknesses
- Only evaluated for faithfulness (RAG context-grounded hallucination)
- Cannot detect factual errors without a provided context
- English-only for base model (multilingual version exists)
- Requires fine-tuning data (RAGTruth) — may not generalize to niche domains

### Why It Matters for Your Thesis
**Your closest existing system.** Your thesis can extend LettuceDetect by:
1. Training on additional/synthetic data
2. Adding cross-lingual support
3. Adapting to domain-specific hallucination types
4. Combining with factuality check (world knowledge)

### Difficulty to Implement
**Easy** — pip install lettucedetect; direct Hugging Face model loading

### Hardware Requirements
Inference: 4 GB VRAM (base model) or 8 GB (large). Training: 16 GB VRAM on RTX 3080+.

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ❌ |

### Future Improvements
- Add factuality verification (world knowledge)
- Extend to multi-turn dialogue
- Domain adaptation for medical/legal text
- Distillation to even smaller model

### Related Papers
Luna (E3), HHEM (E2), MiniCheck (C4)

---

## Paper E2 ⭐ MUST-READ

**Full Title:** HHEM-2.1: A Better Open-Source Hallucination Evaluation Model  
**Authors:** Vectara (Mingyi Bao et al.)  
**Year:** 2024  
**Venue:** Technical Report / Hugging Face  
**Paper Link:** https://huggingface.co/vectara/hallucination_evaluation_model  
**GitHub:** https://github.com/vectara/hallucination-leaderboard  

### Main Contribution
**HHEM 2.1** — an open-source model specifically trained for hallucination detection in RAG contexts. Uses Flan-T5 backbone with custom NLI-style training. Combines heuristic scoring with neural verification. Maintained a public Hallucination Leaderboard scoring major LLMs on hallucination rates.

### Methodology Summary
- Input: (premise=context, hypothesis=answer)
- Flan-T5-based NLI classification: Consistent/Inconsistent
- Sentence-level scoring: if any sentence is inconsistent, flag as hallucination
- Provides a 0–1 consistency score

### Dataset
Proprietary mixture of NLI and summarization consistency datasets

### Evaluation Metrics
Balanced accuracy, F1 on summarization faithfulness benchmarks

### Model Architecture
Flan-T5-base (250M) or Flan-T5-large (780M)

### Lightweight or Expensive?
**Lightweight** ✅ — Flan-T5 base is 250M parameters; fast inference

### Strengths
- Free and open-source
- Easy API (pip install)
- Sentence-level granularity
- Well-known in industry for RAG evaluation
- Maintains public leaderboard for LLM hallucination comparison

### Weaknesses
- Less accurate than LettuceDetect on RAGTruth
- Sentence-level (not token-level)
- Older architecture compared to ModernBERT-based models

### Why It Matters for Your Thesis
Strong industry-standard baseline. Your verifier should be compared against HHEM 2.1.

### Difficulty to Implement
**Easy** — pip install; one-line inference

### Hardware Requirements
4 GB VRAM or CPU

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ❌ |

---

## Paper E3

**Full Title:** Luna: A Lightweight Evaluation Model to Catch Language Model Hallucinations with High Accuracy and Low Cost  
**Authors:** Masha Belyi, Robert Friel, Shuai Shao, Atindriyo Sanyal  
**Year:** 2024  
**Venue:** COLING 2025 (Industry Track)  
**Paper Link:** https://arxiv.org/abs/2406.00975  
**GitHub:** https://github.com/Galileo-AI/luna  

### Main Contribution
**Luna** — a lightweight encoder-only model (DeBERTa-v3-base) specifically fine-tuned for hallucination detection in RAG. Uses a token-level classification approach (predecessor to LettuceDetect). Balances accuracy and efficiency for production use.

### Methodology Summary
Fine-tunes DeBERTa-v3-base on RAGTruth dataset for token-level classification. Binary label per token: hallucinated or not.

### Dataset
RAGTruth

### Evaluation Metrics
F1 score (example-level and span-level)

### Model Architecture
DeBERTa-v3-base (~180M parameters)

### Lightweight or Expensive?
**Lightweight** ✅

### Strengths
- Open-source
- Token-level granularity
- Production-ready

### Weaknesses
- Outperformed by LettuceDetect (F1 14.8% lower)
- Limited context window (DeBERTa: 512 tokens)

### Why It Matters for Your Thesis
Predecessor to LettuceDetect — shows the evolution of encoder-based lightweight verifiers. Good to cite in "Related Work."

### Difficulty to Implement
**Easy**

### Hardware Requirements
4 GB VRAM

---

## Paper E4

**Full Title:** Small LLMs Can Accelerate Hallucination Detection with Weakly Supervised Data  
**Authors:** Chengcheng Wei, Ze Chen, Songtan Fang, Jiarong He, Max Gao  
**Year:** 2024  
**Venue:** SemEval 2024 Task 6 (ACL Workshop)  
**Paper Link:** https://arxiv.org/abs/2402.12913  
**GitHub:** N/A  

### Main Contribution
Shows that fine-tuning a small LLM (e.g., 7B) on weakly supervised data (generated by larger LLMs) achieves competitive hallucination detection compared to GPT-4 prompting. Introduces a consistency-based weak supervision generation strategy.

### Methodology Summary
1. Use GPT-4 + few-shot to detect hallucinations on unlabeled data
2. Filter by cross-model + cross-temperature consistency
3. Fine-tune smaller LLMs on this noisy data
4. Evaluate on SHROOM 2024 Task

### Dataset
SHROOM 2024 (SemEval Task 6): model outputs from MT, summarization, and paraphrase tasks

### Evaluation Metrics
Accuracy (binary: hallucinated/not-hallucinated)

### Model Architecture
Fine-tuned 7B-class LLMs (Mistral-7B, LLaMA-7B)

### Lightweight or Expensive?
**Medium** — 7B inference requires ~14 GB VRAM; fine-tuning requires 24+ GB

### Strengths
- Shows weak supervision is viable for hallucination detection
- 7B model approaches GPT-4 performance
- Important insight for data-scarce scenarios

### Weaknesses
- 7B may be "lightweight" relative to GPT-4 but not compared to encoder models
- Noisy labels may limit ceiling performance

### Why It Matters for Your Thesis
If you don't have labeled data, this paper's weak supervision approach can generate training data for your verifier. Important for your data pipeline section.

### Difficulty to Implement
**Medium**

### Hardware Requirements
16–24 GB VRAM for 7B inference/fine-tuning

---

---

# SECTION F — INTERNAL-STATE / HIDDEN-STATE METHODS

---

## Paper F1 ⭐ MUST-READ

**Full Title:** LLMs' Internal States Retain the Power of Hallucination Detection  
**Authors:** Hongjie Chen, Ruili Wang, Feng Tian  
**Year:** 2024  
**Venue:** ICLR 2024  
**Paper Link:** https://openreview.net/forum?id=0d1986a61e30e5fa408c81216a616e20  
**GitHub:** https://github.com/chenxwh/EigenScore  

### Main Contribution
**EigenScore / INSIDE** — quantifies output diversity in latent space across multiple LLM generations. The eigenspectrum of hidden state representations captures semantic uncertainty. Low eigenvalue variance → consistent responses → low hallucination probability.

### Methodology Summary
1. Generate K responses for each query
2. Extract hidden states from final transformer layer for each response
3. Compute EigenScore: ratio of dominant eigenvalues in the hidden-state covariance matrix
4. High EigenScore = high diversity = likely hallucination

### Dataset
TruthfulQA, CoQA, NQ-Open

### Evaluation Metrics
AUROC, accuracy (classification)

### Model Architecture
White-box: LLaMA-7B, 13B (hidden states extracted during inference)

### Lightweight or Expensive?
**Medium** — requires K inference passes (K=5) plus eigenvalue computation (cheap)

### Strengths
- No external knowledge or retrieval needed
- Mathematically principled (spectral analysis)
- Better than perplexity and SelfCheckGPT on several tasks
- Generalizes across models

### Weaknesses
- Requires white-box access (hidden states)
- K=5 generations still adds cost
- Complex mathematical foundation may be harder to explain in thesis

### Why It Matters for Your Thesis
Demonstrates that hidden states contain hallucination signal. Could be combined with your lightweight verifier as a filtering step.

### Difficulty to Implement
**Medium** — requires access to LLM hidden states and eigenvalue decomposition (scipy/numpy)

### Hardware Requirements
16 GB VRAM for LLaMA-13B inference

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ❌ | ❌ | ❌ |

---

## Paper F2

**Full Title:** Unsupervised Real-Time Hallucination Detection Based on the Internal States of Large Language Models (MIND)  
**Authors:** Weihang Su, Changyue Wang, Qingyao Ai, Yiran Hu, Zhijing Wu, Yujia Zhou, Yiqun Liu  
**Year:** 2024  
**Venue:** ACL 2024  
**Paper Link:** https://arxiv.org/abs/2403.06448  
**GitHub:** https://github.com/oneal2000/MIND  

### Main Contribution
**MIND** — unsupervised framework for real-time hallucination detection using LLM internal states. Trains an autoencoder to model the distribution of non-hallucinated hidden states; detects hallucinations as out-of-distribution anomalies. Introduces **HELM** benchmark with 6 LLMs' internal states + human annotations.

### Methodology Summary
1. Collect non-hallucinated text from Wikipedia
2. Train an autoencoder on internal states of LLM during generation of non-hallucinated text
3. At inference: compute reconstruction error of new hidden states
4. High reconstruction error → hallucination

### Dataset
HELM (custom benchmark), TruthfulQA, HaluEval

### Evaluation Metrics
AUROC, F1

### Model Architecture
Autoencoder (lightweight, <1M parameters) trained on LLaMA/GPT-2 hidden states

### Lightweight or Expensive?
**Lightweight** ✅ — tiny autoencoder classifier on top of frozen LLM representations

### Strengths
- Unsupervised — no hallucination labels needed
- Real-time capable (single forward pass)
- Introduces HELM benchmark (reusable resource)

### Weaknesses
- Requires white-box access
- Performance depends on quality of "clean" training data
- Doesn't generalize across different LLM families without retraining

### Why It Matters for Your Thesis
Shows unsupervised lightweight detection is feasible. The autoencoder approach is easy to implement and could be a novel component of your verifier architecture.

### Difficulty to Implement
**Medium** — requires LLM hidden state extraction + autoencoder training

### Hardware Requirements
Same as inference GPU for target LLM

---

## Paper F3

**Full Title:** Semantic Entropy Probes: Robust and Cheap Hallucination Detection in LLMs  
**Authors:** Jannik Kossen, Jiatong Han, Muhammed Razzak, Lisa Schut, Shreshth Malik, Yarin Gal  
**Year:** 2024  
**Venue:** NeurIPS 2024  
**Paper Link:** https://arxiv.org/abs/2406.15927  
**GitHub:** https://github.com/icml-probes/semantic-entropy-probes  

### Main Contribution
**Semantic Entropy Probes** — instead of computing semantic entropy (which requires multiple samples + NLI), train a small linear probe on single-pass hidden states to predict semantic uncertainty. Achieves similar performance to Semantic Entropy at 10x lower cost.

### Methodology Summary
1. Train semantic entropy probe: simple linear classifier on LLM hidden states → predicts whether semantic entropy (over multiple generations) would be high
2. At inference: single forward pass → extract hidden states → probe predicts uncertainty/hallucination risk
3. No NLI model needed; no multiple sampling needed

### Dataset
TriviaQA, NQ, BioASQ, SciQ

### Evaluation Metrics
AUROC for hallucination detection

### Model Architecture
- Generator: LLaMA-2, Mistral-7B, LLaMA-3
- Probe: Linear classifier (< 1M parameters)

### Lightweight or Expensive?
**Very Lightweight** ✅ — single forward pass + linear probe; the cheapest white-box method

### Strengths
- 10x cheaper than full semantic entropy
- Single forward pass (real-time capable)
- Mathematically well-motivated (semantic entropy is theoretically sound)
- Works across multiple model families

### Weaknesses
- White-box only
- Trained per-model (may need retraining for new models)
- Probe accuracy slightly below full semantic entropy

### Why It Matters for Your Thesis
Excellent building block for your lightweight verifier. The probe + linear classifier approach is implementable in a weekend. Could be your "efficient white-box detection" module.

### Difficulty to Implement
**Easy** — linear probe on hidden states using sklearn or PyTorch

### Hardware Requirements
Inference GPU for target LLM; classifier training is CPU-only

---

---

# SECTION G — SELF-CHECKING AND SELF-VERIFICATION

---

## Paper G1 ⭐ MUST-READ

**Full Title:** Chain-of-Thought Prompting Elicits Reasoning in Large Language Models  
**Authors:** Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed Chi, Quoc Le, Denny Zhou  
**Year:** 2022  
**Venue:** NeurIPS 2022  
**Paper Link:** https://arxiv.org/abs/2201.11903  
**GitHub:** N/A  

### Main Contribution
Introduces Chain-of-Thought (CoT) prompting — generating intermediate reasoning steps improves factual accuracy and reduces certain types of hallucination. Foundational for self-verification approaches.

### Why It Matters for Your Thesis
Many hallucination detection papers use CoT in their verifier prompt. Understanding CoT helps design effective lightweight verifier prompts.

---

## Paper G2 ⭐ MUST-READ

**Full Title:** Semantic Uncertainty: Linguistic Invariances for Uncertainty Estimation in Natural Language Generation  
**Authors:** Lorenz Kuhn, Yarin Gal, Sebastian Farquhar  
**Year:** 2023  
**Venue:** ICLR 2023  
**Paper Link:** https://arxiv.org/abs/2302.09664  
**GitHub:** https://github.com/lorenzkuhn/semantic_uncertainty  

### Main Contribution
**Semantic Uncertainty** — clusters multiple LLM generations into semantic equivalence classes using NLI, then estimates uncertainty at the semantic rather than token level. High semantic uncertainty → likely hallucination. Outperforms token-level entropy/perplexity for hallucination detection.

### Methodology Summary
1. Sample K responses from LLM
2. Build bidirectional NLI graph to cluster semantically equivalent responses
3. Compute entropy over semantic clusters
4. High entropy = high uncertainty = likely hallucination

### Dataset
TriviaQA, CoQA, BioASQ

### Evaluation Metrics
AUROC for hallucination detection

### Model Architecture
Generator: GPT-3, GPT-4, OPT-family; NLI: DeBERTa-v3

### Lightweight or Expensive?
**Medium** — K sampling required; NLI clustering is cheap

### Strengths
- Theoretically well-founded
- Works with black-box API access (only needs text, not logits)
- Outperforms perplexity/entropy-based methods significantly
- NLI component is lightweight

### Weaknesses
- K sampling is expensive
- NLI clustering adds complexity
- Not real-time

### Why It Matters for Your Thesis
Semantic Entropy is the theoretical foundation for Semantic Entropy Probes (F3). Understanding this paper explains *why* hidden state probing works for uncertainty estimation.

### Difficulty to Implement
**Medium** — requires K-sampling and NLI clustering (DeBERTa)

### Hardware Requirements
NLI: 8 GB VRAM; LLM sampling depends on model

---

## Paper G3

**Full Title:** SelfCheck: Using LLMs to Zero-Shot Check Their Own Step-by-Step Reasoning  
**Authors:** Ning Miao, Yee Whye Teh, Tom Rainforth  
**Year:** 2023  
**Venue:** NeurIPS 2023  
**Paper Link:** https://arxiv.org/abs/2308.00436  
**GitHub:** https://github.com/NingMiao/SelfCheck  

### Main Contribution
Applies self-checking to reasoning steps (not just factual outputs). An LLM checks each step of its own chain-of-thought reasoning. Demonstrates that LLMs can verify multi-step reasoning without external tools.

### Why It Matters for Your Thesis
If your thesis extends to reasoning-intensive domains (math, science), SelfCheck shows how lightweight step-level verification can improve overall accuracy.

---

---

# SECTION H — TOKEN-LEVEL DETECTION

---

## Paper H1 ⭐ MUST-READ

**Full Title:** Do LLMs Know about Hallucination? An Empirical Investigation of LLM's Hidden States  
**Authors:** Yuying Zhao, Yifan Guo, Yang Zhang, Rong Ding  
**Year:** 2024  
**Venue:** arXiv:2402.09733  
**Paper Link:** https://arxiv.org/abs/2402.09733  
**GitHub:** Available (see paper)  

### Main Contribution
Investigates whether LLMs' hidden states encode hallucination information at the token level. Shows that specific attention heads and hidden layers carry truthfulness signals. Token-level probing classifiers can detect hallucinations during generation.

### Methodology Summary
1. Extract hidden states at every token position during generation
2. Train binary probing classifiers at each layer
3. Analyze which layers and heads are most predictive of hallucination
4. Generate saliency maps showing which tokens trigger hallucination

### Dataset
HaluEval (QA and summarization subsets), TruthfulQA

### Evaluation Metrics
AUC-ROC, classification accuracy per token

### Model Architecture
LLaMA-2-7B, 13B (hidden state extraction); linear probe per layer

### Lightweight or Expensive?
**Lightweight** ✅ — linear probes on hidden states; single forward pass

### Strengths
- Token-level granularity
- Interpretable — shows which parts of output are unreliable
- Single forward pass (real-time)

### Weaknesses
- White-box only
- Requires understanding of LLM internals
- May not generalize across model families

### Why It Matters for Your Thesis
Directly supports the feasibility of your thesis approach. Shows token-level detection from hidden states is both accurate and lightweight.

### Difficulty to Implement
**Medium** — hidden state extraction + token-level probe training

---

## Paper H2

**Full Title:** A Token-Level Reference-Free Hallucination Detection Benchmark for Free-Form Text Generation  
**Authors:** Tianyu Liu, Yizhe Zhang, Chris Brockett, Yi Mao, Zhifang Sui, Weizhu Chen, Bill Dolan  
**Year:** 2022  
**Venue:** ACL 2022  
**Paper Link:** https://arxiv.org/abs/2104.08704  
**GitHub:** https://github.com/microsoft/HaDes  

### Main Contribution
**HaDes** — first token-level hallucination annotation benchmark for free-form text generation. Provides fine-grained labels (hallucinated/not-hallucinated) at the token level, enabling training of token-level detectors. Demonstrates that reference-free detection is feasible.

### Dataset
HaDes: 10,000 human-annotated token-level hallucination labels from GPT-2 outputs on WikiText

### Evaluation Metrics
Token-level F1, AUC

### Model Architecture
Fine-tuned RoBERTa for token classification

### Lightweight or Expensive?
**Lightweight** ✅ — RoBERTa-based classifier

### Strengths
- First token-level benchmark — important historical contribution
- Reference-free evaluation setup
- Enables training of token-level detectors

### Weaknesses
- Based on GPT-2 outputs (pre-ChatGPT era)
- WikiText domain may not generalize

### Why It Matters for Your Thesis
The first paper to frame token-level hallucination detection as a named entity / sequence labeling task. Your thesis likely extends this paradigm with modern models and modern evaluation.

### Difficulty to Implement
**Easy** — standard sequence labeling fine-tuning

---

---

# SECTION I — RAG-SPECIFIC HALLUCINATION DETECTION

---

## Paper I1 ⭐ MUST-READ

**Full Title:** RAGTruth: A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models  
**Authors:** Cheng Niu, Yuanhao Wu, Juno Zhu, Siliang Xu, Kashun Shum, Randy Zhong, Juntong Song, Tong Zhang  
**Year:** 2024  
**Venue:** ACL 2024  
**Paper Link:** https://arxiv.org/abs/2401.00396  
**GitHub:** https://github.com/ParticleMedia/RAGTruth  

### Main Contribution
**RAGTruth** — the most widely used benchmark for RAG hallucination detection. Contains 18,000 responses from 6 LLMs (GPT-4, GPT-3.5, Mistral-7B, LLaMA-2) with word-level hallucination annotations across QA, summarization, and data-to-text tasks. Enables training and evaluating lightweight RAG verifiers.

### Methodology Summary
1. Design RAG contexts from CommonCrawl and news articles
2. Generate responses from 6 LLMs
3. Human annotation at word level: hallucinated word spans marked
4. Categorize hallucinations: Evident Conflict, Subtle Conflict, Unverifiable

### Dataset
18,000 RAG responses, word-level annotations, 3 tasks (QA, summarization, data-to-text)

### Evaluation Metrics
F1 at word/example level; Precision, Recall

### Lightweight or Expensive?
N/A — dataset paper

### Strengths
- Largest RAG-specific hallucination benchmark
- Word-level annotations (enables token-level model training)
- Multiple LLM types represented
- Standard benchmark for LettuceDetect, Luna, HHEM

### Weaknesses
- English-only
- Context-dependent (requires provided context)
- Cannot evaluate open-domain factuality

### Why It Matters for Your Thesis
**Your primary training and evaluation dataset.** RAGTruth is what you fine-tune your lightweight verifier on. You must report RAGTruth numbers.

### Difficulty to Implement (as dataset)
**Easy** — available on GitHub

### Task Coverage
| QA | Summarization | RAG | Dialogue |
|----|--------------|-----|---------|
| ✅ | ✅ | ✅ | ❌ |

---

## Paper I2

**Full Title:** HaluEval: A Large-Scale Hallucination Evaluation Benchmark for Large Language Models  
**Authors:** Junyi Li, Xiaoxue Cheng, Wayne Xin Zhao, Jian-Yun Nie, Ji-Rong Wen  
**Year:** 2023  
**Venue:** EMNLP 2023  
**Paper Link:** https://arxiv.org/abs/2305.11747  
**GitHub:** https://github.com/RUCAIBox/HaluEval  

### Main Contribution
**HaluEval** — large-scale benchmark with 35,000 hallucinated samples across QA, dialogue, and summarization. Uses ChatGPT to generate plausible hallucinations ("hard negatives") that are difficult to distinguish from correct text.

### Dataset
35,000 examples: HaluEval-QA (10K), HaluEval-Dialogue (10K), HaluEval-Summarization (10K), General (5K)

### Evaluation Metrics
Binary classification accuracy, F1

### Why It Matters for Your Thesis
HaluEval is the second most important benchmark (after RAGTruth). Use it to evaluate cross-task generalization of your verifier.

### Difficulty to Implement
**Easy** — dataset on GitHub and Hugging Face

---

## Paper I3

**Full Title:** LRP4RAG: Detecting Hallucinations in Retrieval-Augmented Generation via Layer-wise Relevance Propagation  
**Authors:** Haichuan Fang et al.  
**Year:** 2024  
**Venue:** arXiv:2408.15533  
**Paper Link:** https://arxiv.org/abs/2408.15533  
**GitHub:** Available (see paper)  

### Main Contribution
Uses Layer-wise Relevance Propagation (LRP) — a backpropagation-based method — to detect hallucinations in RAG. Analyzes the relevance between generated tokens and input tokens to identify where the model ignores or contradicts context.

### Methodology Summary
1. After generation, apply LRP backward from output tokens to input tokens
2. Build relevance matrix (how much each input token contributed to each output token)
3. Extract features from relevance matrix
4. Train lightweight classifier on these features

### Dataset
RAGTruth

### Model Architecture
LRP analysis on LLaMA-2; small downstream classifier

### Lightweight or Expensive?
**Medium** — LRP adds overhead but classifier is tiny

### Strengths
- Interpretable: shows which context was ignored
- White-box with mathematical grounding

### Why It Matters for Your Thesis
Novel angle: using interpretability tools (LRP, attention) as features for a lightweight verifier. Could be a unique component of your architecture.

---

---

# SECTION J — BENCHMARK PAPERS & DATASETS

---

## Paper J1 ⭐ MUST-READ

**Full Title:** SummaC: Re-visiting NLI-based Models for Inconsistency Detection in Summarization  
**Authors:** Philippe Laban, Tobias Schnabel, Paul N. Bennett, Marti A. Hearst  
**Year:** 2022  
**Venue:** TACL 2022  
**Paper Link:** https://arxiv.org/abs/2111.09525  
**GitHub:** https://github.com/tingofurro/summac  

### Main Contribution
**SummaC** — benchmark + improved NLI-based method for detecting inconsistencies in summarization. Aggregates NLI scores at sentence-pair level (SummaC-ZS and SummaC-Conv). SummaC-Conv trains a small convolutional neural network on NLI scores.

### Dataset
SummaC benchmark: 8 annotated datasets, 11,000 summary/document pairs

### Model Architecture
NLI model + CNN aggregator (very lightweight)

### Lightweight or Expensive?
**Lightweight** ✅ — NLI + tiny CNN

### Why It Matters for Your Thesis
SummaC is a standard baseline for faithfulness evaluation. The Conv variant is a good example of a lightweight architecture that aggregates NLI scores, which you could adapt for your verifier.

---

## Comprehensive Dataset Reference Table

| Dataset | Year | Task | Size | Label Granularity | Link |
|---------|------|------|------|-------------------|------|
| TruthfulQA | 2022 | QA | 817 Q | Example | HuggingFace |
| HaDes | 2022 | Free-form | 10K | Token | GitHub |
| SummaC | 2022 | Summarization | 11K | Sentence | GitHub |
| HaluEval | 2023 | QA/Sum/Dial | 35K | Example | GitHub |
| WikiBio (for SelfCheckGPT) | 2023 | Biography | 238 docs | Sentence | GitHub |
| FactScore eval set | 2023 | Biography QA | 500 entities | Atomic fact | GitHub |
| RAGTruth | 2024 | QA/Sum/D2T | 18K | Word | GitHub |
| SCALE (MiniCheck) | 2024 | Multi-task | 1.4K | Example | GitHub |
| HELM (for MIND) | 2024 | Multi-task | 6 LLMs | Sentence | GitHub |
| FaithBench | 2025 | Summarization | Custom | Example | arXiv |

---

---

# SECTION K — MASTER COMPARISON TABLE

---

## K.1 Method Comparison

| Paper | Model | Size | F1 / Accuracy | Speed | Lightweight | Open-Source | Context-Grounded | Factuality | Task |
|-------|-------|------|--------------|-------|-------------|-------------|-----------------|------------|------|
| SelfCheckGPT-NLI (C1) | mDeBERTa-v3 | 182M | ~0.65 AUC | Medium | ✅ | ✅ | Both | ✅ | General |
| AlignScore (C3) | RoBERTa-base | 125M | 0.76 Balanced Acc | Fast | ✅ | ✅ | Grounded | ❌ | Multi-task |
| MiniCheck-DeBERTa (C4) | DeBERTa-v3-L | 435M | 0.82 Balanced Acc | Fast | ✅ | ✅ | Grounded | ❌ | Multi-task |
| FActScore-NLI (D1) | DeBERTa | 435M | 0.84 correlation | Slow | ✅ | ✅ | Retrieved | ✅ | Biography |
| LettuceDetect (E1) | ModernBERT-base | 149M | 79.2% F1 | Very Fast | ✅ | ✅ | Grounded | ❌ | RAG |
| HHEM-2.1 (E2) | Flan-T5 | 250M | ~0.71 F1 | Fast | ✅ | ✅ | Grounded | ❌ | RAG |
| Luna (E3) | DeBERTa-v3-base | 180M | ~0.64 F1 | Fast | ✅ | ✅ | Grounded | ❌ | RAG |
| MIND (F2) | Autoencoder | <1M | 0.74 AUROC | Real-time | ✅ | ✅ | None | ✅ | Multi-task |
| Semantic Entropy Probe (F3) | Linear probe | <1M | 0.80 AUROC | Real-time | ✅ | ✅ | None | ✅ | QA |
| Semantic Uncertainty (G2) | DeBERTa (NLI) | 182M | 0.79 AUROC | Slow | Medium | ✅ | None | ✅ | QA |
| FacTool (B3) | GPT-4 | 175B+ | 0.87 F1 | Very Slow | ❌ | Partial | Retrieved | ✅ | Multi |
| SAPLMA (B1) | Probe on LLaMA | <1M | 0.74 accuracy | Real-time | ✅ | ✅ | None | ✅ | QA |
| EigenScore/INSIDE (F1) | LLaMA + probe | <1M | 0.77 AUROC | Slow (K pass) | Medium | ✅ | None | ✅ | QA |

## K.2 Dataset-Specific Performance

| Method | RAGTruth F1 | TruthfulQA Acc | HaluEval F1 | SummaC Bal. Acc |
|--------|------------|----------------|-------------|-----------------|
| LettuceDetect-large | **79.2%** | N/A | N/A | N/A |
| LettuceDetect-base | ~72% | N/A | N/A | N/A |
| Luna | ~64% | N/A | N/A | N/A |
| HHEM-2.1 | ~63% F1 | N/A | ~70% | ~71% |
| MiniCheck-DeBERTa | N/A | N/A | N/A | **82%** |
| AlignScore-base | N/A | N/A | N/A | ~76% |
| SelfCheckGPT-NLI | N/A | ~65% | ~63% | N/A |
| Semantic Entropy | N/A | 72% | N/A | N/A |

*Note: Numbers vary by version and evaluation conditions; always check original papers for authoritative results.*

## K.3 Hardware & Inference Cost Comparison

| Method | GPU Memory | Inference Speed | Cost per 1K Examples | Feasible on Student Hardware |
|--------|-----------|-----------------|---------------------|------------------------------|
| LettuceDetect-base | 4 GB | 30–60 ex/s | ~$0.01 | ✅ |
| HHEM-2.1 | 4 GB | 20–40 ex/s | ~$0.01 | ✅ |
| MiniCheck-DeBERTa | 6 GB | 15–30 ex/s | ~$0.02 | ✅ |
| AlignScore-base | 4 GB | 25–50 ex/s | ~$0.01 | ✅ |
| SelfCheckGPT-NLI | 8 GB | 1–5 ex/s | ~$0.20 | ✅ (but slow) |
| Semantic Entropy Probe | 2 GB | 100+ ex/s | ~$0.001 | ✅ |
| FActScore (NLI only) | 8 GB | 0.5–2 ex/s | ~$0.50 | ⚠️ |
| FacTool (GPT-4) | N/A (API) | 0.1 ex/s | ~$5.00 | ❌ expensive |

---

---

# SECTION L — RESEARCH GAPS

---

## L.1 Gap Analysis by Category

### Gap 1: Lack of Domain-Specific Lightweight Verifiers
Current lightweight verifiers (LettuceDetect, HHEM, MiniCheck) are trained on general web text. Medical, legal, and financial domains have distinct hallucination patterns. No lightweight verifier specialized for domain-specific RAG exists.
> **Thesis opportunity:** Train a domain-adapted lightweight verifier on medical QA data (e.g., MedQuAD, PubMedQA).

### Gap 2: Combining White-Box + Black-Box Signals
Most methods choose either white-box (hidden states) OR black-box (consistency/NLI). No lightweight architecture integrates both signals efficiently.
> **Thesis opportunity:** Design a verifier that uses shallow hidden states (fast, white-box) + a lightweight NLI head (black-box compatible).

### Gap 3: Multi-Turn Dialogue Hallucination Detection
Existing datasets (RAGTruth, HaluEval) focus on single-turn QA or summarization. Multi-turn dialogue hallucinations are understudied, especially where hallucinations accumulate across turns.
> **Thesis opportunity:** Extend RAGTruth-style annotation to multi-turn dialogue datasets.

### Gap 4: Real-Time Token-Level Detection During Streaming Generation
Current token-level methods (HaDes, LettuceDetect) operate on completed responses. No method detects hallucinations in real-time during streaming token generation.
> **Thesis opportunity:** Online hallucination detection using a lightweight probe that fires as each token is generated.

### Gap 5: Cross-Lingual Lightweight Verifiers
LettuceDetect has a multilingual version (EuroBERT) but it's undertested. Most benchmarks are English-only.
> **Thesis opportunity:** Evaluate or extend LettuceDetect/MiniCheck to Bangla, Arabic, or French using multilingual encoders.

### Gap 6: Synthetic Data Generation Quality for Training
Papers like MiniCheck use GPT-4 to generate synthetic training data. The quality, diversity, and potential biases of this data are not systematically studied.
> **Thesis opportunity:** Compare different synthetic data generation strategies and their effect on verifier performance.

### Gap 7: Calibration of Lightweight Verifiers
Most papers report accuracy/F1 but not calibration (confidence reliability). A well-calibrated verifier is more useful in production.
> **Thesis opportunity:** Analyze and improve calibration of lightweight verifiers using temperature scaling or Platt scaling.

### Gap 8: Hallucination Detection in Low-Resource Settings
Existing benchmarks require thousands of training examples. Low-resource scenarios (few-shot, new domains) are underexplored.
> **Thesis opportunity:** Few-shot adaptation of a pre-trained verifier using parameter-efficient fine-tuning (LoRA, prefix tuning).

---

---

# SECTION M — THESIS DIRECTIONS & PROTOTYPES

---

## M.1 Three Realistic Thesis Directions

### Direction 1 (Recommended for Undergraduates) — Extend LettuceDetect for Domain Adaptation
**Title:** "Domain-Adaptive Token-Level Hallucination Detection for RAG Systems"

**Core Idea:** Take LettuceDetect (ModernBERT + token classification) and adapt it to a specific domain (medical, legal, or Bengali text) using parameter-efficient fine-tuning (LoRA).

**Why It's Good:**
- Clear baseline (LettuceDetect)
- Well-defined evaluation (RAGTruth + domain-specific data)
- LoRA training fits on 8 GB VRAM
- Novel contribution: domain adaptation of token-level verifiers

**Key Steps:**
1. Reproduce LettuceDetect on RAGTruth
2. Collect or construct domain-specific hallucination data
3. Fine-tune with LoRA adapters
4. Compare vs. LettuceDetect zero-shot and full fine-tuning

---

### Direction 2 — Lightweight Two-Stage Verifier Pipeline
**Title:** "A Fast Two-Stage Lightweight Verifier for LLM Hallucination Detection"

**Core Idea:** Stage 1: Use semantic entropy probe (linear probe on hidden states) for fast filtering (≤5ms/example). Stage 2: Apply NLI-based verifier (MiniCheck or LettuceDetect) only to flagged examples. Combined system is faster than either alone.

**Why It's Good:**
- Novel pipeline architecture
- Quantifiable speedup over full NLI approach
- Clear ablation structure
- Applicable to production RAG systems

---

### Direction 3 — Weakly Supervised Lightweight Verifier with Synthetic Data
**Title:** "Training Lightweight Hallucination Verifiers Using LLM-Generated Weak Supervision"

**Core Idea:** Use an LLM (Llama-3-8B) to generate synthetic hallucination examples, then train a small encoder model (DeBERTa or ModernBERT) as a verifier. Focus on data quality: compare consistency filtering vs. direct LLM labeling.

**Why It's Good:**
- Addresses the lack of annotated data problem
- Systematically studies synthetic data quality
- Final verifier is lightweight and practical

---

## M.2 Three Novel Lightweight Verifier Architectures

### Architecture 1: Probe-Gated NLI Verifier (PGN)
```
Input: (Context C, Answer A)
       ↓
[LLM backbone, frozen]
       ↓
Hidden states at layer L
       ↓
Semantic Entropy Probe → Risk score r
       ↓
If r > threshold:
  → Full NLI verifier head (ModernBERT) → Final label
Else:
  → Return "Likely Grounded"

Cost: 2x faster than always-running NLI
```

### Architecture 2: Cross-Attention Lightweight Verifier
```
Context tokens: [c1, c2, ..., cn]
Answer tokens:  [a1, a2, ..., am]
       ↓
Lightweight encoder (DistilBERT or ModernBERT-base)
       ↓
Cross-attention: Answer tokens attend to context tokens
       ↓
Token classifier head per answer token
       ↓
Label: O / B-HAL / I-HAL per answer token

Key novelty: Explicit cross-attention supervision
```

### Architecture 3: Contrastive Verifier with Hard Negatives
```
Training:
  Positive pair: (Context, Faithful answer)
  Negative pair: (Context, Hallucinated answer)
  ↓
Contrastive fine-tuning of small encoder
  ↓
Verifier: cos_sim(context_emb, answer_emb) < threshold → Hallucination

Inference:
  Single encoder forward pass (very fast)
  Cosine similarity → binary decision
```

---

## M.3 Three Easy-to-Build Prototypes

### Prototype 1: Week 1–2 (Beginner)
**"SelfCheckGPT-NLI Replication + Baseline Comparison"**
- Replicate SelfCheckGPT-NLI using Hugging Face
- Evaluate on TruthfulQA and HaluEval-QA
- Compare: NLI variant vs. BERTScore variant
- Document results in a comparison table
- **Output:** Baseline comparison table, working code

### Prototype 2: Week 3–4 (Intermediate)
**"Fine-Tuned DeBERTa Verifier on HaluEval"**
- Download HaluEval-QA (10K examples)
- Fine-tune DeBERTa-v3-base as binary classifier (hallucinated/not)
- Input: "[CLS] context [SEP] answer [SEP]"
- Evaluate vs. SelfCheckGPT-NLI baseline
- **Output:** Trained verifier model, comparison table

### Prototype 3: Week 5–8 (Advanced)
**"LettuceDetect-style Token Verifier on RAGTruth"**
- Download RAGTruth dataset
- Fine-tune ModernBERT-base with token classification head
- Reproduce LettuceDetect numbers
- Add LoRA adapters and evaluate domain-specific performance
- **Output:** Production-quality lightweight verifier

---

## M.4 Three Publishable Improvement Ideas

### Idea 1: Cross-Lingual Lightweight Verifier
Extend LettuceDetect to low-resource languages using XLM-RoBERTa or mDeBERTa. Construct a multilingual RAG hallucination benchmark. Show that token-level detection transfers across languages.
> **Venue:** ACL/EMNLP 2025/2026, System Demonstration track

### Idea 2: Calibrated Uncertainty for Lightweight Verifiers
Apply isotonic regression or temperature scaling to MiniCheck/LettuceDetect to improve probability calibration. Show that calibrated confidence scores improve downstream decision-making (abstain when uncertain).
> **Venue:** EMNLP 2025/2026, Short Paper track

### Idea 3: Streaming Token-Level Hallucination Detection
Adapt Semantic Entropy Probes for streaming generation: fire at each token position with a cached context representation. No post-processing needed. Benchmark latency on consumer hardware.
> **Venue:** ACL 2026, System Demonstration or Short Paper

---

---

# SECTION N — RECOMMENDATIONS

---

## N.1 Best Datasets for Your Thesis

| Priority | Dataset | Why Use It |
|----------|---------|-----------|
| ⭐ Primary | RAGTruth | Token-level annotations, standard benchmark, used by LettuceDetect/Luna/HHEM |
| ⭐ Primary | HaluEval-QA | Large-scale, diverse hallucination types |
| ⭐ Secondary | TruthfulQA | Standard factuality benchmark; reviewers expect this |
| Secondary | SummaC | Summarization faithfulness; for cross-task evaluation |
| Optional | SCALE (MiniCheck) | Best multi-task benchmark for grounded verification |
| Optional | WikiBio | For SelfCheckGPT-style baseline |

## N.2 Best Lightweight Models for Your Verifier

| Rank | Model | Params | Context | Notes |
|------|-------|--------|---------|-------|
| 1 | ModernBERT-base | 149M | 8192 | Best accuracy/speed for RAG |
| 2 | DeBERTa-v3-base | 183M | 512 | Strong NLI baseline |
| 3 | DeBERTa-v3-large | 435M | 512 | Best accuracy in DeBERTa family |
| 4 | Flan-T5-base | 250M | 512 | Good for generation-based verification |
| 5 | DistilBERT | 66M | 512 | Fastest; lower accuracy |

## N.3 Best Evaluation Metrics

| Task | Primary Metric | Secondary Metric |
|------|---------------|-----------------|
| Binary hallucination detection | F1 | Balanced Accuracy |
| Token-level detection | Span-F1 | Token-F1 |
| Ranking (AUROC) | AUROC | PR-AUC |
| Multi-class detection | Macro-F1 | Precision@K |
| Calibration | ECE | Brier Score |

## N.4 Best Baseline Models

For your thesis, compare your verifier against these baselines in this order:

1. **SelfCheckGPT-NLI** — zero-resource black-box baseline
2. **HHEM-2.1** — lightweight industry-standard baseline
3. **AlignScore** — best lightweight context-free NLI baseline
4. **MiniCheck-DeBERTa** — best lightweight grounded verifier
5. **LettuceDetect** — current SOTA lightweight RAG verifier

---

---

# SECTION O — COMPLETE THESIS ROADMAP

---

## O.1 Problem Statement

> Large Language Models (LLMs) deployed in Retrieval-Augmented Generation (RAG) systems frequently generate outputs that are unsupported by or contradictory to the retrieved context — a phenomenon known as hallucination. Existing detection methods are either (a) computationally expensive (e.g., GPT-4-based FacTool), (b) require multiple LLM sampling passes (e.g., SelfCheckGPT), or (c) lack token-level granularity for real-time applications. This thesis proposes and evaluates a lightweight verifier model that performs token-level hallucination detection on LLM outputs in RAG settings, achieving competitive accuracy to state-of-the-art systems while operating at real-time speeds on consumer-grade hardware.

---

## O.2 Literature Review Structure

```
Chapter 2: Literature Review
│
├── 2.1 Hallucination in LLMs — Definition and Taxonomy
│   ├── Intrinsic vs Extrinsic (Ji et al., 2023) [A1]
│   ├── Factuality vs Faithfulness (Huang et al., 2025) [A2]
│   └── RAG-specific hallucinations (RAGTruth) [I1]
│
├── 2.2 Detection Methods Overview
│   ├── Retrieval-based (FActScore) [D1]
│   ├── Consistency-based (SelfCheckGPT) [C1]
│   └── Hidden-state-based (SAPLMA, MIND) [B1, F2]
│
├── 2.3 NLI as a Verification Foundation
│   ├── TRUE benchmark (Honovich et al.) [C2]
│   ├── AlignScore (Zha et al.) [C3]
│   └── SummaC (Laban et al.) [J1]
│
├── 2.4 Lightweight Verifier Models
│   ├── HHEM-2.1 [E2], Luna [E3]
│   ├── MiniCheck [C4], LettuceDetect [E1]
│   └── Small LLMs for detection [E4]
│
├── 2.5 Benchmarks and Evaluation
│   ├── TruthfulQA [B2], HaluEval [I2]
│   ├── RAGTruth [I1], SCALE [C4]
│   └── Evaluation metrics discussion
│
└── 2.6 Research Gaps and Motivation
    └── Position your thesis contribution
```

---

## O.3 Proposed Methodology

```
System Overview:

Input:
  Retrieved context C = {c1, c2, ..., cn}
  LLM-generated answer A = {a1, a2, ..., am}
  (Optional) Question Q

Step 1 — Preprocessing:
  Tokenize: [CLS] C [SEP] Q [SEP] A [SEP]
  Truncation: keep most recent context if > max_length

Step 2 — Lightweight Encoder:
  ModernBERT-base (149M) or DeBERTa-v3-base
  Produces contextual embeddings for all tokens

Step 3 — Token Classification Head:
  Linear layer: hidden_size → 3 classes
  Labels: O (Outside), B-HAL (Begin Hallucination), I-HAL (Inside)

Step 4 — Loss Function:
  Cross-entropy with class weights (hallucination is minority class)
  Optional: focal loss to address class imbalance

Step 5 — Inference:
  Token predictions → merge BIO spans → hallucinated spans
  Example-level: any B-HAL token → hallucinated example
  Score: fraction of tokens labeled as hallucinated

Output:
  Per-token labels, per-example label, confidence score
```

---

## O.4 System Architecture Diagram

```
 ┌─────────────────────────────────────────────────────────┐
 │                LIGHTWEIGHT VERIFIER SYSTEM               │
 │                                                         │
 │  Context      Question    LLM Answer                    │
 │    │              │           │                         │
 │    └──────────────┴───────────┘                         │
 │                   │                                     │
 │          [Tokenizer + Formatter]                        │
 │                   │                                     │
 │   [CLS] context tokens [SEP] question [SEP] answer [SEP]│
 │                   │                                     │
 │       [ModernBERT-base Encoder (frozen/fine-tuned)]     │
 │                   │                                     │
 │         Token-level contextual embeddings               │
 │                   │                                     │
 │          [Token Classification Head]                    │
 │          Linear(768 → 3): O / B-HAL / I-HAL             │
 │                   │                                     │
 │    Per-token predictions → BIO span extraction          │
 │                   │                                     │
 │       ┌───────────┴───────────────┐                     │
 │       │                           │                     │
 │  Example Label             Highlighted Spans            │
 │  (0=Grounded, 1=Hallucinated)   (token positions)       │
 └─────────────────────────────────────────────────────────┘
```

---

## O.5 Dataset Pipeline

```
Phase 1: Primary Dataset
  RAGTruth → 18K examples (QA + Summarization + Data-to-text)
  Split: 80% train, 10% dev, 10% test

Phase 2: Preprocessing
  - Tokenize with ModernBERT tokenizer
  - Map word-level labels to token-level labels (align with subwords)
  - Handle truncation: keep question + answer + last N context tokens
  - Balance classes: up-sample hallucinated examples (ratio 1:2)

Phase 3: Augmentation (Optional)
  - Generate synthetic examples using Llama-3-8B
  - Consistency filter: only keep examples where 2+ LLMs agree on label
  - Add to training set, evaluate on original test set

Phase 4: Additional Evaluation Datasets
  - HaluEval-QA: test zero-shot transfer
  - TruthfulQA: test factuality generalization
  - Custom domain dataset (if doing domain adaptation)
```

---

## O.6 Training Pipeline

```python
# Pseudocode for Training

# 1. Model Setup
model = AutoModelForTokenClassification.from_pretrained(
    "answerdotai/ModernBERT-base",
    num_labels=3  # O, B-HAL, I-HAL
)

# 2. Data Collation
collator = DataCollatorForTokenClassification(tokenizer)

# 3. Training Arguments (fits 8 GB VRAM)
training_args = TrainingArguments(
    output_dir="./verifier_v1",
    num_train_epochs=5,
    per_device_train_batch_size=16,   # reduce if OOM
    gradient_accumulation_steps=2,    # effective batch=32
    learning_rate=2e-5,
    warmup_ratio=0.1,
    evaluation_strategy="epoch",
    fp16=True,                         # saves ~50% VRAM
    save_strategy="best",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
)

# 4. Class Weights (handle imbalance)
class_weights = torch.tensor([0.1, 1.5, 1.5])  # O downweighted

# 5. Custom Trainer
trainer = WeightedTrainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,
    data_collator=collator,
    compute_metrics=compute_f1_metrics,
    class_weights=class_weights,
)

# 6. Train
trainer.train()
```

---

## O.7 Evaluation Strategy

```
Metric Set 1: Token-Level (primary for lightweight verifier)
  - Token-F1 (harmonic mean of precision/recall per token)
  - Span-F1 (matching hallucinated spans, exact and partial)

Metric Set 2: Example-Level (secondary)
  - Binary F1 (hallucinated/not-hallucinated)
  - Balanced Accuracy
  - AUC-ROC

Metric Set 3: Efficiency
  - Inference time (ms per example)
  - GPU memory usage (MB)
  - Model parameter count
  - Examples/second throughput

Baseline Comparisons:
  - SelfCheckGPT-NLI (paper C1)
  - HHEM-2.1 (paper E2)
  - MiniCheck-DeBERTa (paper C4)
  - LettuceDetect-base (paper E1)  ← SOTA baseline

Statistical Significance:
  - Bootstrap confidence intervals (N=1000)
  - McNemar's test for paired comparison
```

---

## O.8 Expected Challenges

| Challenge | Mitigation Strategy |
|-----------|-------------------|
| Limited labeled data | Start with RAGTruth (18K); use weak supervision for augmentation |
| Class imbalance (few hallucinations) | Focal loss, class weights, up-sampling |
| Long context truncation | ModernBERT's 8192-token window helps; truncate context, not answer |
| GPU memory constraints | Use fp16, gradient checkpointing, batch size 8–16 |
| Subword-to-word alignment | Use `word_ids()` from HF tokenizer for label alignment |
| Overfitting on small domains | LoRA adapters instead of full fine-tuning |
| Evaluation on proprietary LLMs | Use pre-generated RAGTruth outputs (LLM not needed at eval) |

---

## O.9 Six-Month Timeline

| Month | Milestone | Deliverable |
|-------|-----------|-------------|
| **Month 1** | Literature review, dataset collection | Literature review chapter draft (this guide) |
| **Month 2** | Baseline reproduction (SelfCheckGPT, HHEM) | Baseline comparison table, working code |
| **Month 3** | Implement and train primary verifier | Trained model checkpoint, dev set results |
| **Month 4** | Evaluation, ablation studies, comparison | Full evaluation table across all baselines/datasets |
| **Month 5** | Writing thesis chapters (Intro, Method, Results) | Thesis draft (Chapters 1–4) |
| **Month 6** | Revision, Discussion, Conclusion, submission | Final thesis, poster, possible paper draft |

### Weekly Breakdown (Month 1–2)

```
Week 1:  Read papers A1, A2, B1, C1, D1 (survey + foundational)
Week 2:  Read papers C4, E1, E2, I1 (lightweight verifiers + RAGTruth)
Week 3:  Set up environment, download RAGTruth and HaluEval
Week 4:  Implement SelfCheckGPT-NLI baseline, evaluate
Week 5:  Implement HHEM-2.1 baseline, compare to SelfCheckGPT
Week 6:  Implement fine-tuned DeBERTa classifier, evaluate
Week 7:  Train ModernBERT-base token classifier, evaluate
Week 8:  Ablation studies (architecture, data size, context window)
```

---

## O.10 Possible Publication Venues

| Venue | Type | Deadline (approx.) | Difficulty |
|-------|------|--------------------|-----------|
| ACL Rolling Review | Full/Short paper | Rolling monthly | Hard |
| EMNLP 2026 | Full paper | May 2026 | Hard |
| COLING 2026 Industry Track | Short paper | Sep 2025 | Medium |
| SemEval (Shared Task papers) | Workshop paper | Feb 2026 | Medium |
| EACL Student Research Workshop | Short paper | Oct 2025 | Easy |
| arXiv (preprint) | Technical report | Anytime | Easy |

---

---

# SECTION P — MUST-READ LIST

---

## P.1 Absolute Must-Reads (Start Here)

These 8 papers form the foundation. Read in order.

| # | Paper | Why First |
|---|-------|-----------|
| 1 | Ji et al. 2023 (A1) — Survey NLG Hallucination | Gives you the taxonomy and vocabulary |
| 2 | TruthfulQA B2 | Understand the benchmark you'll evaluate on |
| 3 | SelfCheckGPT C1 | The most cited detection method; understand deeply |
| 4 | FActScore D1 | Retrieval + NLI pipeline; foundation of many methods |
| 5 | Huang et al. 2025 (A2) — LLM Survey | Modern comprehensive overview |
| 6 | RAGTruth I1 | Your primary dataset; understand the annotation scheme |
| 7 | MiniCheck C4 | Closest to your thesis; read as "prior work" |
| 8 | LettuceDetect E1 | Current SOTA you improve upon |

## P.2 Important Background (Read Next)

| # | Paper | Why |
|---|-------|-----|
| 9 | SAPLMA B1 | Hidden-state approach; simple and important |
| 10 | Semantic Uncertainty G2 | Theoretical foundation for uncertainty-based detection |
| 11 | TRUE C2 | Justifies NLI as verifier backbone |
| 12 | AlignScore C3 | Important baseline; easy to implement |
| 13 | HHEM E2 | Industry-standard baseline |
| 14 | Semantic Entropy Probes F3 | Efficient white-box approach |
| 15 | MIND F2 | Unsupervised hidden-state detection |
| 16 | HaluEval I2 | Second evaluation benchmark |
| 17 | SummaC J1 | NLI aggregation strategy for summarization |

## P.3 Advanced Reading (After Implementation)

| # | Paper | Why |
|---|-------|-----|
| 18 | EigenScore/INSIDE F1 | Spectral hidden-state analysis |
| 19 | LRP4RAG I3 | Interpretability-based RAG detection |
| 20 | HaDes H2 | First token-level benchmark (historical context) |
| 21 | RAGAS D2 | RAG evaluation framework |
| 22 | Do LLMs Know H1 | Token-level hidden-state probing |
| 23 | Small LLMs E4 | Weak supervision strategy |

---

---

# APPENDIX — QUICK REFERENCE CHEATSHEET

---

## Key Terminology for Your Thesis

| Term | Definition | Introduced By |
|------|-----------|---------------|
| Hallucination | LLM output inconsistent with facts or context | Ji et al. 2023 |
| Intrinsic hallucination | Contradicts the source/context | Ji et al. 2023 |
| Extrinsic hallucination | Cannot be verified from source | Ji et al. 2023 |
| Factuality hallucination | Inconsistent with world knowledge | Huang et al. 2025 |
| Faithfulness hallucination | Inconsistent with provided context | Huang et al. 2025 |
| Lightweight verifier | Small model (<500M params) for hallucination detection | This thesis |
| Token-level detection | Labels each output token as hallucinated or not | HaDes 2022 |
| NLI | Natural Language Inference; entailment/contradiction classification | Standard NLP |
| RAG | Retrieval-Augmented Generation | Lewis et al. 2020 |
| Semantic entropy | Uncertainty over semantic equivalence classes | Kuhn et al. 2023 |
| Probing classifier | Small model trained on frozen LLM representations | Azaria & Mitchell 2023 |

---

## Tools & Libraries Cheatsheet

```bash
# Install key libraries
pip install selfcheckgpt           # SelfCheckGPT
pip install lettucedetect          # LettuceDetect
pip install alignscore             # AlignScore
pip install ragas                  # RAGAS evaluation
pip install transformers datasets  # HuggingFace
pip install torch                  # PyTorch

# Key Hugging Face models
answerdotai/ModernBERT-base         # LettuceDetect backbone
microsoft/deberta-v3-base           # DeBERTa verifier
google/flan-t5-base                 # HHEM backbone
cross-encoder/nli-deberta-v3-base   # NLI model for SelfCheckGPT
potsawee/selfcheckgpt               # SelfCheckGPT

# Key datasets on Hugging Face
json/RAGTruth: "ParticleMedia/RAGTruth"
HaluEval: "pminervini/HaluEval"
TruthfulQA: "truthfulqa/truthful_qa"
```

---

*End of Literature Review Guide*  
*Prepared for thesis: "Hallucination Detection in LLM Outputs Using a Lightweight Verifier Model"*  
*Coverage: 2022–2026 | ~25 core papers | All major categories covered*
