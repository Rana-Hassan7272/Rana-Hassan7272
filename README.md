# Muhammad Hassan Shahbaz

**AI/ML Engineer** building production-grade intelligent systems — from transformer internals to deployed multi-agent platforms.

Final year CS student. Three years of freelance AI delivery. Two OSS contributions to vLLM and LiteLLM. One Kaggle competition (top ~8% out of 4000+ teams). Two published ML research articles. Five major AI systems shipped end-to-end.

---

## What I Build

I specialize in the full AI engineering stack: data pipelines → ML training → LLM/RAG systems → multi-agent orchestration → MLOps → production deployment. I don't stop at notebooks.

---

## Featured Projects

### FinGuard AI — Pakistan's First Automated Personal Finance Platform
`FastAPI` `Celery` `BERT` `LSTM` `LangGraph` `Expo` `Supabase` `Upstash Redis`

Final Year Project. Co-built with a teammate over ~8 months.

The only Pakistani app that simultaneously captures transactions from SMS, push notifications, Gmail, and OCR/PDF — deduplicates across all sources, categorizes via a 7-layer merchant intelligence pipeline (MCC → GPS → community knowledge graph → BERT), forecasts spending with LSTM, detects fraud with Isolation Forest, and delivers Islamic finance advisory (Zakat, Halal screening) through a multi-agent AI advisor called Finni.

**Numbers that matter:**
- BERT categorization: F1 88.74%, Acc 89.26%
- Parser accuracy across 6 Pakistani banks: 91.1% (214/235 golden set)
- LSTM: MAE < 25% on 20/21 spending categories
- Isolation Forest: F1 88.72%, AP 95.13%
- RAG KB: 102 docs, 69,490 child chunks, hybrid BM25 + dense + RRF
- API smoke test: 20/20 concurrent requests, avg 1,321ms, p95 1,660ms
- Stack: Railway + Alibaba ECS + Supabase + Upstash + Expo EAS

Private repo (FYP submission). Architecture and benchmarks documented in README.

---

### FinGuard RAG — Multilingual Financial Advisory RAG System
`Python` `FAISS` `BM25` `LangChain` `Groq` `Gradio` `HuggingFace`

Production multilingual RAG for Pakistani finance queries — the first system handling Roman Urdu + Urdu script + English in a single retrieval pipeline.

Fine-tuned `paraphrase-multilingual-mpnet-base-v2` on 2,752 domain-specific examples with hard negative mining, achieving Acc@1 **93.9%** (+21pts over zero-shot baseline). Built dual FAISS+BM25 indexes with RRF fusion, cross-encoder reranking, adaptive confidence gating, and two-level semantic cache (L1 ~5ms, L2 ~130ms).

**HuggingFace assets:**
- Model: `hassan7272/urdu-finance-embeddings` (455 downloads/mo)
- Dataset: `hassan7272/urdu-finance-qa` (1,510 QA pairs, 46 downloads/mo)
- Live demo: `hassan7272/finguard-rag` (Gradio Space)

Also published a **research article** analyzing why high retrieval accuracy doesn't guarantee correct answers in production RAG systems. [Read it →](https://tinyurl.com/rag-paper)

---

### PulmoAI Doctor Assistant — Multi-Agent Medical Diagnostic System
`FastAPI` `LangGraph` `React` `PyTorch` `XGBoost` `FAISS` `PostgreSQL` `Docker`

Automated full pulmonology diagnostic workflow: patient intake → emergency detection → test collection → RAG diagnosis → treatment planning → PDF report generation — all via 10 specialized LangGraph agents with a hybrid intent router.

**ML models:**
- EfficientNet-B3 X-ray classifier: 87.82% accuracy, macro-F1 86.97%
- XGBoost spirometry ensemble: 98.38% accuracy
- Voting ensemble CBC analyzer: 99.83% accuracy

**Production:** Frontend on Vercel, backend on HuggingFace Spaces (Docker, CPU 16GB). 94 tests passing, 96.6% pass rate.

---

### MLOpsPipelineSuite — End-to-End ML Platform
`FastAPI` `MLflow` `Prefect` `Prometheus` `Grafana` `Docker` `Kubernetes` `Terraform` `AWS Lambda`

Most ML projects end at training. This one covers the full lifecycle: data ingestion → training → experiment tracking → model registry → A/B serving → drift monitoring → auto-retraining → cloud deployment.

Three algorithms built from scratch (not sklearn wrappers): Logistic Regression, K-Means, Isolation Forest — each with custom enhancements.

**Notable results vs sklearn:**
- LR: Recall +17.7%, F1 +7.0%
- Isolation Forest: Avg Precision +39.3%, Recall +22.2%
- K-Means: 47× faster training at identical quality

Live AWS serverless endpoint. K8s cluster with HPA, PDB, NetworkPolicy, CronJob retraining.

---

### NanoGPT Lab + LLM Inference Lab — GPT From Scratch to Production Serving
`PyTorch` `HuggingFace` `vLLM` `FastAPI` `React` `Docker` `Render` `Vercel`

Two repos, one unified scope: build a GPT from mathematical first principles, then optimize it for production inference at scale.

NanoGPT Lab implements BPE tokenization, RoPE/ALiBi attention, GQA, FlashAttention, SwiGLU, KV-cache, LoRA fine-tuning — all from scratch in pure PyTorch. LoRA rank=8 achieves -27.7 perplexity vs baseline at 0.896% of full parameter count.

LLM Inference Lab benchmarks KV-cache (10.25× speedup at 1024 context), static batching (8.66× throughput), vLLM (3.51× vs manual at batch=1), and precision tiers (4-bit/8-bit/FP16) on Tesla T4.

Also published a **research article** deriving KV-cache complexity from first principles and validating against real GPU benchmarks. [Read it →](https://tinyurl.com/kv-cache-paper)

Live dashboards on Vercel.

---

### SignalDraft — Human-in-the-Loop Social Media Automation
`Python` `LangGraph` `Streamlit` `PostgreSQL` `X OAuth 2.0`

Six-agent LangGraph pipeline: research live signals (HN + RSS) → AI-draft tweet → hard human approval gate → publish to X. Nothing auto-posts. Human control where it matters, automation where it helps.

Gemini primary → Groq automatic fallback. PKCE OAuth, Fernet-encrypted token storage, per-user rate limits, server-side audit log. Live at signaldraft.streamlit.app.

---

## Open Source Contributions

### vLLM (40k+ stars) — PR #42557
Fixed a silent benchmark failure where `benchmark_serving_multi_turn.py` produced all-zero throughput metrics against reasoning models (Qwen3, DeepSeek-R1). Root cause: `max_tokens` budget fully consumed by model thinking phases, leaving zero tokens for visible output.

Added `--disable-thinking` flag and `--extra-request-body` passthrough. Added p50=0 warning pointing users to the fix. Addressed Gemini code review feedback (setdefault priority, non-dict JSON guard).

### LiteLLM (1.3k+ open issues) — PR #27998
Fixed three compounding bugs causing Anthropic batch API to record $0 cost for all completed jobs. Root causes: wrong API endpoint routing for `msgbatch_*` IDs, Anthropic JSONL format not translated to OpenAI format before cost calculation, and empty-dict fallback bypassing global pricing table. Four unit tests added.

---

## Kaggle Competition

**BirdCLEF+ 2026** — Acoustic Species Identification
- Private LB: **0.92921** | Best score: **0.93322**
- ~4,000+ participating teams

Multi-stage ensemble: PERCH v2 ONNX embeddings → ProtoSSM (bidirectional SSM + prototype learning) → ResidualSSM correction → pseudo-labeled MLP probes → SED ensemble → rank averaging. Metadata-aware ecological priors (site/hour). Full pipeline: ~1 minute inference.

---

## Research & Writing

Published on Medium:

- **Beyond Retrieval: What It Actually Takes to Build RAG That Works** — analyzes six production failure modes in multilingual RAG: retrieval-answerability misalignment, context sufficiency gaps, Roman Urdu representation failures, hard negative trade-offs, relevance-utility gaps, hallucination despite retrieval. [Read →](https://tinyurl.com/rag-paper)

- **KV-Cache Optimization Deep Dive** — derives autoregressive attention complexity from first principles, formulates analytical latency models, identifies cache crossover thresholds, validates against Tesla T4 benchmarks. [Read →](https://tinyurl.com/kv-cache-paper)

---

## Skills

**Core:** Python · PyTorch · Transformers · LangChain · LangGraph · FastAPI · React · Expo

**ML/DL:** BERT · LSTM · Isolation Forest · EfficientNet · XGBoost · scikit-learn · LoRA/QLoRA · MLflow

**LLM/RAG:** RAG pipelines · FAISS · BM25 · RRF · reranking · multi-agent systems · LlamaIndex · vLLM · fine-tuning

**MLOps/Infra:** Docker · Kubernetes · Terraform · AWS · GitHub Actions · Prometheus · Grafana · Prefect · Celery

**Data:** Supabase · PostgreSQL · Redis · SQLAlchemy · Pandas · NumPy

---

## DSA & Problem Solving

LeetCode: **101 problems solved** · 34 Easy / 50 Medium / 17 Hard · 97.2% acceptance · beats 80.3%

Includes 60 DSA + OOP problems and 40 SQL problems.

[LeetCode Profile →](https://leetcode.com/u/cZnGrMXlTO/)

---

## Certifications

- Deep Learning Specialization — Andrew Ng, DeepLearning.AI
- MLOps Specialization — DeepLearning.AI
- Generative AI with LLMs — DeepLearning.AI + AWS
- AWS Machine Learning Specialty Preparation
- Google Cloud Professional Data Engineer

---

## Achievement

**NSCT (National Skill Competency Test) — 92.2nd percentile** (top ~8% nationally, HEC Pakistan)

Problem Solving & Analytics: 17/20 · Web Development: 8/10 · AI/ML & Data Analytics: 7/10

Appeared without targeted preparation as a live benchmark of current skills. [Result →](https://tinyurl.com/nsct-result)

---

## Find Me

[LinkedIn](https://www.linkedin.com/in/muhammad-hassan-shahbaz-61b524311) · [Medium](https://tinyurl.com/medium-papers) · [Portfolio](https://muhammadhassanshahbaz.vercel.app/) · [LeetCode](https://leetcode.com/u/cZnGrMXlTO/)
