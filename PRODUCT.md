# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
- **Primary users:** Hong Kong compliance officers and legal/risk analysts at SFC-licensed firms (Licensed Corporations and SFC-licensed VASPs) performing rapid regulatory lookups, cross-document citation checks, and compliance memo verification.
- **Secondary audience:** Technical reviewers, recruiters, and stakeholders evaluating the system as a high-craft portfolio/demo of a production-grade financial compliance RAG product.

## Product Purpose
Enable compliance professionals to ask natural-language questions across Hong Kong financial regulations and receive concise, citation-verified answers grounded strictly in official regulatory text. Success means every factual claim can be audited back to its exact document, version status (`current` vs. `superseded`), paragraph/section, and PDF page — while out-of-scope questions are refused and false premises are explicitly corrected rather than hallucinated.

## Positioning
Audit-grade verifiability over Hong Kong financial regulations: version-aware retrieval across current and superseded SFC/HKMA guidelines and HK ordinances, programmatic verification of every inline citation against retrieved source chunks, deterministic composite confidence scoring with transparent breakdowns, and two-stage abstention on out-of-scope or unsupported queries.

## Operating Context
- Local-first FastAPI web application (`python -m src.web --port 8000`) designed to also be hosted cleanly without heavy infrastructure or external vector database servers.
- Used alongside official Hong Kong regulatory PDFs (SFC Codes of Conduct, AML/CFT Guidelines, Circulars, HKMA AML-2, and e-Legislation Ordinances) during research, compliance checks, and live demos.
- Every answer surface must display a clear informational/legal disclaimer (not formal legal advice) and preserve exact source/page provenance.

## Capabilities and Constraints
- **Confirmed capabilities:**
  - Manifest-driven PDF ingestion (`src/ingest.py`) with SHA verification, TOC/heading extraction, and paragraph/statute reference tagging across 18 documents (1,555 pages, 3,538 chunks).
  - Hybrid BM25 + local Hugging Face semantic search (`BAAI/bge-small-en-v1.5`) + local cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) + neighbor/footnote expansion.
  - Structured JSON generation with programmatic citation verification, deterministic composite confidence scoring (`0–100%` + `high`/`medium`/`low` band + breakdown), and two-stage abstention (`answered`, `partial`, `refused`, `false_premise_corrected`).
  - Full extracted PDF page viewer (`/api/page/{doc_id}/{page_number}`) and one-click benchmark presets from `eval/questions.json`.
  - Automated evaluation harness (`src/eval.py`) with 22 corpus-grounded questions (`eval/questions.json`, `v0.2`) and optional `--judge` LLM rubric grading.
- **Constraints & open decisions:**
  - **Language scope:** Strictly English Hong Kong regulatory PDFs for now; Traditional Chinese support is undecided.
  - **Naming / branding:** No official product name or brand commitments established yet (open to naming later).
  - **Legal disclaimer:** Must always state that outputs are for informational/research purposes and do not constitute formal legal advice.

## Evidence on Hand
- **Corpus:** 18 official English Hong Kong regulatory PDFs in `data/raw/` indexed by `data/manifest.csv` (SFC Code of Conduct 2026 & 2024 superseded, Fund Manager CoC, LC/VASP AML/CFT Guideline 2023 & 2021 superseded, Associated Entities AML Guideline 2023 & 2021 superseded, SFC Circulars `25EC62`/`26EC2`/`26EC77`, HKMA `AML-2`, and HK Ordinances Cap. 405, 455, 526, 537, 571 selected, 575, 615).
- **Evaluation benchmark:** `eval/questions.json` (`v0.2`, 22 verified questions) and `eval/results/latest.json` (100% source recall@8 across all 19 source-bearing questions, 100% citation validity, 43 passing unit tests).
- **Prototype UI:** Single-HTML FastAPI prototype in `src/web.py`.
- **Absences not to fabricate:** No customer testimonials, user counts, enterprise client logos, SLA guarantees, or formal legal accreditation claims.

## Product Principles
1. **Evidence over fluency:** Every factual claim must map programmatically to a verified source chunk; uncited or invalid claims are flagged or stripped.
2. **Transparent uncertainty:** Confidence is computed deterministically from retrieval, reranking, and citation signals — never opaque LLM self-ratings — and shown with its breakdown.
3. **Version and jurisdiction precision:** Current vs. superseded regulations and SFC vs. HKMA entity scopes are explicit first-class signals, never buried in prose.
4. **Honest abstention:** Refuse out-of-scope rules and correct false premises explicitly instead of guessing.
5. **Auditability in one click:** Every inline citation leads directly to the underlying excerpt and full source page text.
