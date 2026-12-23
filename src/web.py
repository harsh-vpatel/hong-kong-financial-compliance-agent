"""Minimal FastAPI + single-HTML Web UI prototype for the HK Compliance RAG Agent.

Usage:
    python -m src.web
    python -m src.web --port 8000 --llm auto
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.agent import ComplianceAgent, LLMProvider, _default_use_reranker, get_llm
from src.index import DEFAULT_INDEX_DIR
from src.retriever import HybridRetriever, get_reranker

load_dotenv()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PAGES_PATH = PROJECT_ROOT / "data" / "processed" / "pages.jsonl"
DEFAULT_QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=20)


def _load_page_store(pages_path: Path) -> dict[tuple[str, int], dict[str, Any]]:
    store: dict[tuple[str, int], dict[str, Any]] = {}
    if not pages_path.exists():
        return store
    with pages_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            store[(rec["doc_id"], int(rec["page_number"]))] = rec
    return store


def _load_presets(questions_path: Path) -> list[dict[str, str]]:
    if not questions_path.exists():
        return []
    data = json.loads(questions_path.read_text(encoding="utf-8"))
    return [
        {
            "id": q["id"],
            "category": q.get("category", ""),
            "question": q["question"],
        }
        for q in data.get("questions", [])
    ]


_INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>HK Financial Compliance RAG — Prototype</title>
  <style>
    * { box-sizing: border-box; }
    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      max-width: 960px;
      margin: 0 auto;
      padding: 24px 16px 64px;
      background: #f7f8fa;
      color: #1f2937;
      line-height: 1.5;
    }
    header { margin-bottom: 20px; border-bottom: 1px solid #e5e7eb; padding-bottom: 12px; }
    h1 { margin: 0 0 6px; font-size: 1.45rem; }
    .meta-bar { font-size: 0.85rem; color: #4b5563; display: flex; gap: 16px; flex-wrap: wrap; }
    .card {
      background: #fff;
      border: 1px solid #e5e7eb;
      border-radius: 8px;
      padding: 16px;
      margin-bottom: 16px;
    }
    textarea {
      width: 100%;
      min-height: 76px;
      padding: 10px 12px;
      font: inherit;
      border: 1px solid #d1d5db;
      border-radius: 6px;
      resize: vertical;
    }
    .controls {
      display: flex;
      align-items: center;
      justify-content: space-between;
      margin-top: 10px;
      gap: 12px;
      flex-wrap: wrap;
    }
    button {
      background: #1d4ed8;
      color: #fff;
      border: none;
      border-radius: 6px;
      padding: 8px 16px;
      font: inherit;
      font-weight: 500;
      cursor: pointer;
    }
    button:disabled { opacity: 0.55; cursor: wait; }
    button.secondary {
      background: #f3f4f6;
      color: #1f2937;
      border: 1px solid #d1d5db;
      font-weight: 400;
      padding: 4px 10px;
      font-size: 0.82rem;
    }
    button.secondary:hover { background: #e5e7eb; }
    .presets { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }
    .badge {
      display: inline-block;
      padding: 2px 8px;
      border-radius: 999px;
      font-size: 0.75rem;
      font-weight: 600;
    }
    .badge.current { background: #dcfce7; color: #166534; }
    .badge.superseded { background: #fef3c7; color: #92400e; }
    .badge.refused { background: #fee2e2; color: #991b1b; }
    .badge.partial { background: #fef3c7; color: #92400e; }
    .badge.premise { background: #ede9fe; color: #5b21b6; }
    .badge.answered { background: #dcfce7; color: #166534; }
    .badge.info { background: #dbeafe; color: #1e40af; }
    .badge.confidence-high { background: #dcfce7; color: #166534; }
    .badge.confidence-medium { background: #fef3c7; color: #92400e; }
    .badge.confidence-low { background: #fee2e2; color: #991b1b; }
    .badge.cited { background: #dbeafe; color: #1e40af; }
    .badge.uncited { background: #f3f4f6; color: #6b7280; }
    .status-banner {
      margin-top: 12px;
      padding: 10px 12px;
      border-radius: 6px;
      font-size: 0.9rem;
      border: 1px solid transparent;
    }
    .status-banner strong { display: block; margin-bottom: 2px; }
    .status-banner.banner-partial {
      background: #fffbeb;
      border-color: #fcd34d;
      color: #92400e;
    }
    .status-banner.banner-premise {
      background: #f5f3ff;
      border-color: #c4b5fd;
      color: #5b21b6;
    }
    .status-banner.banner-refused {
      background: #fef2f2;
      border-color: #fecaca;
      color: #991b1b;
    }
    .confidence-details {
      margin-top: 10px;
      font-size: 0.85rem;
      background: #f9fafb;
      border: 1px solid #e5e7eb;
      border-radius: 6px;
      padding: 8px 12px;
    }
    .confidence-details summary {
      cursor: pointer;
      font-weight: 600;
      color: #374151;
    }
    .confidence-grid {
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
      gap: 8px;
      margin-top: 8px;
    }
    .metric-box {
      background: #fff;
      border: 1px solid #e5e7eb;
      border-radius: 5px;
      padding: 6px 8px;
    }
    .metric-label { font-size: 0.75rem; color: #6b7280; }
    .metric-val { font-weight: 600; color: #111827; }
    .confidence-reason {
      margin-top: 8px;
      color: #4b5563;
      font-size: 0.82rem;
    }
    .answer-text { white-space: pre-wrap; margin-top: 12px; }
    .inline-cite-group {
      display: inline-flex;
      align-items: center;
      gap: 1px;
      vertical-align: baseline;
      margin: 0 1px;
    }
    .inline-cite-btn {
      display: inline-block;
      background: #dbeafe;
      color: #1e40af;
      border: 1px solid #93c5fd;
      border-radius: 4px;
      padding: 0 5px;
      font-size: 0.78rem;
      font-weight: 600;
      line-height: 1.4;
      cursor: pointer;
    }
    .inline-cite-btn:hover { background: #bfdbfe; }
    .inline-cite-page {
      display: inline-block;
      background: #f3f4f6;
      color: #374151;
      border: 1px solid #d1d5db;
      border-radius: 4px;
      padding: 0 4px;
      font-size: 0.72rem;
      line-height: 1.4;
      cursor: pointer;
    }
    .inline-cite-page:hover { background: #e5e7eb; color: #111827; }
    .source-id-badge {
      display: inline-block;
      background: #1d4ed8;
      color: #fff;
      border-radius: 4px;
      padding: 1px 6px;
      font-size: 0.78rem;
      font-weight: 700;
      margin-right: 4px;
    }
    .citation {
      border: 1px solid #e5e7eb;
      border-left: 4px solid #d1d5db;
      border-radius: 6px;
      padding: 10px 12px;
      margin-top: 10px;
      background: #fafafa;
      transition: box-shadow 0.2s ease, background-color 0.2s ease;
    }
    .citation.citation-cited {
      border-left-color: #1d4ed8;
      background: #ffffff;
    }
    .citation.citation-uncited {
      border-left-color: #d1d5db;
      background: #fafafa;
      opacity: 0.85;
    }
    .citation.highlight {
      box-shadow: 0 0 0 2px #2563eb;
      background: #eff6ff;
      opacity: 1;
    }
    .citation-head {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 8px;
      flex-wrap: wrap;
      font-size: 0.88rem;
    }
    .snippet {
      margin-top: 8px;
      font-size: 0.85rem;
      color: #374151;
      white-space: pre-wrap;
      background: #fff;
      padding: 8px;
      border-radius: 4px;
      border: 1px solid #f3f4f6;
    }
    .error { color: #b91c1c; background: #fef2f2; border-color: #fecaca; }
    dialog {
      max-width: 780px;
      width: 92%;
      border: 1px solid #d1d5db;
      border-radius: 8px;
      padding: 16px;
    }
    dialog pre {
      white-space: pre-wrap;
      font-family: inherit;
      font-size: 0.88rem;
      max-height: 65vh;
      overflow-y: auto;
      background: #f9fafb;
      padding: 12px;
      border-radius: 6px;
      border: 1px solid #e5e7eb;
    }
  </style>
</head>
<body>
  <header>
    <h1>Hong Kong Financial Compliance Agent (Prototype)</h1>
    <div class="meta-bar" id="healthBar">Loading index status...</div>
  </header>

  <section class="card">
    <form id="askForm">
      <textarea id="questionInput" placeholder="Ask a question about SFC Codes/Guidelines/Circulars, HKMA AML-2, or HK Ordinances (e.g., Cap. 615)..."></textarea>
      <div class="controls">
        <label style="font-size: 0.88rem;">
          Top-K chunks:
          <input id="topK" type="number" min="1" max="20" value="8" style="width: 56px; padding: 4px;" />
        </label>
        <button id="submitBtn" type="submit">Ask Agent</button>
      </div>
    </form>
    <div style="margin-top: 12px; font-size: 0.82rem; color: #6b7280;">Sample benchmark prompts:</div>
    <div class="presets" id="presets"></div>
  </section>

  <section class="card" id="resultCard" style="display: none;">
    <div style="display: flex; align-items: center; gap: 8px; flex-wrap: wrap;">
      <strong>Answer</strong>
      <span id="statusBadges"></span>
    </div>
    <div id="statusBanner" class="status-banner" style="display: none;"></div>
    <details class="confidence-details" id="confidenceDetails" style="display: none;">
      <summary>Confidence &amp; Citation Verification Breakdown</summary>
      <div id="confidenceBody"></div>
    </details>
    <div class="answer-text" id="answerText"></div>
  </section>

  <section class="card" id="citationsCard" style="display: none;">
    <strong id="citationsHeading">Retrieved Sources</strong>
    <div id="citationsList"></div>
  </section>

  <dialog id="pageModal">
    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
      <strong id="modalTitle">Page</strong>
      <button class="secondary" id="closeModal" type="button">Close</button>
    </div>
    <pre id="modalBody"></pre>
  </dialog>

  <script>
    const healthBar = document.getElementById("healthBar");
    const presetsEl = document.getElementById("presets");
    const askForm = document.getElementById("askForm");
    const questionInput = document.getElementById("questionInput");
    const topKInput = document.getElementById("topK");
    const submitBtn = document.getElementById("submitBtn");
    const resultCard = document.getElementById("resultCard");
    const statusBadges = document.getElementById("statusBadges");
    const statusBanner = document.getElementById("statusBanner");
    const confidenceDetails = document.getElementById("confidenceDetails");
    const confidenceBody = document.getElementById("confidenceBody");
    const answerText = document.getElementById("answerText");
    const citationsCard = document.getElementById("citationsCard");
    const citationsHeading = document.getElementById("citationsHeading");
    const citationsList = document.getElementById("citationsList");
    const pageModal = document.getElementById("pageModal");
    const modalTitle = document.getElementById("modalTitle");
    const modalBody = document.getElementById("modalBody");
    document.getElementById("closeModal").onclick = () => pageModal.close();

    let currentCitationMap = new Map();

    function escapeHtml(str) {
      return String(str ?? "").replace(/[&<>"']/g, s => ({
        "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;"
      }[s]));
    }

    function formatRatio(val) {
      if (typeof val !== "number" || Number.isNaN(val)) return "N/A";
      return `${Math.round(val * 100)}% (${val.toFixed(2)})`;
    }

    function highlightSource(sourceId) {
      const target = document.getElementById(`source-${sourceId}`);
      if (!target) return;
      for (const el of citationsList.querySelectorAll(".citation.highlight")) {
        el.classList.remove("highlight");
      }
      target.classList.add("highlight");
      target.scrollIntoView({ behavior: "smooth", block: "center" });
    }

    function renderAnswerWithCitations(rawAnswer, citationMap) {
      const escaped = escapeHtml(rawAnswer || "");
      return escaped.replace(/\[(\d+)\]/g, (match, numStr) => {
        const id = Number(numStr);
        const cit = citationMap.get(id);
        if (!cit) return match;
        const pages = cit.page_start === cit.page_end
          ? `p. ${cit.page_start}`
          : `pp. ${cit.page_start}-${cit.page_end}`;
        const label = `${cit.doc_id} (${pages})`;
        return (
          `<span class="inline-cite-group">` +
          `<button type="button" class="inline-cite-btn" data-source-id="${id}" title="Jump to Source [${id}]: ${escapeHtml(label)} (double-click to view page)">[${id}]</button>` +
          `<button type="button" class="inline-cite-page" data-source-id="${id}" title="Open Source [${id}] ${escapeHtml(pages)} in page viewer" aria-label="View page ${cit.page_start} of Source ${id}">↗</button>` +
          `</span>`
        );
      });
    }

    answerText.addEventListener("click", (e) => {
      const pageBtn = e.target.closest(".inline-cite-page");
      if (pageBtn) {
        const id = Number(pageBtn.dataset.sourceId);
        const cit = currentCitationMap.get(id);
        if (cit) openPage(cit.doc_id, cit.page_start);
        return;
      }
      const citeBtn = e.target.closest(".inline-cite-btn");
      if (citeBtn) {
        const id = Number(citeBtn.dataset.sourceId);
        highlightSource(id);
      }
    });

    answerText.addEventListener("dblclick", (e) => {
      const citeBtn = e.target.closest(".inline-cite-btn");
      if (!citeBtn) return;
      const id = Number(citeBtn.dataset.sourceId);
      const cit = currentCitationMap.get(id);
      if (cit) openPage(cit.doc_id, cit.page_start);
    });

    function renderStatusBanner(data) {
      const status = data.status || (data.refused ? "refused" : "answered");
      statusBanner.className = "status-banner";
      statusBanner.style.display = "none";
      statusBanner.innerHTML = "";

      if (status === "partial") {
        statusBanner.classList.add("banner-partial");
        statusBanner.style.display = "block";
        const detail = data.missing_info || "Some aspects of this question could not be fully verified from the retrieved excerpts.";
        statusBanner.innerHTML =
          `<strong>Partial Answer — Missing Information</strong>` +
          `<span>${escapeHtml(detail)}</span>`;
      } else if (status === "false_premise_corrected") {
        statusBanner.classList.add("banner-premise");
        statusBanner.style.display = "block";
        const detail = data.premise_correction || "The question contained an inaccurate premise that has been corrected below.";
        statusBanner.innerHTML =
          `<strong>False Premise Corrected</strong>` +
          `<span>${escapeHtml(detail)}</span>`;
      } else if (status === "refused" || data.refused) {
        statusBanner.classList.add("banner-refused");
        statusBanner.style.display = "block";
        const detail = data.refusal_reason || "Insufficient evidence in the corpus to answer this question reliably.";
        statusBanner.innerHTML =
          `<strong>Refused / Out of Scope</strong>` +
          `<span>${escapeHtml(detail)}</span>`;
      }
    }

    function renderConfidenceDetails(data) {
      const conf = data.confidence;
      const ver = data.citation_verification;
      if (!conf && !ver) {
        confidenceDetails.style.display = "none";
        confidenceBody.innerHTML = "";
        return;
      }
      const bd = (conf && conf.breakdown) ? conf.breakdown : {};
      const invalidList = (ver && Array.isArray(ver.invalid_citations) && ver.invalid_citations.length > 0)
        ? ver.invalid_citations.map(n => `[${Number(n)}]`).join(", ")
        : "None";
      const citedList = (ver && Array.isArray(ver.cited_source_ids) && ver.cited_source_ids.length > 0)
        ? ver.cited_source_ids.map(n => `[${Number(n)}]`).join(", ")
        : "None";

      confidenceBody.innerHTML = `
        <div class="confidence-grid">
          <div class="metric-box">
            <div class="metric-label">Retrieval Score</div>
            <div class="metric-val">${escapeHtml(formatRatio(bd.retrieval_score))}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Citation Coverage</div>
            <div class="metric-val">${escapeHtml(formatRatio(bd.citation_coverage))}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Status Factor</div>
            <div class="metric-val">${escapeHtml(formatRatio(bd.status_factor))}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Verified / Uncited Claims</div>
            <div class="metric-val">${ver ? `${Number(ver.verified_claims ?? 0)} verified / ${Number(ver.uncited_claims ?? 0)} uncited` : "N/A"}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Cited Sources</div>
            <div class="metric-val">${escapeHtml(citedList)}</div>
          </div>
          <div class="metric-box">
            <div class="metric-label">Invalid Citations</div>
            <div class="metric-val">${escapeHtml(invalidList)}</div>
          </div>
        </div>
        ${bd.reason ? `<div class="confidence-reason"><strong>Reason:</strong> ${escapeHtml(bd.reason)}</div>` : ""}
      `;
      confidenceDetails.open = false;
      confidenceDetails.style.display = "block";
    }

    async function loadInit() {
      try {
        const [hRes, pRes] = await Promise.all([fetch("/api/health"), fetch("/api/presets")]);
        const health = await hRes.json();
        healthBar.innerHTML =
          `<span><strong>Chunks:</strong> ${health.num_chunks}</span>` +
          `<span><strong>Embedder:</strong> ${escapeHtml(health.embedder)}</span>` +
          `<span><strong>Reranker:</strong> ${escapeHtml(health.reranker || "off")}</span>` +
          `<span><strong>LLM:</strong> ${escapeHtml(health.llm)}</span>`;
        const presets = await pRes.json();
        presetsEl.innerHTML = "";
        for (const p of presets) {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "secondary";
          btn.textContent = `${p.id}: ${p.category}`;
          btn.title = p.question;
          btn.onclick = () => {
            questionInput.value = p.question;
            askForm.requestSubmit();
          };
          presetsEl.appendChild(btn);
        }
      } catch (err) {
        healthBar.textContent = "Failed to load status: " + err.message;
      }
    }

    async function openPage(docId, pageNum) {
      modalTitle.textContent = `${docId} — Page ${pageNum}`;
      modalBody.textContent = "Loading page text...";
      pageModal.showModal();
      try {
        const res = await fetch(`/api/page/${encodeURIComponent(docId)}/${pageNum}`);
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = await res.json();
        modalTitle.textContent = `${data.doc_id} (${data.filename}) — Page ${data.page_number}/${data.total_pages}`;
        modalBody.textContent = data.text || "(Empty page)";
      } catch (err) {
        modalBody.textContent = "Could not load page: " + err.message;
      }
    }

    askForm.addEventListener("submit", async (e) => {
      e.preventDefault();
      const question = questionInput.value.trim();
      if (!question) return;

      submitBtn.disabled = true;
      submitBtn.textContent = "Thinking...";
      resultCard.classList.remove("error");
      resultCard.style.display = "block";
      statusBadges.innerHTML = "";
      statusBanner.style.display = "none";
      confidenceDetails.style.display = "none";
      answerText.textContent = "Retrieving regulatory excerpts and generating answer...";
      citationsCard.style.display = "none";
      currentCitationMap = new Map();

      try {
        const res = await fetch("/api/ask", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ question, top_k: Number(topKInput.value) || 8 })
        });
        if (!res.ok) {
          const errText = await res.text();
          throw new Error(`HTTP ${res.status}: ${errText}`);
        }
        const data = await res.json();

        const status = data.status || (data.refused ? "refused" : "answered");
        const badges = [];
        badges.push(`<span class="badge info">${escapeHtml(data.model)}</span>`);

        if (status === "refused" || data.refused) {
          badges.push(`<span class="badge refused">REFUSED / OUT OF SCOPE</span>`);
        } else if (status === "partial") {
          badges.push(`<span class="badge partial">PARTIAL</span>`);
        } else if (status === "false_premise_corrected") {
          badges.push(`<span class="badge premise">FALSE PREMISE CORRECTED</span>`);
        } else {
          badges.push(`<span class="badge answered">ANSWERED</span>`);
        }

        if (data.confidence && typeof data.confidence.score === "number") {
          const rawBand = String(data.confidence.band || "low").toLowerCase();
          const bandClass = ["high", "medium", "low"].includes(rawBand) ? rawBand : "low";
          const bandLabel = bandClass.charAt(0).toUpperCase() + bandClass.slice(1);
          badges.push(
            `<span class="badge confidence-${bandClass}">Confidence: ${bandLabel} (${Math.round(data.confidence.score)}%)</span>`
          );
        }

        if (data.include_superseded) badges.push(`<span class="badge superseded">INCLUDES SUPERSEDED</span>`);
        statusBadges.innerHTML = badges.join(" ");

        renderStatusBanner(data);
        renderConfidenceDetails(data);

        const citations = Array.isArray(data.citations) ? data.citations : [];
        citations.forEach((c, idx) => {
          const sid = Number(c.source_id ?? (idx + 1));
          currentCitationMap.set(sid, c);
        });

        answerText.innerHTML = renderAnswerWithCitations(data.answer, currentCitationMap);

        if (citations.length > 0) {
          const citedIds = new Set(
            (data.citation_verification && Array.isArray(data.citation_verification.cited_source_ids))
              ? data.citation_verification.cited_source_ids.map(Number)
              : []
          );
          const citedCount = citations.filter((c, idx) => citedIds.has(Number(c.source_id ?? (idx + 1)))).length;

          citationsCard.style.display = "block";
          citationsHeading.textContent = `Retrieved Sources (${citations.length} total · ${citedCount} cited)`;
          citationsList.innerHTML = "";
          citations.forEach((c, idx) => {
            const sourceId = Number(c.source_id ?? (idx + 1));
            const isCited = citedIds.has(sourceId);
            const div = document.createElement("div");
            div.id = `source-${sourceId}`;
            div.className = `citation ${isCited ? "citation-cited" : "citation-uncited"}`;
            const pages = c.page_start === c.page_end ? `p. ${c.page_start}` : `pp. ${c.page_start}-${c.page_end}`;
            const section = (c.section_path && c.section_path.length) ? ` · ${c.section_path.join(" > ")}` : "";
            const statusClass = c.status === "superseded" ? "superseded" : "current";
            const titleMeta = (c.title && c.title !== c.doc_id) ? ` — ${c.title}` : "";
            const regMeta = c.regulator ? ` [${c.regulator}]` : "";
            const rerankMeta = (c.rerank_score != null) ? ` · rerank=${escapeHtml(c.rerank_score)}` : "";
            div.innerHTML = `
              <div class="citation-head">
                <div>
                  <span class="source-id-badge">[${sourceId}]</span>
                  <strong>${escapeHtml(c.doc_id)}</strong>${escapeHtml(titleMeta)}${escapeHtml(regMeta)}
                  <span class="badge ${statusClass}">${escapeHtml(c.status || "current")}</span>
                  <span class="badge ${isCited ? "cited" : "uncited"}">${isCited ? "Cited" : "Uncited"}</span>
                  <span>(${escapeHtml(pages)}${escapeHtml(section)})</span>
                  <span style="color:#6b7280;">score=${escapeHtml(c.score)}${rerankMeta}</span>
                </div>
                <button type="button" class="secondary view-page-btn">View Page ${escapeHtml(c.page_start)}</button>
              </div>
              <div class="snippet">${escapeHtml(c.snippet || "")}</div>
            `;
            div.querySelector(".view-page-btn").onclick = () => openPage(c.doc_id, c.page_start);
            citationsList.appendChild(div);
          });
        }
      } catch (err) {
        resultCard.classList.add("error");
        answerText.textContent = "Error: " + err.message;
      } finally {
        submitBtn.disabled = false;
        submitBtn.textContent = "Ask Agent";
      }
    });

    loadInit();
  </script>
</body>
</html>
"""


def create_app(
    *,
    index_dir: Path = DEFAULT_INDEX_DIR,
    pages_path: Path = DEFAULT_PAGES_PATH,
    questions_path: Path = DEFAULT_QUESTIONS_PATH,
    llm_provider: str = "auto",
    retriever: HybridRetriever | None = None,
    llm: LLMProvider | None = None,
    use_reranker: bool | None = None,
) -> FastAPI:
    """Create and configure the FastAPI prototype app."""
    if retriever is not None:
        resolved_retriever = retriever
    else:
        resolved_use_reranker = _default_use_reranker() if use_reranker is None else use_reranker
        resolved_retriever = HybridRetriever(
            index_dir=index_dir,
            reranker=get_reranker(enabled=resolved_use_reranker),
        )
    resolved_llm = llm or get_llm(llm_provider)
    agent = ComplianceAgent(retriever=resolved_retriever, llm=resolved_llm)
    page_store = _load_page_store(pages_path)
    presets = _load_presets(questions_path)

    app = FastAPI(title="HK Financial Compliance RAG Prototype", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index_page() -> str:
        return _INDEX_HTML

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "num_chunks": len(resolved_retriever.chunks),
            "embedder": resolved_retriever.index_meta.get("embedder", "unknown"),
            "embedding_dim": resolved_retriever.index_meta.get("embedding_dim", 0),
            "reranker": resolved_retriever.reranker.name if resolved_retriever.reranker else None,
            "llm": resolved_llm.name,
            "pages_loaded": len(page_store),
        }

    @app.get("/api/presets")
    def get_presets() -> list[dict[str, str]]:
        return presets

    @app.post("/api/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        try:
            resp = agent.answer(req.question, top_k=req.top_k)
        except Exception as exc:
            logger.exception("Error answering query")
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        return asdict(resp)

    @app.get("/api/page/{doc_id}/{page_number}")
    def get_page(doc_id: str, page_number: int) -> dict[str, Any]:
        rec = page_store.get((doc_id, page_number))
        if rec is None:
            raise HTTPException(
                status_code=404,
                detail=f"Page {page_number} not found for doc_id '{doc_id}'.",
            )
        return rec

    return app


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the HK Compliance RAG Web UI prototype.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--pages", type=Path, default=DEFAULT_PAGES_PATH)
    parser.add_argument(
        "--llm",
        choices=["auto", "gemini", "openai", "ollama", "offline"],
        default="auto",
    )
    parser.add_argument(
        "--rerank",
        action=argparse.BooleanOptionalAction,
        default=_default_use_reranker(),
        help="Enable cross-encoder reranking (default: USE_RERANKER != '0').",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    args = parse_args(argv)
    app = create_app(
        index_dir=args.index_dir,
        pages_path=args.pages,
        llm_provider=args.llm,
        use_reranker=args.rerank,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
