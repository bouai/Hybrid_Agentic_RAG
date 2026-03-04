# Architecture Decision Record (ADR)

## ADR-001: System Architecture & Approach

**Status:** Accepted\
**Date:** March 04, 2026

### Executive Summary

To enable structured financial analysis and competitive intelligence
extraction from SEC 10-K filings, we implemented a hybrid
Retrieval-Augmented Generation (RAG) system combined with an agentic
workflow orchestration layer.

The architecture leverages: - semantic document chunking - vector
similarity search - tool-augmented reasoning - deterministic + LLM-based
routing

The system is optimized for local development, modular extensibility,
and explainable decision flows.

------------------------------------------------------------------------

## Context & Problem Statement

### Business Need

Organizations require efficient analysis of SEC filings to extract
insights related to: - revenue growth - strategic direction - risk
exposure - competitive positioning

Manual analysis of these filings is time‑intensive and error‑prone.

### Data Source

SEC EDGAR 10‑K filings.

Current dataset: - Microsoft 10‑K 2024 - Microsoft 10‑K 2025

Each filing contains \~150--170 pages.

### Constraints

  Constraint          Requirement
  ------------------- --------------------------------------
  Execution           Local environment
  Infrastructure      Minimal external services
  Development speed   Rapid prototyping
  Reliability         Deterministic financial calculations

------------------------------------------------------------------------

## Decision: Hybrid RAG + Agentic Workflow

The final architecture uses a **LangChain + LangGraph implementation**.

This provides: - unified tool integration - stateful agent workflows -
deterministic routing capabilities - extensible node‑based reasoning

Components: - LangGraph - LangChain - ChromaDB - HuggingFace APIs -
FastAPI

------------------------------------------------------------------------

# Architecture Overview

User Query → FastAPI → LangGraph Supervisor → Routing → Retrieval Node /
Calculation Node → LLM Reasoning → Response

------------------------------------------------------------------------

# Key Components

## Document Ingestion

Pipeline: PDF Loader → Semantic Chunking → Embedding Generation → Chroma
Vector Store

Tools used: - PyPDFLoader - SemanticChunker - HuggingFaceEmbeddings -
Chroma

## Vector Retrieval

Semantic similarity search retrieves relevant document chunks.

Enhancements: - table‑biased retrieval queries - multi‑query retrieval
for financial statements - increased vector recall depth

## Agentic Workflow

Nodes implemented:

  Node               Responsibility
  ------------------ ------------------------------
  Supervisor         Query intent detection
  Retrieval Node     Semantic document search
  Calculation Node   Financial metric computation
  Response Node      LLM synthesis

## Tools

RAG Retrieval Tool: `sec_rag_retriever()`

Financial Calculator Tool: `calculate_yoy_growth()`

------------------------------------------------------------------------

# Deterministic Routing

Calculation routing occurs only when:

-   metric detected
-   two years detected
-   calculation intent detected

This prevents misrouting by the LLM.

------------------------------------------------------------------------

# Benefits

  Benefit               Description
  --------------------- ------------------------------------
  Unified stack         Eliminates framework conflicts
  Agent orchestration   Modular reasoning architecture
  Deterministic math    Prevents hallucinated calculations
  Explainability        Clear execution flow
  Debuggability         Extensive logging

------------------------------------------------------------------------

# Trade‑offs

  Aspect              Gain                       Loss
  ------------------- -------------------------- -----------------------
  Agentic Design      Flexible workflows         More setup
  Semantic Chunking   Better context retention   Higher ingestion cost
  Vector Retrieval    Strong recall              Tables rank lower

------------------------------------------------------------------------

# ADR‑002: LLM Selection

**Decision:** HuggingFace Inference API (Mistral‑7B‑Instruct)

Embeddings Model: `sentence-transformers/all-MiniLM-L6-v2`

Cost estimate: \<\$0.01 per session

Environment variable: `HF_TOKEN`

------------------------------------------------------------------------

# ADR‑003: Vector Database Choice

**Decision:** Chroma Vector Store

Storage location: `./chroma_db`

Configuration: - \~650 embeddings - retrieval k=8

Benefits: - local persistence - fast retrieval - minimal infrastructure

------------------------------------------------------------------------

# ADR‑004: Chunking Strategy

**Decision:** Semantic Chunking

Implementation: `SemanticChunker`

Configuration: \| Parameter \| Value \| \|---\|---\| Embedding model \|
MiniLM-L6 \| Threshold \| 95 percentile \|

Average chunk size: 400--600 tokens

------------------------------------------------------------------------

# ADR‑005: Agentic Design

Framework: LangGraph

Workflow: Supervisor → Retrieve → Calculate → Respond

Capabilities:

  Capability            Implementation
  --------------------- -----------------
  Conditional Routing   Supervisor
  Tool Integration      LangChain tools
  State Management      TypedDict
  Extensibility         Modular nodes

------------------------------------------------------------------------

# Architecture Diagram

User → FastAPI → LangGraph Supervisor\
→ Retrieval Node → Chroma Vector DB\
→ Calculation Node → Calculator Tool\
→ LLM Reasoning → Final Response

------------------------------------------------------------------------

# Execution Flow

## Normal Query

User → Supervisor → Retrieve Node → Vector DB → LLM → Response

## Calculate Query

User → Supervisor → Calculation Node → Retrieval → LLM extraction →
Calculator Tool → Response

------------------------------------------------------------------------

# Success Metrics

  Metric               Target
  -------------------- ----------------
  Faithfulness         \>0.85
  Latency              \<3s
  Hallucination Rate   \<5%
  Cost                 \<\$0.05/query

------------------------------------------------------------------------

# Authors
Abhishek Singh

Last Updated: March 04, 2026
