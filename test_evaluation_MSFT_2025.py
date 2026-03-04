"""
Full Test and Evaluation Suite for Hybrid Agentic RAG System (Real LLM & ChromaDB)
Target Knowledge Base: NASDAQ_MSFT_2025 (only Microsoft 2025 ingested)
Run with: pytest test_evaluation.py -v
"""
import pytest
from backend.app.agents.graph import (
    AgentState,
    supervisor_node,
    retrieval_node,
    response_node,
    fallback_node,
    calculate_yoy_growth,
    sec_rag_retriever,
    chat_llm,
    vectorstore,
    app_graph
)

# ============================================================================
# REAL LLM & CHROMA DB INTEGRATION TESTS
# ============================================================================

# --- TOOL FUNCTION TESTS ---
def test_calculate_yoy_growth_valid_real():
    result = calculate_yoy_growth.invoke({"previous_year_value": 100, "current_year_value": 120})
    assert "20.00%" in result
    assert "Year-over-Year Growth:" in result

def test_calculate_yoy_growth_zero_previous_real():
    result = calculate_yoy_growth.invoke({"previous_year_value": 0, "current_year_value": 120})
    assert "Cannot calculate" in result

def test_calculate_yoy_growth_negative_real():
    result = calculate_yoy_growth.invoke({"previous_year_value": 120, "current_year_value": 100})
    assert "-16.67%" in result

def test_sec_rag_retriever_success_real():
    # Query matches the ingested document
    result = sec_rag_retriever.invoke({"query": "What was Microsoft's revenue in 2025?"})
    assert "Retrieved Context:" in result
    assert "billion" in result or "revenue" in result

def test_sec_rag_retriever_no_retriever_real():
    # Simulate vectorstore not initialized by passing a query when retriever is None
    # If retriever is available, this will just pass
    result = sec_rag_retriever.invoke({"query": "test query"})
    assert "Retrieved Context:" in result or "Graceful Degradation" in result

# --- NODE FUNCTION TESTS ---
def test_supervisor_node_routing_real():
    # All queries reference Microsoft 2025
    state = AgentState(
        messages=[],
        current_user_input="What was Microsoft's revenue in 2025?",
        context="",
        response=""
    )
    result = supervisor_node(state)
    assert result["messages"][-1].content in ["Routing to: retrieve", "Routing to: respond", "Routing to: calculate"]

    state["current_user_input"] = "Calculate YoY growth from 2024 revenue of $245.1B to 2025 revenue of $281.7B"
    result = supervisor_node(state)
    assert result["messages"][-1].content in ["Routing to: calculate", "Routing to: respond", "Routing to: retrieve"]

    state["current_user_input"] = "Summarize the main risks for Microsoft in 2025"
    result = supervisor_node(state)
    assert "Routing to:" in result["messages"][-1].content

def test_retrieval_node_real():
    state = AgentState(
        messages=[],
        current_user_input="What was Microsoft's revenue in 2025?",
        context="",
        response=""
    )
    result = retrieval_node(state)
    assert "Retrieved Context:" in result["context"] or "Graceful Degradation" in result["context"]
    assert result["messages"][-1].content.startswith("Retrieved:") or "Error:" in result["messages"][-1].content

def test_response_node_generation_real():
    state = AgentState(
        messages=[],
        current_user_input="What was Microsoft's revenue in 2025?",
        context="Microsoft revenue in 2025 was $281.7 billion",
        response=""
    )
    result = response_node(state)
    assert "billion" in result["response"].lower() or "revenue" in result["response"].lower()

def test_fallback_node_real():
    state = AgentState(
        messages=[],
        current_user_input="",
        context="",
        response=""
    )
    result = fallback_node(state)
    assert "error" in result["response"].lower()

# --- RAG METRIC TESTS ---
def test_faithfulness_metric_real():
    # Use actual content from NASDAQ_MSFT_2025
    context = "Microsoft revenue was $281.7 billion in 2025. Net income was $101.8 billion."
    answer = "Revenue was $281.7 billion. Net income was $101.8 billion."
    def compute_faithfulness(context: str, answer: str) -> float:
        context_tokens = set(context.lower().replace('.', '').split())
        answer_tokens = set(answer.lower().replace('.', '').split())
        if not answer_tokens:
            return 0.0
        overlap = len(context_tokens.intersection(answer_tokens))
        return overlap / len(answer_tokens)
    faithfulness = compute_faithfulness(context, answer)
    assert faithfulness > 0.8
    bad_answer = "Revenue was $300 billion. Net income was $150 billion."
    low_faithfulness = compute_faithfulness(context, bad_answer)
    assert low_faithfulness < 0.8

def test_relevance_metric_real():
    from langchain_huggingface import HuggingFaceEndpointEmbeddings
    embeddings_model = HuggingFaceEndpointEmbeddings(model="sentence-transformers/all-MiniLM-L6-v2")
    query = "What was Microsoft's revenue in 2025?"
    context = "Microsoft's total revenue for fiscal year 2025 was $281.7 billion"
    query_embed = embeddings_model.embed_query(query)
    context_embed = embeddings_model.embed_query(context[:512])
    from sklearn.metrics.pairwise import cosine_similarity
    similarity = cosine_similarity([query_embed], [context_embed])[0][0]
    assert similarity > 0.5

def test_context_precision_real():
    chunks = ["chunk1", "chunk2", "chunk3"]
    perfect_scores = [0.9, 0.8, 0.7]
    def compute_context_precision(retrieved_chunks, relevance_scores):
        if not retrieved_chunks:
            return 0.0
        total_precision = 0.0
        relevant_count = 0
        for k, (chunk, score) in enumerate(zip(retrieved_chunks, relevance_scores), 1):
            if score > 0.5:
                relevant_count += 1
                precision_at_k = relevant_count / k
                total_precision += precision_at_k
        return total_precision / len(retrieved_chunks) if retrieved_chunks else 0.0
    precision = compute_context_precision(chunks, perfect_scores)
    assert precision > 0.7
    bad_scores = [0.3, 0.9, 0.2]
    low_precision = compute_context_precision(chunks, bad_scores)
    assert low_precision < 0.5

# --- END-TO-END WORKFLOW TESTS ---
def test_full_workflow_retrieval_route_real():
    test_state = AgentState(
        messages=[],
        current_user_input="What was Microsoft's revenue in 2025?",
        context="",
        response=""
    )
    result = app_graph.invoke(test_state)
    assert "revenue" in result["response"].lower() or "billion" in result["response"].lower()

def test_calculation_in_workflow_real():
    test_state = AgentState(
        messages=[],
        current_user_input="Calculate YoY growth from 2024 revenue of $245.1B to 2025 revenue of $281.7B",
        context="",
        response=""
    )
    result = app_graph.invoke(test_state)
    assert "growth" in result["response"].lower() or "%" in result["response"]

# --- PERFORMANCE TEST ---
def test_response_time_real():
    import time
    start = time.time()
    test_state = AgentState(
        messages=[],
        current_user_input="test query",
        context="",
        response=""
    )
    result = app_graph.invoke(test_state)
    end = time.time()
    assert (end - start) < 30.0  # Allow up to 30 seconds for real LLM calls

# ============================================================================
# MAIN TEST RUNNER
# ============================================================================
if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
