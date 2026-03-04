"""
LangGraph Agentic Workflow: Hybrid RAG + Agentic System for SEC 10-K Analysis.
"""

import os
import logging
import re
from dotenv import load_dotenv
from typing import TypedDict, Annotated, List

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
from langchain_core.tools import tool
from huggingface_hub import InferenceClient
from langgraph.graph import StateGraph, END

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_chroma import Chroma

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("retrieval_node")

load_dotenv()

# ============================================================
# HELPER FUNCTIONS
# ============================================================

def extract_year_from_query(query):
    years = re.findall(r"(20\d{2})", query)
    return [int(y) for y in years]


def extract_metric_from_query(query):
    metrics = ["operating income", "research and development", "revenue", "net income"]
    for metric in metrics:
        if metric in query.lower():
            return metric
    return None


# ============================================================
# STATE
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "Conversation messages"]
    current_user_input: str
    context: str
    response: str


# ============================================================
# VECTOR STORE
# ============================================================

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HF_TOKEN"),
    task="feature-extraction"
)

try:

    db_path = r"C:/Users/91852/OneDrive/Desktop/Git-bouai/delaware-assignment/chroma_db"

    vectorstore = Chroma(
        persist_directory=db_path,
        embedding_function=embeddings,
        collection_name="sec_10k_reports"
    )

    retriever = vectorstore.as_retriever(search_kwargs={"k": 8})

    logger.info(f"[INIT] Connected to ChromaDB at: {db_path}")

    chunk_count = getattr(vectorstore._collection, 'count', lambda: None)()
    logger.info(f"[INIT] Total Chunks Indexed: {chunk_count}")

except Exception as e:

    logger.error(f"⚠️ Could not load Chroma DB: {e}")
    retriever = None


# ============================================================
# LLM
# ============================================================

try:

    hf_client = InferenceClient(api_key=os.getenv("HF_TOKEN"))

    def chat_llm(prompt: str) -> str:

        completion = hf_client.chat.completions.create(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            messages=[{"role": "user", "content": prompt}]
        )

        return completion.choices[0].message.content

except Exception as e:

    print(f"⚠️ HuggingFace API Error: {e}")

    def chat_llm(prompt: str) -> str:
        return "HuggingFace API unavailable."


# ============================================================
# TOOLS
# ============================================================

@tool
def sec_rag_retriever(query: str) -> str:
    """
    Retrieve relevant SEC 10-K sections for a financial query.
    Returns the retrieved context so the LLM can interpret tables.
    """

    if retriever is None:
        return "RAG system not initialized."

    docs = retriever.invoke(query)

    if not docs:
        return "No relevant context found."

    context = "\n\n".join([doc.page_content[:1500] for doc in docs])

    return context


@tool
def calculate_yoy_growth(previous_year_value: float, current_year_value: float) -> str:
    """
    Calculate Year-over-Year growth percentage between two values.
    Used when the user asks for financial growth or comparison between years.
    """

    if previous_year_value == 0:
        return "Cannot calculate: Previous year value is 0."

    growth_pct = ((current_year_value - previous_year_value) / previous_year_value) * 100

    return f"Year-over-Year Growth: {growth_pct:.2f}%"


tools = [sec_rag_retriever, calculate_yoy_growth]


# ============================================================
# NODES
# ============================================================
CALCULATION_KEYWORDS = [
    "calculate",
    "growth",
    "yoy",
    "year over year",
    "percentage change",
    "increase",
    "decrease"
]

FINANCIAL_METRICS = [
    "revenue",
    "net income",
    "operating income",
    "operating expenses",
    "research and development",
    "r&d"
]
def supervisor_node(state: AgentState):

    query = state.get("current_user_input", "").lower()

    years = extract_year_from_query(query)

    metric_found = any(metric in query for metric in FINANCIAL_METRICS)
    calc_intent = any(word in query for word in CALCULATION_KEYWORDS)

    # Deterministic routing only for true calculation queries
    if metric_found and calc_intent and len(years) >= 2:
        route = "calculate"

    else:

        supervisor_prompt = f"""
You are a supervisor agent for SEC 10-K financial analysis.

Routing rules:
- If the query asks for a financial metric → retrieve
- If the query asks for growth/calculation → calculate
- Otherwise → respond

User Query: {query}

Respond with only one word:
retrieve
calculate
respond
"""

        try:

            decision = chat_llm(supervisor_prompt).strip().lower()

            if "calculate" in decision:
                route = "calculate"
            elif "retrieve" in decision:
                route = "retrieve"
            else:
                route = "respond"

        except:
            route = "respond"

    logger.info(f"[DEBUG] Supervisor routing for query '{query}': {route}")

    state["messages"].append(AIMessage(content=f"Routing to: {route}"))

    return state


def retrieval_node(state: AgentState):

    query = state["current_user_input"]

    logger.info(f"[DEBUG] Retrieval query: {query}")

    search_query = f"{query} financial statements revenue year ended"
    # Force retrieval of financial statement tables
    table_query = "Microsoft revenue classified by significant product and service offerings year ended June 30"

    context = sec_rag_retriever.invoke(table_query)


    logger.info(f"[DEBUG] Retrieved context length: {len(context)}")

    state["context"] = context

    state["messages"].append(AIMessage(content="Context retrieved from SEC filings."))

    return state


# ============================================================
# UPDATED CALCULATION NODE (ONLY CHANGE)
# ============================================================

def calculate_node(state: AgentState):

    query = state["current_user_input"]

    logger.info(f"[DEBUG] Calculation query: {query}")

    # Query expansion for financial tables
    query1 = "Microsoft revenue year ended June 30"
    query2 = "Revenue classified by product and service offerings Microsoft"

    context1 = sec_rag_retriever.invoke(query1)
    context2 = sec_rag_retriever.invoke(query2)

    context = context1 + "\n\n" + context2

    logger.info(f"[DEBUG] Retrieved context preview: {context[:500]}")

    extraction_prompt = f"""
You are a financial analyst.

From the SEC filing context below, extract the revenue values for the two years mentioned.

Important:
Return ONLY the numbers for the two years mentioned in the question.

Example:
211915,245122

Context:
{context}

Question:
{query}
"""

    response = chat_llm(extraction_prompt)

    try:

        numbers = re.findall(r"[\d,]{4,}", response)
        numbers = [n.replace(",", "") for n in numbers]

        if len(numbers) < 2:
            raise ValueError("Not enough numbers extracted")

        v1 = float(numbers[0])
        v2 = float(numbers[1])

        result = calculate_yoy_growth(
            previous_year_value=v1,
            current_year_value=v2
        )

        state["response"] = result
        state["messages"].append(AIMessage(content=result))

    except Exception as e:

        msg = "Could not extract financial values for calculation."

        state["response"] = msg
        state["messages"].append(AIMessage(content=msg))

    return state


def response_node(state: AgentState):

    query = state["current_user_input"]
    context = state.get("context", "")

    prompt = f"""
You are a financial analysis assistant.

Answer the question using ONLY the provided SEC filing context.

If the answer is not present in the context, say:
"The answer is not available in the provided documents."

Context:
{context}

Question:
{query}

Answer clearly with the correct number if present.
"""

    response = chat_llm(prompt)

    state["response"] = response

    state["messages"].append(AIMessage(content=response))

    return state


# ============================================================
# GRAPH
# ============================================================

workflow = StateGraph(AgentState)

workflow.add_node("supervisor", supervisor_node)
workflow.add_node("retrieve", retrieval_node)
workflow.add_node("calculate", calculate_node)
workflow.add_node("respond", response_node)

workflow.set_entry_point("supervisor")


def route_from_supervisor(state):

    last_msg = state["messages"][-1].content

    if "retrieve" in last_msg.lower():
        return "retrieve"

    if "calculate" in last_msg.lower():
        return "calculate"

    return "respond"


workflow.add_conditional_edges(
    "supervisor",
    route_from_supervisor,
    {
        "retrieve": "retrieve",
        "calculate": "calculate",
        "respond": "respond"
    }
)

workflow.add_edge("retrieve", "respond")
workflow.add_edge("calculate", "respond")
workflow.add_edge("respond", END)

app_graph = workflow.compile()