"""
RAG Query Engine for SEC 10-K Analysis

Architecture:
- Structured DB for financial metrics
- Vector DB for narrative sections
- Hybrid retrieval pipeline

Embeddings: HuggingFace
Vector DB: Chroma
LLM: HuggingFace API (fallback safe)
"""

import os
import re
import sqlite3
import logging
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_community.vectorstores import Chroma

from app.tools.calculator import calculate_yoy_growth as calculator_tool

load_dotenv()

logging.basicConfig(level=logging.INFO)

############################################
# CONFIG
############################################

CHROMA_PATH = "./chroma_db"
SQLITE_DB = "./financial_metrics.db"

############################################
# EMBEDDINGS
############################################

embeddings = HuggingFaceEndpointEmbeddings(
    model="sentence-transformers/all-MiniLM-L6-v2",
    huggingfacehub_api_token=os.getenv("HF_TOKEN"),
    task="feature-extraction"
)

############################################
# VECTOR STORE
############################################

vectorstore = Chroma(
    persist_directory=CHROMA_PATH,
    embedding_function=embeddings,
    collection_name="sec_10k_reports"
)

retriever = vectorstore.as_retriever(search_kwargs={"k": 5})

############################################
# SIMPLE LLM WRAPPER
############################################

class DummyLLM:
    def invoke(self, prompt):
        return "LLM not configured."

llm = DummyLLM()

############################################
# SQLITE CONNECTION
############################################

conn = sqlite3.connect(SQLITE_DB, check_same_thread=False)

############################################
# METRIC ONTOLOGY
############################################

METRIC_ALIASES = {
    "revenue": ["revenue", "total revenue", "net sales", "net revenue"],
    "net_income": ["net income", "net earnings", "profit"],
    "operating_income": ["operating income", "operating profit"],
    "operating_expenses": ["operating expenses"],
    "research_and_development": ["research and development", "r&d"],
}

QUALITATIVE_METRICS = [
    "risk factors",
    "competitive advantages",
    "business strategy",
    "market opportunities",
    "cybersecurity",
    "cloud strategy",
    "business segments",
    "employees",
    "competitors",
]

############################################
# QUERY PARSING
############################################

def extract_years(query):
    years = re.findall(r"(20\d{2})", query)
    return [int(y) for y in years]


def resolve_metric(query):

    q = query.lower()

    for metric, aliases in METRIC_ALIASES.items():
        for alias in aliases:
            if alias in q:
                return metric

    for m in QUALITATIVE_METRICS:
        if m in q:
            return m

    return None


def resolve_company(query):

    companies = ["Apple", "Microsoft", "Google", "Alphabet"]

    for c in companies:
        if c.lower() in query.lower():
            return c

    return None


def parse_query(query):

    years = extract_years(query)

    metric = resolve_metric(query)

    company = resolve_company(query)

    compare = bool(re.search(r"(vs|v/s|versus|compare)", query.lower()))

    return {
        "company": company,
        "metric": metric,
        "years": years,
        "compare": compare,
        "raw": query
    }

############################################
# STRUCTURED METRIC RETRIEVAL
############################################

def retrieve_metric(company, metric, year):

    cursor = conn.cursor()

    cursor.execute(
        """
        SELECT value
        FROM financial_metrics
        WHERE company=? AND metric=? AND year=?
        """,
        (company, metric, year)
    )

    row = cursor.fetchone()

    if row:
        return row[0]

    return None

############################################
# QUALITATIVE SUMMARIZATION
############################################

def summarize_qualitative_metric(metric, company=None, year=None):

    query_parts = []

    if company:
        query_parts.append(company)

    if year:
        query_parts.append(str(year))

    query_parts.append(metric)

    query = " ".join(query_parts)

    docs = retriever.invoke(query)

    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""
You are a financial analyst.

Summarize the key points for:

Metric: {metric}
Company: {company}
Year: {year}

Only use the provided context.

Context:
{context}

Summary:
"""

    return llm.invoke(prompt)

############################################
# QUALITATIVE COMPARISON
############################################

def compare_qualitative_metric(metric, company, year1, year2):

    summary1 = summarize_qualitative_metric(metric, company, year1)

    summary2 = summarize_qualitative_metric(metric, company, year2)

    prompt = f"""
Compare the following summaries.

Year {year1}
{summary1}

Year {year2}
{summary2}

Highlight differences and similarities.
"""

    return llm.invoke(prompt)

############################################
# YOY CALCULATION
############################################

def calculate_growth(company, metric, year1, year2):

    v1 = retrieve_metric(company, metric, year1)

    v2 = retrieve_metric(company, metric, year2)

    if v1 is None or v2 is None:
        return "Missing financial data."

    return calculator_tool(
        current_year_value=v2,
        previous_year_value=v1
    )

############################################
# MAIN QUERY ENGINE
############################################

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=8))
def query_financial_reports(query):

    parsed = parse_query(query)

    company = parsed["company"]
    metric = parsed["metric"]
    years = parsed["years"]
    compare = parsed["compare"]

    logging.info(f"Parsed query: {parsed}")

    # qualitative comparison
    if metric in QUALITATIVE_METRICS and compare and len(years) == 2:
        return compare_qualitative_metric(metric, company, years[0], years[1])

    # YoY growth
    if metric in METRIC_ALIASES and len(years) == 2 and "growth" in query.lower():
        return calculate_growth(company, metric, years[0], years[1])

    # single metric
    if metric in METRIC_ALIASES and len(years) == 1:

        value = retrieve_metric(company, metric, years[0])

        if value:
            return f"{company} {metric} in {years[0]}: {value}"

        return "Metric not found."

    # qualitative
    if metric in QUALITATIVE_METRICS:
        return summarize_qualitative_metric(metric, company, years[0] if years else None)

    # fallback RAG (LLM reads context instead of regex parsing)
    docs = retriever.invoke(query)

    context = "\n\n".join([d.page_content for d in docs])

    prompt = f"""
You are an expert financial analyst.

Answer the question using ONLY the provided SEC filing context.

If the answer is not present in the context, say:
"The answer is not available in the provided documents."

Context:
{context}

Question:
{query}

Answer clearly and concisely.
"""

    return llm.invoke(prompt)

############################################
# TEST
############################################

if __name__ == "__main__":

    q = "What was Microsoft's revenue in 2024?"

    result = query_financial_reports(q)

    print("\nRESULT\n")
    print(result)