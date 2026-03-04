from langchain_core.documents import Document
import re
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_experimental.text_splitter import SemanticChunker
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from dotenv import load_dotenv

def ingest_documents(file_paths, collection_name="sec_10k_reports"):
    for file_path in file_paths:
        try:
            ingest_single_document(file_path, collection_name)
        except Exception as e:
            print(f"[ERROR] Failed to ingest {file_path}: {e}")



def merge_table_chunks(chunks):
    merged_chunks = []
    buffer = []
    for chunk in chunks:
        lines = chunk.page_content.splitlines()
        # Heuristic: if a chunk contains a table header (e.g., "Year Ended June 30") or many numbers, treat as table
        if any("Year Ended" in line for line in lines) or sum(line.count("$") for line in lines) > 2:
            buffer.append(chunk.page_content)
            continue
        if buffer:
            merged_chunks.append(" ".join(buffer))
            buffer = []
        merged_chunks.append(chunk.page_content)
    if buffer:
        merged_chunks.append(" ".join(buffer))
    return merged_chunks

def ingest_single_document(file_path, collection_name="sec_10k_reports"):
    print(f"[DEBUG] Starting ingestion for: {file_path}")
    # Load environment variables from .env (robust)
    load_dotenv()
    hf_token = os.getenv("HF_TOKEN")
    if not hf_token:
        raise ValueError("HuggingFace API token (HF_TOKEN) not found in environment. Please check your .env file.")

    # Extract year from filename
    year_match = re.search(r"(20\d{2})", file_path)
    year = int(year_match.group(1)) if year_match else None

    # Load PDF
    try:
        loader = PyPDFLoader(file_path)
        docs = loader.load()
    except Exception as e:
        print(f"[ERROR] Failed to load PDF {file_path}: {e}")
        return

    # Always use SemanticChunker for splitting
    print("[DEBUG] Using SemanticChunker for splitting...")
    embeddings_for_chunking = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    try:
        chunker = SemanticChunker(
            embeddings_for_chunking,
            breakpoint_threshold_type="percentile",
            breakpoint_threshold_amount=95
        )
        chunks = chunker.split_documents(docs)
    except Exception as e:
        print(f"[ERROR] Semantic chunking failed: {e}")
        return

    # Table-aware chunk merging
    merged_chunk_texts = merge_table_chunks(chunks)
    final_chunks = []
    for text in merged_chunk_texts:
        final_chunks.append(
            Document(page_content=text, metadata={"year": year, "source": os.path.basename(file_path)})
        )

    print(f"[DEBUG] Extracted year: {year}")
    print(f"[DEBUG] Total pages loaded: {len(docs)}")
    print(f"[DEBUG] Total chunks created: {len(final_chunks)}")
    for i, chunk in enumerate(final_chunks[:10]):
        if "Year Ended" in chunk.page_content or "Revenue" in chunk.page_content:
            print(f"[DEBUG] Table chunk {i+1}: {chunk.page_content[:300]}")
        else:
            print(f"[DEBUG] Sample chunk {i+1}: {chunk.page_content[:200]}")
        print(f"[DEBUG] Metadata: {chunk.metadata}")

    print("[DEBUG] Initializing embeddings for ChromaDB...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Connect to ChromaDB (use same path as backend)
    db_path = r"C:/Users/91852/OneDrive/Desktop/Git-bouai/Hybrid_Agentic_RAG/chroma_db"
    try:
        vectorstore = Chroma(
            persist_directory=db_path,
            embedding_function=embeddings,
            collection_name=collection_name
        )
        print("[DEBUG] Adding chunks to ChromaDB...")
        # Chroma expects a list of Document objects or dicts with 'page_content' and 'metadata'
        vectorstore.add_documents(final_chunks)
        print(f"✓ Ingested {len(final_chunks)} chunks from {file_path} (year: {year}) into collection '{collection_name}'")
    except Exception as e:
        print(f"[ERROR] Failed to add documents to ChromaDB: {e}")
        return

    print("\n" + "=" * 60)
    print("Ingestion Complete! Vector DB Ready for Queries")
    print("(Microsoft 10-K 2025 - Proof of Concept)")
    print("=" * 60)


if __name__ == "__main__":
    # Example usage: update this as needed
    # file_paths = ["path/to/your/file1.pdf", "path/to/your/file2.pdf"]
    # ingest_documents(file_paths)
    print("Please call ingest_documents(file_paths, collection_name) with valid arguments.")

file_paths = [
    r"C:\Users\91852\OneDrive\Desktop\Git-bouai\Hybrid_Agentic_RAG\data\NASDAQ_MSFT_2024.pdf",
    r"C:\Users\91852\OneDrive\Desktop\Git-bouai\Hybrid_Agentic_RAG\data\NASDAQ_MSFT_2025.pdf"
]
ingest_documents(file_paths, "sec_10k_reports")