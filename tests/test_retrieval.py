import os
import pytest
from qdrant_client import QdrantClient
from rag_handler import _build_embeddings, build_retriever, ensure_collection
from langchain_qdrant import Qdrant as VS  # split package

def test_retrieval_pipeline(monkeypatch):
    """
    Integration test for the RAG retrieval pipeline.
    Tests the full flow: collection setup, document ingestion, and retrieval.
    """
    
    # Isolate test environment by overriding Qdrant connection settings
    # using monkeypatch to avoid polluting production collections
    monkeypatch.setenv("QDRANT_COLLECTION", "test_demo_pdf")
    monkeypatch.setenv("QDRANT_HOST", "127.0.0.1")
    monkeypatch.setenv("QDRANT_PORT", "6333")

    # Initialize embedding model and Qdrant client for test setup
    emb = _build_embeddings()
    client = QdrantClient(host="127.0.0.1", port=6333)

    # Dynamically determine vector dimensionality by embedding a probe string
    # This approach is more robust than hardcoding or accessing internal embedding client properties
    dim = len(emb.embed_query("dim probe"))
    
    # Create or reset the test collection with the correct vector dimensions
    ensure_collection(client, "test_demo_pdf", dim=dim)

    # Populate the test collection with two semantically different documents
    # One about animals, one about geography - ensures retrieval can distinguish topics
    VS.from_texts(
        texts=["Cats are small animals.", "Toronto is a city in Canada."],
        embedding=emb,
        host="127.0.0.1",
        port=6333,
        collection_name="test_demo_pdf",
    )

    # Initialize the retriever using the test collection
    retriever = build_retriever(collection="test_demo_pdf")
    
    # Execute a retrieval query and verify results are returned
    # Query about Toronto should retrieve the geography document
    docs = retriever.invoke("What is Toronto?")  # modern API
    
    # Basic assertion: verify at least one document was retrieved
    assert len(docs) > 0