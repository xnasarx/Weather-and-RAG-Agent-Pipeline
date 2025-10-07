import os
import pytest
from rag_handler import _build_embeddings

def test_embeddings_model_load(monkeypatch):
    """
    Test that the embeddings model loads correctly and can generate embeddings.
    
    This test verifies that:
    1. The embedding model can be initialized with an environment variable
    2. The model can successfully embed a query string
    3. The output is in the expected format (non-empty list)
    
    Args:
        monkeypatch: pytest fixture for safely modifying environment variables
    """
    # Set the environment variable to specify which HuggingFace embedding model to use
    monkeypatch.setenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    
    # Initialize the embeddings model using the environment variable
    emb = _build_embeddings()
    
    # Generate an embedding vector for a sample query
    vec = emb.embed_query("hello world")
    
    # Verify the embedding is returned as a list
    assert isinstance(vec, list)
    
    # Verify the embedding vector is not empty (contains dimensions)
    assert len(vec) > 0