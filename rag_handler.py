from __future__ import annotations
import os
import json
import time
from typing import List, Dict, Any, Optional, Tuple

from dotenv import load_dotenv
load_dotenv(override=True)

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from langchain_huggingface import (
    HuggingFaceEmbeddings,
    HuggingFaceEndpoint,
    ChatHuggingFace,
)
from langchain_qdrant import Qdrant as LCQdrant

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain.callbacks.base import BaseCallbackHandler

from langsmith import traceable, Client
from langsmith.run_helpers import get_current_run_tree

# Optional local path for powerful machines (kept for completeness)
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline


# --------------------- lightweight local JSON logging ---------------------
class LocalJsonLogger(BaseCallbackHandler):
    def __init__(self, name: str = "rag"):
        self.name = name
        os.makedirs("docs/logs", exist_ok=True)
        self.path = os.path.join("docs", "logs", f"{self.name}_runs.jsonl")

    def _write(self, payload: Dict[str, Any]):
        payload["ts"] = time.time()
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def on_chain_start(self, serialized, inputs, **kwargs):
        self._write({"event": "chain_start", "name": self.name, "inputs": inputs})

    def on_chain_end(self, outputs, **kwargs):
        self._write({"event": "chain_end", "name": self.name, "outputs": outputs})

    def on_chain_error(self, error, **kwargs):
        self._write({"event": "chain_error", "name": self.name, "error": str(error)})

    def on_retriever_start(self, serialized, query, **kwargs):
        self._write({"event": "retriever_start", "query": query})

    def on_retriever_end(self, documents, **kwargs):
        brief = [{"meta": d.metadata, "chars": len(d.page_content)} for d in documents]
        self._write({"event": "retriever_end", "docs": brief})


# --------------------- embeddings ---------------------
def _build_embeddings() -> HuggingFaceEmbeddings:
    model_id = os.getenv("HF_EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_id,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _embedding_dim(emb: HuggingFaceEmbeddings) -> int:
    # Determine vector size at runtime (works across embedding models)
    return len(emb.embed_query("dim probe"))


# --------------------- qdrant client ---------------------
def _qdrant_client() -> QdrantClient:
    host = os.getenv("QDRANT_HOST", "127.0.0.1")
    port = int(os.getenv("QDRANT_PORT", "6333"))
    return QdrantClient(host=host, port=port)


def ensure_collection(client: QdrantClient, collection: str, dim: int):
    if not client.collection_exists(collection):
        client.create_collection(
            collection_name=collection,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )


# --------------------- pdf ingest ---------------------
def load_pdf(path: str) -> List[Document]:
    reader = PdfReader(path)
    docs: List[Document] = []
    for i, p in enumerate(reader.pages):
        text = p.extract_text() or ""
        docs.append(Document(page_content=text, metadata={"page": i + 1}))
    return docs


def chunk_docs(docs: List[Document], chunk_size=800, chunk_overlap=120) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    return splitter.split_documents(docs)


@traceable(name="rag_ingest_pdf")
def ingest_pdf_into_qdrant(
    pdf_path: Optional[str] = None,
    collection: Optional[str] = None,
) -> Tuple[LCQdrant, int]:
    # Load and chunk the PDF
    pdf_path = pdf_path or os.getenv("PDF_PATH", r"D:\demo.pdf")
    collection = collection or os.getenv("QDRANT_COLLECTION", "demo_pdf")
    docs = load_pdf(pdf_path)
    chunks = chunk_docs(docs)

    # Ensure the collection exists with the right vector size
    emb = _build_embeddings()
    client = _qdrant_client()
    ensure_collection(client, collection, dim=_embedding_dim(emb))

    # Upsert via LangChain vector store wrapper
    vs = LCQdrant.from_documents(
        documents=chunks,
        embedding=emb,
        host=os.getenv("QDRANT_HOST", "127.0.0.1"),
        port=int(os.getenv("QDRANT_PORT", "6333")),
        collection_name=collection,
    )

    LocalJsonLogger("rag_ingest").on_chain_end({"collection": collection, "chunks": len(chunks)})
    return vs, len(chunks)


# --------------------- llm selection ---------------------
def _get_llm():
    """
    Returns a LangChain runnable that supports both HF 'text-generation' and 'conversational'.
    Tries the primary model, then optional fallback. Falls back to local pipeline only if enabled.
    """
    use_inf = os.getenv("USE_HF_INFERENCE", "True").lower() == "true"
    model_name = os.getenv("HF_LLM_MODEL", "mistralai/Mistral-7B-Instruct-v0.3")
    fallback_name = os.getenv("HF_LLM_FALLBACK_MODEL", "HuggingFaceH4/zephyr-7b-beta")
    hf_token = os.getenv("HF_TOKEN")

    if use_inf:
        def make_endpoint(repo_id: str, task: str):
            return HuggingFaceEndpoint(
                repo_id=repo_id,
                task=task,                      # 'text-generation' or 'conversational'
                temperature=0.2,
                top_p=0.9,
                max_new_tokens=512,
                repetition_penalty=1.05,
                huggingfacehub_api_token=hf_token,
            )

        def try_model(repo_id: str):
            # Try text-generation first
            try:
                llm = make_endpoint(repo_id, "text-generation")
                _ = llm.invoke("ping")
                return llm
            except Exception:
                # Then conversational wrapped as a chat model
                base = make_endpoint(repo_id, "conversational")
                chat = ChatHuggingFace(llm=base)
                _ = chat.invoke("ping")
                return chat

        try:
            return try_model(model_name)
        except Exception as primary_err:
            if fallback_name and fallback_name != model_name:
                try:
                    return try_model(fallback_name)
                except Exception as fb_err:
                    raise RuntimeError(
                        f"Primary '{model_name}' and fallback '{fallback_name}' both failed.\n"
                        f"Primary error: {primary_err}\nFallback error: {fb_err}"
                    ) from fb_err
            raise

    # Local transformers path (heavy; only for strong hardware)
    tok = AutoTokenizer.from_pretrained(model_name, token=hf_token)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_name, device_map="auto", torch_dtype="auto", token=hf_token
    )
    gen = pipeline(
        "text-generation",
        model=mdl,
        tokenizer=tok,
        max_new_tokens=512,
        temperature=0.2,
        top_p=0.9,
        repetition_penalty=1.05,
    )

    class _LocalLLM:
        def invoke(self, prompt: str) -> str:
            out = gen(prompt)
            return out[0]["generated_text"][len(prompt):].strip()

    return _LocalLLM()


# --------------------- retriever + prompt ---------------------
def build_retriever(collection: Optional[str] = None):
    emb = _build_embeddings()
    vs = LCQdrant(
        client=_qdrant_client(),
        collection_name=collection or os.getenv("QDRANT_COLLECTION", "demo_pdf"),
        embeddings=emb,
    )
    return vs.as_retriever(search_kwargs={"k": 4})


RAG_SYSTEM = (
    "You are a helpful assistant. Use ONLY the provided context to answer.\n"
    "If the answer isn't fully in the context, say you don't have enough info.\n"
    "Return concise, factual answers with page references when possible."
)

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM),
        ("human", "Question: {question}\n\nContext:\n{context}\n\nAnswer:"),
    ]
)


# --------------------- main RAG function ---------------------
@traceable(name="rag_answer")
def rag_answer(question: str, config: Optional[RunnableConfig] = None) -> Dict[str, Any]:
    """
    Retrieve from Qdrant, format prompt, run LLM (text or chat), and log feedback to LangSmith.
    """
    logger = LocalJsonLogger("rag")
    retriever = build_retriever()

    logger.on_retriever_start(serialized={"name": "qdrant"}, query=question)
    docs = retriever.invoke(question)
    logger.on_retriever_end(docs)

    context = "\n\n".join([f"[p{d.metadata.get('page')}] {d.page_content.strip()[:1200]}" for d in docs])
    prompt_str = RAG_PROMPT.format(question=question, context=context)

    llm = _get_llm()
    logger.on_chain_start(serialized={"name": "rag_llm"}, inputs={"prompt": prompt_str})

    raw = llm.invoke(prompt_str)
    # Support both string outputs and AIMessage outputs
    answer_text = getattr(raw, "content", raw)
    if not isinstance(answer_text, str):
        answer_text = str(answer_text)

    result = {
        "answer": answer_text.strip(),
        "sources": [{"page": d.metadata.get("page")} for d in docs],
    }

    # Simple LangSmith feedback on this run
    try:
        run = get_current_run_tree()
        if run is not None:
            client = Client()
            has_sources = 1 if any(s.get("page") for s in result["sources"]) else 0
            length_ok = 1 if 30 <= len(result["answer"]) <= 1500 else 0
            client.create_feedback(run_id=run.id, key="has_sources", score=has_sources)
            client.create_feedback(run_id=run.id, key="length_ok", score=length_ok)
    except Exception:
        pass

    logger.on_chain_end(result)
    return result
