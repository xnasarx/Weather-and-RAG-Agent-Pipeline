import os
import json
from dotenv import load_dotenv
load_dotenv(override=True)

import streamlit as st

from agent_graph import run_agent
from rag_handler import ingest_pdf_into_qdrant

st.set_page_config(page_title="AI Pipeline", layout="wide")

st.sidebar.title("AI Pipeline Controls")
route = st.sidebar.radio("Mode", options=["auto", "weather", "rag"], index=0)
st.sidebar.write("**Vector Store**")
if st.sidebar.button("Build / Refresh Qdrant from PDF"):
    with st.spinner("Ingesting PDF into Qdrant..."):
        vs, n = ingest_pdf_into_qdrant()
    st.sidebar.success(f"Ingest complete: {n} chunks")

st.sidebar.write("---")
st.sidebar.write("**Paths/Env (read-only)**")
st.sidebar.code(
    f"PDF_PATH={os.getenv('PDF_PATH')}\nQDRANT={os.getenv('QDRANT_HOST')}:{os.getenv('QDRANT_PORT')}\nCOLL={os.getenv('QDRANT_COLLECTION')}\nHF_LLM_MODEL={os.getenv('HF_LLM_MODEL')}\nUSE_HF_INFERENCE={os.getenv('USE_HF_INFERENCE')}"
)

st.title("🔹 LangGraph Agent: Weather + RAG")
st.caption("LangChain + LangGraph + LangSmith + Qdrant")

if "chat" not in st.session_state:
    st.session_state.chat = []

# Chat history render
for msg in st.session_state.chat:
    with st.chat_message("user" if msg["role"] == "user" else "assistant"):
        st.write(msg["content"])

prompt = st.chat_input("Ask for weather (e.g., 'weather in Delhi') or query your PDF...")

if prompt:
    st.session_state.chat.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.write(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running agent..."):
            try:
                msgs = run_agent(prompt, route=route)
            except Exception as e:
                st.error(f"Error running agent: {str(e)}")
                st.session_state.chat.append({
                    "role": "ai", 
                    "content": f"Sorry, an error occurred: {str(e)}"
                    })
                st.stop()
        # only display the last AI message
        ai_msg = [m for m in msgs if m["role"] == "ai"][-1]
        st.write(ai_msg["content"])
        st.session_state.chat.append(ai_msg)

st.write("---")
st.subheader("📜 Local JSON Logs (examples)")

col1, col2 = st.columns(2)
with col1:
    st.write("**RAG Logs:** `docs/logs/rag_runs.jsonl`")
    if os.path.exists("docs/logs/rag_runs.jsonl"):
        with open("docs/logs/rag_runs.jsonl", "r", encoding="utf-8") as f:
            lines = f.readlines()[-5:]
        st.code("".join(lines) if lines else "(empty)")

with col2:
    st.write("**Weather Logs:** `docs/logs/weather_runs.jsonl`")
    if os.path.exists("docs/logs/weather_runs.jsonl"):
        with open("docs/logs/weather_runs.jsonl", "r", encoding="utf-8") as f:
            lines = f.readlines()[-5:]
        st.code("".join(lines) if lines else "(empty)")

st.write("---")
st.subheader("🗺️ Graph")

graph_path = "docs/graph.png"
if os.path.exists(graph_path):
    try:
        from PIL import Image
        img = Image.open(graph_path)

        # Display a clean, centered, capped-width preview
        max_display_w = 900 
        display_w = min(img.width, max_display_w)

        # Center the image using columns
        left, mid, right = st.columns([1, 3, 1])
        with mid:
            st.image(img, width=display_w, caption="LangGraph topology")

        # Offer full-size inside an expander so the page stays tidy
        with st.expander("Open full-size graph"):
            st.image(graph_path)
    except Exception:
        # Pillow not available or image open failed → fallback
        st.image(graph_path, width=900, caption="LangGraph topology")
else:
    st.info("Graph diagram not available yet.")
