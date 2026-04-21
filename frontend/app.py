"""
Streamlit frontend for the RAG Assistant.
Run with: streamlit run frontend/app.py
"""

import time
import requests
import streamlit as st

API_URL = "http://localhost:8000/api"

st.set_page_config(page_title="Document Intelligence — RAG Assistant", layout="wide")
st.title("Document Intelligence — RAG Assistant")
st.caption("Upload PDFs, ask questions, get grounded answers with source citations.")

# --- Sidebar: Upload ---
with st.sidebar:
    st.header("Upload Documents")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if uploaded_file and st.button("Ingest Document"):
        with st.spinner("Processing PDF..."):
            try:
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), "application/pdf")}
                resp = requests.post(f"{API_URL}/ingest", files=files, timeout=120)
                if resp.status_code == 200:
                    data = resp.json()
                    st.success(f"{data['message']} — {data['num_chunks']} chunks created.")
                else:
                    st.error(f"Error: {resp.json().get('detail', 'Unknown error')}")
            except requests.ConnectionError:
                st.error("Cannot connect to API. Make sure the backend is running on port 8000.")

    st.divider()
    st.header("Settings")
    retrieval_method = st.radio("Retrieval Method", ["hybrid", "vector"], index=0)
    top_k = st.slider("Top K chunks", min_value=1, max_value=10, value=5)

    st.divider()
    # Health check
    try:
        health = requests.get(f"{API_URL}/health", timeout=5).json()
        st.info(f"{health['message']}")
    except Exception:
        st.warning("API not reachable.")

# --- Main: Chat ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("Source Chunks"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['source']}** (Page {src['page']}) — Score: {src['score']}")
                    st.text(src["content"])
                    st.divider()

# Chat input
if question := st.chat_input("Ask a question about your documents..."):
    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Get answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                resp = requests.post(
                    f"{API_URL}/query",
                    json={"question": question, "retrieval_method": retrieval_method, "top_k": top_k},
                    timeout=60,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    answer = data["answer"]
                    st.markdown(answer)
                    st.caption(f"{data['response_time_seconds']}s | {data['model']} | {data['retrieval_method']}")

                    # Show sources
                    with st.expander("Source Chunks"):
                        for src in data["sources"]:
                            st.markdown(f"**{src['source']}** (Page {src['page']}) — Score: {src['score']}")
                            st.text(src["content"])
                            st.divider()

                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": data["sources"],
                    })
                else:
                    error = resp.json().get("detail", "Something went wrong.")
                    st.error(error)
            except requests.ConnectionError:
                st.error("Cannot connect to API. Is the backend running?")
