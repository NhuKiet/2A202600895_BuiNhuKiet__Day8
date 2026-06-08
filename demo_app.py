import streamlit as st
import sys
import os

# Đảm bảo import được các module trong src/
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

from task9_retrieval_pipeline import retrieve
from task10_generation import generate_with_citation

st.set_page_config(page_title="RAG Chatbot Demo", page_icon="🤖")

st.title("⚖️ Trợ Lý Pháp Luật & Tin Tức (RAG Demo)")
st.markdown("Hệ thống RAG sử dụng **Hybrid Search + RRF + Weaviate + PageIndex Fallback**.")

# Khởi tạo lịch sử chat
if "messages" not in st.session_state:
    st.session_state.messages = []

# Hiển thị lịch sử chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        # Nếu có nguồn tài liệu, hiển thị trong expander
        if "sources" in message:
            with st.expander("📄 Nguồn tham khảo (Retrieved Chunks)"):
                for idx, chunk in enumerate(message["sources"]):
                    st.markdown(f"**Nguồn {idx+1}:** `{chunk['metadata'].get('source', 'Unknown')}` (Điểm RRF: {chunk.get('score', 0):.4f})")
                    st.info(chunk["content"][:300] + "...")

# Nhận input từ user
if prompt := st.chat_input("Nhập câu hỏi về luật hoặc tin tức ma túy..."):
    # Hiển thị câu hỏi của user
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Xử lý RAG Pipeline
    with st.chat_message("assistant"):
        with st.spinner("Đang lục lọi tài liệu bằng Hybrid Search..."):
            # 1. Retrieval
            chunks = retrieve(prompt, top_k=5)
            
        with st.spinner("Đang suy nghĩ câu trả lời (OpenAI)..."):
            # 2. Generation
            answer = generate_with_citation(prompt, chunks)
            
        st.markdown(answer)
        
        # Lưu vào lịch sử
        st.session_state.messages.append({
            "role": "assistant", 
            "content": answer,
            "sources": chunks
        })
        
        # Hiển thị source cho câu trả lời hiện tại
        with st.expander("📄 Nguồn tham khảo (Retrieved Chunks)"):
            if not chunks:
                st.warning("Không tìm thấy dữ liệu liên quan.")
            else:
                for idx, chunk in enumerate(chunks):
                    st.markdown(f"**Nguồn {idx+1}:** `{chunk['metadata'].get('source', 'Unknown')}` (Điểm RRF: {chunk.get('score', 0):.4f})")
                    st.info(chunk["content"][:300] + "...")
