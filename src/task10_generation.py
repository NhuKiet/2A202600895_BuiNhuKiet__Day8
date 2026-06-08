"""
Task 10 — Generation Có Citation
Đưa context vào LLM và sinh ra câu trả lời có chứa trích dẫn nguồn.
"""

import sys
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from task9_retrieval_pipeline import retrieve

sys.stdout.reconfigure(encoding='utf-8')
load_dotenv(override=True)

SYSTEM_PROMPT = """Answer the following question comprehensively.
For every statement of fact or claim, immediately insert a citation
in brackets linking to the specific source
(e.g., [Author/Platform Name, Year]).
If the information is not explicitly stated in the provided context
or knowledge base, state 'I cannot verify this information'
rather than guessing.

CONTEXT:
{context}

QUESTION: {question}
ANSWER:"""

def reorder_for_llm(chunks: list[dict]) -> list[dict]:
    """
    Sắp xếp chunks theo pattern: quan trọng nhất ở đầu và cuối, ít quan trọng hơn ở giữa.
    Ví dụ: [1, 3, 5, 4, 2] thay vì [1, 2, 3, 4, 5]
    """
    if len(chunks) <= 2:
        return chunks
        
    ordered = []
    # Các vị trí chẵn vào nửa đầu
    for i in range(0, len(chunks), 2):
        ordered.append(chunks[i])
    # Các vị trí lẻ vào nửa cuối (lắp ngược lại)
    for i in range(len(chunks)-1 if len(chunks)%2 == 0 else len(chunks)-2, 0, -2):
        ordered.append(chunks[i])
        
    return ordered

def generate_with_citation(query: str, context_chunks: list[dict]) -> str:
    """
    1. Reorder chunks để tránh lost in the middle
    2. Format context với source metadata
    3. Inject vào prompt với SYSTEM_PROMPT
    4. Gọi LLM
    """
    if not context_chunks:
        return "I cannot verify this information (No context found)."
        
    # Reorder
    ordered_chunks = reorder_for_llm(context_chunks)
    
    # Format context
    context_str = ""
    for i, chunk in enumerate(ordered_chunks):
        source = chunk["metadata"].get("source", "Unknown Source")
        content = chunk["content"]
        context_str += f"--- Source: {source} ---\n{content}\n\n"
        
    # Tạo Prompt
    prompt = PromptTemplate(template=SYSTEM_PROMPT, input_variables=["context", "question"])
    formatted_prompt = prompt.format(context=context_str, question=query)
    
    # Khởi tạo LLM (Dùng gpt-4o-mini hoặc gpt-3.5-turbo để nhanh và rẻ, top_p=0.9, temperature=0.1 cho tính chính xác)
    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, top_p=0.9)
    
    print("\n[GENERATION] Đang hỏi LLM (OpenAI)...")
    response = llm.invoke(formatted_prompt)
    
    return response.content

def run_end_to_end(query: str):
    print("="*60)
    print(f"USER QUERY: {query}")
    print("="*60)
    
    # 1. Retrieve
    chunks = retrieve(query, top_k=5)
    
    # 2. Generate
    answer = generate_with_citation(query, chunks)
    
    print("\n[FINAL ANSWER]:")
    print(answer)
    print("="*60)

if __name__ == "__main__":
    # Test e2e pipeline
    run_end_to_end("Tội sản xuất trái phép chất ma túy có mức phạt cao nhất là bao nhiêu, và ở khoản nào điều nào?")
