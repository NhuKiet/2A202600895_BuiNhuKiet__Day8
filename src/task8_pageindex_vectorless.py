"""
Task 8 — PageIndex Vectorless RAG
Đóng vai trò là phương án dự phòng (fallback) khi Hybrid Search thất bại.
"""

import os
import time
from pathlib import Path
from dotenv import load_dotenv
from pageindex import PageIndexClient

load_dotenv(override=True)

# Khởi tạo client
client = PageIndexClient(api_key=os.environ.get("PAGEINDEX_API_KEY"))

# File để lưu lại DOC_ID sau khi upload
DOC_ID_FILE = Path(__file__).parent.parent / "data" / "pageindex_doc_id.txt"

def upload_legal_document():
    """Upload một file PDF mẫu lên PageIndex để phục vụ query."""
    if DOC_ID_FILE.exists():
        with open(DOC_ID_FILE, "r") as f:
            doc_id = f.read().strip()
            print(f"Đã có DOC_ID: {doc_id}")
            return doc_id

    pdf_path = Path(__file__).parent.parent / "data" / "landing" / "legal" / "blhs-2015-chuong-xx-ma-tuy.pdf"
    if not pdf_path.exists():
        print(f"Không tìm thấy file: {pdf_path}")
        return None

    print(f"Đang upload {pdf_path.name} lên PageIndex...")
    res = client.submit_document(str(pdf_path))
    doc_id = res.get("doc_id")
    
    if doc_id:
        print(f"Upload thành công! DOC_ID: {doc_id}")
        with open(DOC_ID_FILE, "w") as f:
            f.write(doc_id)
        return doc_id
    else:
        print("Upload thất bại.")
        return None

def pageindex_search(query: str, top_k: int = 5) -> list[dict]:
    """
    Vectorless retrieval using PageIndex.
    Fallback khi hybrid search không trả về kết quả phù hợp.
    """
    doc_id = upload_legal_document()
    if not doc_id:
        return []

    # Kiểm tra xem document đã sẵn sàng chưa (PageIndex cần thời gian OCR và phân tích)
    # Tuy nhiên, hàm này sẽ trả về ngay, nếu chưa xử lý xong thì có thể ko có kết quả
    try:
        if not client.is_retrieval_ready(doc_id):
            print("[Cảnh báo] Tài liệu đang được PageIndex xử lý. Kết quả có thể chưa có ngay.")
    except Exception:
        pass
        
    print(f"[PageIndex Fallback] Đang gửi query: '{query}'...")
    try:
        # Gửi truy vấn
        res = client.submit_query(doc_id=doc_id, query=query)
        retrieval_id = res.get("retrieval_id")
        
        # Đợi kết quả (polling đơn giản)
        for _ in range(10):
            status_res = client.get_retrieval(retrieval_id)
            if status_res.get("status") == "completed":
                results = status_res.get("results", [])
                
                formatted_results = []
                for item in results[:top_k]:
                    content = item.get("content", "")
                    score = item.get("score", 0.0)
                    formatted_results.append({
                        "content": content,
                        "score": score,
                        "metadata": {"source": "PageIndex (blhs-2015)"}
                    })
                return formatted_results
            elif status_res.get("status") == "failed":
                print("Lỗi khi xử lý truy vấn trên PageIndex.")
                return []
            
            time.sleep(2)
            
        print("Timeout khi đợi kết quả từ PageIndex.")
        return []
    except Exception as e:
        print(f"Lỗi truy vấn PageIndex: {e}")
        return []

if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    
    # Upload và test
    q = "Hình phạt cho tội trồng cần sa là gì?"
    res = pageindex_search(q, top_k=2)
    print("Kết quả PageIndex:")
    for r in res:
        print("-", r["content"][:200])
