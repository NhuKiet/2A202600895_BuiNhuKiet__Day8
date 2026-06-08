"""
Task 7 — Reranking Module
Triển khai thuật toán Reciprocal Rank Fusion (RRF) để kết hợp kết quả từ nhiều Retriever.
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')

def rerank(query: str, candidates: list[list[dict]], top_k: int = 5) -> list[dict]:
    """
    Re-score and re-order candidates based on relevance to query using RRF.
    
    Args:
        query: Câu truy vấn (với RRF, không sử dụng query nhưng giữ nguyên chữ ký hàm).
        candidates: Danh sách các mảng kết quả từ các Retriever khác nhau.
                   Ví dụ: [semantic_results, lexical_results]
        top_k: Số lượng kết quả tốt nhất cần trả về.
        
    Returns:
        List of {'content': str, 'score': float, 'metadata': dict} đã được rerank.
    """
    k_constant = 60
    rrf_scores = {}
    
    # Duyệt qua từng mảng kết quả của các Retriever (Semantic, Lexical...)
    for result_list in candidates:
        # result_list đã được sort theo điểm của thuật toán con
        for rank, item in enumerate(result_list):
            content = item["content"]
            metadata = item.get("metadata", {})
            
            # Tính điểm RRF cho rank hiện tại (rank bắt đầu từ 0 nên +1 để tránh chia cho 60+0=60, 60+1=61)
            score = 1.0 / (k_constant + rank + 1)
            
            if content not in rrf_scores:
                rrf_scores[content] = {
                    "content": content,
                    "metadata": metadata,
                    "score": 0.0 # Sẽ cộng dồn RRF score
                }
            
            # Cộng dồn điểm RRF nếu chunk xuất hiện ở nhiều Retriever
            rrf_scores[content]["score"] += score
            
    # Sắp xếp lại theo điểm RRF giảm dần
    reranked_results = list(rrf_scores.values())
    reranked_results = sorted(reranked_results, key=lambda x: x["score"], reverse=True)
    
    # Trả về top_k
    return reranked_results[:top_k]

if __name__ == "__main__":
    # Test script giả lập 2 danh sách kết quả (từ Semantic và Lexical)
    
    semantic_res = [
        {"content": "Đoạn văn A (Nói về hình phạt ma túy)", "metadata": {"source": "luat.md"}},
        {"content": "Đoạn văn B (Nói về vận chuyển ma túy)", "metadata": {"source": "luat.md"}},
        {"content": "Đoạn văn C (Tin tức ca sĩ tàng trữ)", "metadata": {"source": "news.md"}},
    ]
    
    lexical_res = [
        {"content": "Đoạn văn C (Tin tức ca sĩ tàng trữ)", "metadata": {"source": "news.md"}},
        {"content": "Đoạn văn A (Nói về hình phạt ma túy)", "metadata": {"source": "luat.md"}},
        {"content": "Đoạn văn D (Đoạn này chỉ có từ khóa nhưng sai ngữ nghĩa)", "metadata": {"source": "luat.md"}},
    ]
    
    print("=== Trước khi RRF ===")
    print("Semantic Top 1:", semantic_res[0]["content"])
    print("Lexical Top 1: ", lexical_res[0]["content"])
    print("-" * 40)
    
    # Rerank bằng RRF
    candidates_list = [semantic_res, lexical_res]
    final_results = rerank("truy vấn", candidates_list, top_k=3)
    
    print("=== Sau khi chạy RRF ===")
    for i, res in enumerate(final_results):
        print(f"Top {i+1} | RRF Score: {res['score']:.5f} | Content: {res['content']}")
        
    # Phân tích: 
    # Đoạn văn A: hạng 1 (Sem) + hạng 2 (Lex) -> 1/61 + 1/62 = 0.01639 + 0.01612 = 0.03251
    # Đoạn văn C: hạng 3 (Sem) + hạng 1 (Lex) -> 1/63 + 1/61 = 0.01587 + 0.01639 = 0.03226
    # Đoạn A vẫn cao hơn C. Mọi thứ hoạt động hoàn hảo.
