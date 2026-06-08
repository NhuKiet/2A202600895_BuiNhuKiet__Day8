"""
Task 9 — Retrieval Pipeline Hoàn Chỉnh
Kết hợp Semantic Search, Lexical Search, Reranking RRF và PageIndex Fallback.
"""

import sys
from task5_semantic_search import semantic_search
from task6_lexical_search import lexical_search
from task7_reranking import rerank
from task8_pageindex_vectorless import pageindex_search

sys.stdout.reconfigure(encoding='utf-8')

def retrieve(query: str, top_k: int = 5, score_threshold: float = 0.015) -> list[dict]:
    """
    1. Chạy semantic_search + lexical_search
    2. Merge kết quả qua RRF
    3. Nếu top result score < threshold -> fallback PageIndex
    4. Return top_k results
    """
    print(f"\n[PIPELINE] Bắt đầu tìm kiếm cho query: '{query}'")
    
    # Bước 1: Gọi song song 2 retriever (Ở đây gọi tuần tự để code dễ hiểu)
    # Lấy top_k lớn hơn một chút để RRF có nhiều ứng viên
    sem_results = semantic_search(query, top_k=10)
    lex_results = lexical_search(query, top_k=10)
    
    print(f"  + Đã tìm thấy {len(sem_results)} Semantic chunks và {len(lex_results)} Lexical chunks.")
    
    # Bước 2: Reranking bằng RRF
    rrf_results = rerank(query, [sem_results, lex_results], top_k=top_k)
    
    # Bước 3: Đánh giá chất lượng và Fallback
    if not rrf_results:
        best_score = 0
    else:
        best_score = rrf_results[0]["score"]
        
    print(f"  + Best RRF Score hiện tại: {best_score:.5f} (Threshold: {score_threshold})")
    
    if best_score < score_threshold:
        print("  => Điểm quá thấp. Kích hoạt PageIndex Vectorless Fallback...")
        pi_results = pageindex_search(query, top_k=top_k)
        if pi_results:
            print("  => Đã lấy được kết quả từ PageIndex.")
            return pi_results
        else:
            print("  => PageIndex cũng không tìm thấy kết quả phù hợp.")
            
    print("  => Hybrid Search thành công!")
    return rrf_results

if __name__ == "__main__":
    # Test query hợp lệ (sẽ ra RRF tốt)
    valid_query = "Luật hình sự ma tuý"
    res1 = retrieve(valid_query)
    
    # Test query không liên quan (sẽ trigger fallback)
    invalid_query = "Cách nấu phở bò"
    res2 = retrieve(invalid_query)
