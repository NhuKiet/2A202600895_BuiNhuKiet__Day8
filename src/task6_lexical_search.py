"""
Task 6 — Lexical Search Module
Sử dụng phương pháp BM25 (built-in của Weaviate) để tìm kiếm theo từ khóa chính xác.
"""

import os
import sys
from dotenv import load_dotenv
import weaviate
from weaviate.auth import AuthApiKey
import weaviate.classes as wvc

sys.stdout.reconfigure(encoding='utf-8')

# Nạp các biến môi trường
load_dotenv(override=True)

def get_weaviate_client():
    weaviate_url = os.environ.get("WEAVIATE_URL")
    if not weaviate_url.startswith("http"):
        weaviate_url = "https://" + weaviate_url

    return weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=AuthApiKey(os.environ.get("WEAVIATE_API_KEY")),
        headers={'X-OpenAI-Api-Key': os.environ.get("OPENAI_API_KEY")}
    )

def lexical_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Returns:
        List of {'content': str, 'score': float, 'metadata': dict}
    """
    client = get_weaviate_client()
    try:
        collection = client.collections.get("Document")
        
        # Thực hiện Lexical Search sử dụng thuật toán BM25 của Weaviate
        response = collection.query.bm25(
            query=query,
            limit=top_k,
            return_metadata=wvc.query.MetadataQuery(score=True)
        )
        
        results = []
        for obj in response.objects:
            # BM25 score do Weaviate tính toán dựa trên TF-IDF
            score = obj.metadata.score if obj.metadata.score is not None else 0.0
            
            props = obj.properties
            content = props.pop("text", "")
            
            results.append({
                "content": content,
                "score": score,
                "metadata": props
            })
            
        return results

    finally:
        client.close()

if __name__ == "__main__":
    # Test script
    query_text = "Điều 259"
    print(f"Query (Keyword): '{query_text}'")
    print("-" * 50)
    
    results = lexical_search(query_text, top_k=3)
    
    for i, res in enumerate(results):
        print(f"Top {i+1} | BM25 Score: {res['score']:.4f} | Source: {res['metadata'].get('source', '')}")
        preview = res['content'][:150].replace("\n", " ") + "..."
        print(f"Content: {preview}\n")
