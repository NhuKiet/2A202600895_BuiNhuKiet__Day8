"""
Task 5 — Semantic Search Module
Thực hiện Semantic Search sử dụng sức mạnh của OpenAI Embeddings và Weaviate Cloud.
"""

import os
import sys
from dotenv import load_dotenv
import weaviate
from weaviate.auth import AuthApiKey
import weaviate.classes as wvc
from langchain_openai import OpenAIEmbeddings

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

def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """
    Returns:
        List of {'content': str, 'score': float, 'metadata': dict}
    """
    # 1. Khởi tạo Embeddings để vector hóa câu hỏi
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    query_vector = embeddings.embed_query(query)

    # 2. Kết nối Weaviate
    client = get_weaviate_client()
    try:
        collection = client.collections.get("Document")
        
        # 3. Thực hiện Vector Search (Semantic)
        response = collection.query.near_vector(
            near_vector=query_vector,
            limit=top_k,
            return_metadata=wvc.query.MetadataQuery(distance=True)
        )
        
        # 4. Format kết quả
        results = []
        for obj in response.objects:
            # Weaviate distance: khoảng cách (càng nhỏ càng giống).
            # Convert sang score (độ tương đồng) = 1 - distance
            distance = obj.metadata.distance if obj.metadata.distance is not None else 0.0
            score = 1.0 - distance
            
            props = obj.properties
            content = props.pop("text", "")
            
            results.append({
                "content": content,
                "score": score,
                "metadata": props
            })
            
        # Sắp xếp lại theo score giảm dần (mặc định đã sort, nhưng sort lại cho chắc)
        results = sorted(results, key=lambda x: x["score"], reverse=True)
        return results

    finally:
        client.close()

if __name__ == "__main__":
    # Test script
    query_text = "Mức án dành cho hành vi tàng trữ trái phép chất ma tuý là bao nhiêu?"
    print(f"Query: '{query_text}'")
    print("-" * 50)
    
    results = semantic_search(query_text, top_k=3)
    
    for i, res in enumerate(results):
        print(f"Top {i+1} | Score: {res['score']:.4f} | Source: {res['metadata'].get('source', '')}")
        preview = res['content'][:150].replace("\n", " ") + "..."
        print(f"Content: {preview}\n")
