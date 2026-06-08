"""
Script kiểm tra dữ liệu đã index trên Weaviate Cloud
"""

import os
import sys
import json
from dotenv import load_dotenv
import weaviate
from weaviate.auth import AuthApiKey

sys.stdout.reconfigure(encoding='utf-8')
load_dotenv(override=True)

def main():
    weaviate_url = os.environ.get("WEAVIATE_URL")
    if not weaviate_url.startswith("http"):
        weaviate_url = "https://" + weaviate_url

    client = weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=AuthApiKey(os.environ.get("WEAVIATE_API_KEY")),
        headers={'X-OpenAI-Api-Key': os.environ.get("OPENAI_API_KEY")}
    )

    try:
        collection = client.collections.get("Document")
        
        # Lấy tổng số lượng chunks
        count = len(collection)
        print(f"✅ Đã kết nối thành công tới Weaviate!")
        print(f"✅ Tổng số chunks hiện có trong collection 'Document': {count}\n")
        
        print("🔍 Lấy thử 2 chunks đầu tiên để kiểm tra nội dung và metadata:\n")
        response = collection.query.fetch_objects(limit=2)
        
        for i, obj in enumerate(response.objects):
            print("="*50)
            print(f"CHUNK {i+1} (UUID: {obj.uuid})")
            print("="*50)
            
            # Format properties in cho đẹp
            props = obj.properties
            text = props.pop('text', 'Không có text')
            
            print("[METADATA]:")
            for k, v in props.items():
                print(f"  - {k}: {v}")
                
            print("\n[CONTENT]:")
            # In ra 300 ký tự đầu tiên để xem thử
            preview_text = text if len(text) < 300 else text[:300] + " ... (còn tiếp)"
            print(f"  {preview_text}\n")

    except Exception as e:
        print(f"Lỗi: {e}")
    finally:
        client.close()

if __name__ == "__main__":
    main()
