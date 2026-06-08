"""
Task 4 — Chunking & Indexing
Kết hợp: MarkdownHeaderTextSplitter + SemanticChunker
Model: OpenAI text-embedding-3-small
Vector Store: Weaviate Cloud
"""

import os
import sys
import re
from pathlib import Path
from dotenv import load_dotenv

import weaviate
from weaviate.auth import AuthApiKey

sys.stdout.reconfigure(encoding='utf-8')

from langchain_core.documents import Document
from langchain_text_splitters import MarkdownHeaderTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_weaviate.vectorstores import WeaviateVectorStore

DATA_DIR = Path(__file__).parent.parent / "data"
STANDARDIZED_DIR = DATA_DIR / "standardized"

# Nạp các biến môi trường từ .env
load_dotenv(override=True)

def clean_news_markdown(text: str) -> str:
    """Tiền xử lý (Preprocessing) dữ liệu thô: Xóa menu, quảng cáo."""
    lines = text.split('\n')
    cleaned_lines = []
    menu_pattern = re.compile(r'^\s*\*\s+\[.*\]')
    image_link_pattern = re.compile(r'^\s*\[!\[.*\]\(.*\)\]\(.*\)')
    just_link_pattern = re.compile(r'^\s*\[\]\(.*\)')
    
    for line in lines:
        if menu_pattern.match(line): continue
        if image_link_pattern.match(line): continue
        if just_link_pattern.match(line): continue
        
        lower_line = line.strip().lower()
        if lower_line in ["bài đọc nhiều", "bài mới đăng", "video", "trang chủ"]:
            continue
        cleaned_lines.append(line)
        
    return '\n'.join(cleaned_lines)

def get_markdown_files():
    files = []
    for cat in ["news", "legal"]:
        cat_dir = STANDARDIZED_DIR / cat
        if cat_dir.exists():
            files.extend(list(cat_dir.glob("*.md")))
    return files

def main():
    print("=" * 50)
    print("Task 4: Chunking & Indexing (Weaviate + OpenAI)")
    print("=" * 50)

    # 1. Validate API Keys
    openai_key = os.environ.get("OPENAI_API_KEY")
    weaviate_url = os.environ.get("WEAVIATE_URL")
    weaviate_api_key = os.environ.get("WEAVIATE_API_KEY")

    if not all([openai_key, weaviate_url, weaviate_api_key]):
        print("⚠ Thiếu API Key. Hãy kiểm tra lại file .env")
        return
        
    # Chuẩn hóa URL Weaviate (thêm https nếu người dùng quên)
    if not weaviate_url.startswith("http"):
        weaviate_url = "https://" + weaviate_url

    print("\n[1] Khởi tạo OpenAI Embeddings ...")
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")

    print("\n[2] Khởi tạo Chunkers ...")
    headers_to_split_on = [("#", "Header 1"), ("##", "Header 2"), ("###", "Header 3")]
    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False
    )
    semantic_chunker = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile"
    )

    all_docs = []
    files = get_markdown_files()
    if not files:
        print("⚠ Không tìm thấy file Markdown nào trong data/standardized/")
        return

    print(f"\n[3] Đọc, Preprocess và Semantic Chunking {len(files)} files ...")
    for filepath in files:
        content = filepath.read_text(encoding="utf-8")
        if "news" in str(filepath):
            content = clean_news_markdown(content)
        
        # Bước 1: Document-structure Chunking
        md_docs = markdown_splitter.split_text(content)
        for doc in md_docs:
            doc.metadata["source"] = filepath.name
            doc.metadata["category"] = "news" if "news" in str(filepath) else "legal"
            
            # Khắc phục lỗi Weaviate: Tên Property không được chứa khoảng trắng (Header 1 -> Header_1)
            sanitized_metadata = {}
            for k, v in doc.metadata.items():
                sanitized_key = k.replace(" ", "_").replace("-", "_")
                sanitized_metadata[sanitized_key] = v
            doc.metadata = sanitized_metadata

        # Bước 2: Semantic Chunking
        final_docs = semantic_chunker.split_documents(md_docs)
        all_docs.extend(final_docs)
        print(f"  - {filepath.name}: {len(final_docs)} chunks.")

    print(f"\n[4] Kết nối Weaviate và Indexing {len(all_docs)} chunks ...")
    weaviate_client = weaviate.connect_to_weaviate_cloud(
        cluster_url=weaviate_url,
        auth_credentials=AuthApiKey(weaviate_api_key),
        headers={'X-OpenAI-Api-Key': openai_key}
    )
    
    try:
        vectorstore = WeaviateVectorStore.from_documents(
            documents=all_docs,
            embedding=embeddings,
            client=weaviate_client,
            index_name="Document" # Tên class trong Weaviate
        )
        print("\n[OK] Hoàn tất Indexing lên Weaviate Cloud!")
    except Exception as e:
        print(f"\n[Lỗi] Không thể Indexing: {e}")
    finally:
        weaviate_client.close()

if __name__ == "__main__":
    main()
