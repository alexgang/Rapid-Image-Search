#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
金融数据库初始化脚本
解决 finance database 为空数据的问题
"""

import os
import sys

# 添加项目根目录到Python路径
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

def main():
    """Initialize finance database"""
    print("Starting finance database initialization...")

    try:
        # 1. Initialize global configuration first
        print("1. Initializing global configuration...")
        from insert_search import global_init
        global_init()
        print("Global configuration initialized successfully")

        # 2. Create finance RAG system
        print("2. Creating finance RAG system...")
        from rag_from_page_chunks import SimpleRAG

        chunk_json_path = os.path.join(os.path.dirname(__file__), 'all_pdf_page_chunks.json')
        if not os.path.exists(chunk_json_path):
            print(f"ERROR: Data file not found {chunk_json_path}")
            return False

        rag = SimpleRAG(chunk_json_path, db_type="finance")
        print("Finance RAG system created successfully")

        # 3. Initialize database (this will automatically insert data)
        print("3. Initializing database and inserting data...")
        rag.setup()
        print("Database initialization completed")

        # 4. Verify data
        print("4. Verifying data insertion results...")
        from pymilvus import connections, db, Collection

        # Connect to finance database
        connections.connect(host="127.0.0.1", port=19530)
        db.using_database("finance_db")

        collection = Collection("finance_chunks")
        count = collection.num_entities
        print(f"Database record count: {count}")

        if count > 0:
            print("5. Testing search functionality...")
            # Test simple search
            result = rag.query("中恒电气", top_k=3, search_mode="hybrid")
            print(f"Search test successful, returned {len(result.get('chunks', []))} results")

            if result.get('chunks'):
                first_chunk = result['chunks'][0]
                print(f"   Sample result file: {first_chunk.get('metadata', {}).get('file_name', 'N/A')}")
                print(f"   Sample result page: {first_chunk.get('metadata', {}).get('page', 'N/A')}")
                print(f"   Similarity score: {first_chunk.get('score', 0):.4f}")
                print(f"   Content preview: {first_chunk.get('content', 'N/A')[:100]}...")

        print("\nFinance database initialization successful!")
        print("You can now use these functions for finance document Q&A:")
        print("- finance_qa(question, search_mode, top_k)")
        print("- finance_simple_search(question, search_mode, top_k)")

        return True

    except Exception as e:
        print(f"Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)