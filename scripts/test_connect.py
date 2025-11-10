from pymilvus import connections, db
from pymilvus import Collection, utility, connections, db
from pymilvus import CollectionSchema, FieldSchema, DataType
from pymilvus import Collection, db, connections

from pymilvus import MilvusClient, DataType, Function, FunctionType
import numpy as np
import argparse

def create_image_database():
    """创建图片搜索数据库"""
    print("[DEBUG] 创建图片搜索数据库...")
    conn = connections.connect(host="127.0.0.1", port=19530)
    dbs = db.list_database()
    if "text_image_db" not in dbs:
        database = db.create_database("text_image_db")
        print("[DEBUG] 数据库 text_image_db 已创建。")
    else:
        print("[DEBUG] 数据库 text_image_db 已存在。")
    db.using_database("text_image_db")
    print("[DEBUG] 图片搜索数据库列表:", db.list_database())

def create_knowledge_database():
    """创建个人知识库数据库"""
    print("[DEBUG] 创建个人知识库数据库...")
    conn = connections.connect(host="127.0.0.1", port=19530)
    dbs = db.list_database()
    if "personal_knowledge_db" not in dbs:
        database = db.create_database("personal_knowledge_db")
        print("[DEBUG] 数据库 personal_knowledge_db 已创建。")
    else:
        print("[DEBUG] 数据库 personal_knowledge_db 已存在。")
    db.using_database("personal_knowledge_db")
    print("[DEBUG] 个人知识库数据库列表:", db.list_database())

def create_finance_database():
    """创建金融数据库"""
    print("[DEBUG] 创建金融数据库...")
    conn = connections.connect(host="127.0.0.1", port=19530)
    dbs = db.list_database()
    if "finance_db" not in dbs:
        database = db.create_database("finance_db")
        print("[DEBUG] 数据库 finance_db 已创建。")
    else:
        print("[DEBUG] 数据库 finance_db 已存在。")
    db.using_database("finance_db")
    print("[DEBUG] 金融数据库列表:", db.list_database())

def delete_database(db_name):
    """删除指定数据库"""
    print(f"[DEBUG] 删除数据库 {db_name}...")
    conn = connections.connect(host="127.0.0.1", port=19530)
    dbs = db.list_database()
    if db_name in dbs:
        db.drop_database(db_name)
        print(f"[DEBUG] 数据库 {db_name} 已删除。")
    else:
        print(f"[DEBUG] 数据库 {db_name} 不存在。")

def create_image_collection():
    """创建图片搜索集合"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database("text_image_db")
    
    m_id = FieldSchema(name="m_id", dtype=DataType.INT64, is_primary=True)
    embeding_img = FieldSchema(name="embeding_img", dtype=DataType.FLOAT_VECTOR, dim=768)
    path = FieldSchema(name="path", dtype=DataType.VARCHAR, max_length=256)
    schema = CollectionSchema(
        fields=[m_id, embeding_img, path],
        description="text to image embedding search",
        enable_dynamic_field=True
    )
    
    collection_name = "text_image_vector"
    if utility.has_collection(collection_name):
        print(f"[DEBUG] 集合 {collection_name} 已存在")
        return
    
    collection = Collection(name=collection_name, schema=schema, using='default', shards_num=2)
    print(f"[DEBUG] 图片搜索集合 {collection_name} 已创建")

def create_knowledge_collection():
    """创建个人知识库集合"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database("personal_knowledge_db")
    
    # 个人知识库需要更复杂的schema来支持多模态内容
    chunk_id = FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=128)
    embedding = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
    html_content = FieldSchema(name="html_content", dtype=DataType.VARCHAR, max_length=65535)
    parent_id = FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=128)
    relationships = FieldSchema(name="relationships", dtype=DataType.VARCHAR, max_length=4096)
    text_content = FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=65535)
    
    schema = CollectionSchema(
        fields=[chunk_id, embedding, html_content, parent_id, relationships, text_content],
        description="personal knowledge base multimodal search",
        enable_dynamic_field=True
    )
    
    collection_name = "knowledge_chunks"
    if utility.has_collection(collection_name):
        print(f"[DEBUG] 集合 {collection_name} 已存在")
        return
    
    collection = Collection(name=collection_name, schema=schema, using='default', shards_num=2)
    print(f"[DEBUG] 个人知识库集合 {collection_name} 已创建")

def create_finance_collection():
    """创建金融数据集合"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database("finance_db")
    # 定义分词器参数
    analyzer_params = {
        "type": "chinese"  # 指定分词器类型为中文
    }
    # 金融数据集合schema - 专门用于金融文档RAG检索
    chunk_id = FieldSchema(name="chunk_id", dtype=DataType.VARCHAR, is_primary=True, max_length=100)
    embedding = FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=768)
    sparse_embedding = FieldSchema(name="sparse_bm25", dtype=DataType.SPARSE_FLOAT_VECTOR)
    text_content = FieldSchema(name="text_content", dtype=DataType.VARCHAR, max_length=32768, enable_analyzer=True, analyzer_params=analyzer_params, enable_match=True)
    file_name = FieldSchema(name="file_name", dtype=DataType.VARCHAR, max_length=200)
    page = FieldSchema(name="page", dtype=DataType.VARCHAR, max_length=50)
    
    schema = CollectionSchema(
        fields=[chunk_id, embedding, sparse_embedding, text_content, file_name, page],
        description="finance documents RAG search with Sparse-BM25 support",
        enable_dynamic_field=True
    )

    bm25_function = Function(
       name="bm25",
       function_type=FunctionType.BM25,
       input_field_names=["text_content"],
       output_field_names=["sparse_bm25"],
    )
    schema.add_function(bm25_function)  # 启用Sparse-BM25功能)

    collection_name = "finance_chunks"
    if utility.has_collection(collection_name):
        print(f"[DEBUG] 集合 {collection_name} 已存在")
        return
    
    collection = Collection(name=collection_name, schema=schema, using='default', shards_num=2)
    print(f"[DEBUG] 金融数据集合 {collection_name} 已创建（支持Sparse-BM25）")

def create_index_for_collection(db_name, collection_name, vector_field, index_name=None):
    """为指定集合创建索引"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database(db_name)
    
    index_params = {
        "metric_type": "COSINE",
        "index_type": "IVF_FLAT",
        "params": {"nlist": 1024},
        "index_name": index_name
    }
    if index_name:
            index_params['index_name'] = index_name

    collection = Collection(collection_name)
    if index_name and collection.has_index():
        collection.drop_index()
    elif not index_name and collection.has_index():
        collection.drop_index()

    
    collection.create_index(
        field_name=vector_field,
        index_params=index_params
    )
    
    print(f"[DEBUG] 为集合 {collection_name} 的字段 {vector_field} 创建索引完成")
    utility.index_building_progress(collection_name)

def create_image_index():
    """创建图片搜索索引"""
    create_index_for_collection("text_image_db", "text_image_vector", "embeding_img")

def create_knowledge_index():
    """创建个人知识库索引"""
    create_index_for_collection("personal_knowledge_db", "knowledge_chunks", "embedding")

def create_finance_index():
    """创建金融数据索引"""
    create_index_for_collection("finance_db", "finance_chunks", "embedding", index_name="embedding_index")

def create_finance_sparse_index():
    """创建金融数据稀疏倒排索引（BM25）"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database("finance_db")
    collection = Collection("finance_chunks")
    # BM25倒排索引参数
    sparse_index_params = {
        "index_name":"sparse_bm25_index",
        "index_type":"SPARSE_WAND",
        "metric_type":"BM25"
    }

    collection.create_index(
        field_name="sparse_bm25",
        index_params=sparse_index_params
    )
    #list all indexs

    print(f"[DEBUG] 为集合 finance_chunks 的字段 sparse_embedding 创建BM25倒排索引完成")
    utility.index_building_progress("finance_chunks")

def delete_collection(db_name, collection_name):
    """删除指定集合"""
    conn = connections.connect(host="127.0.0.1", port=19530)
    db.using_database(db_name)
    
    if utility.has_collection(collection_name):
        collection = Collection(collection_name)
        collection.drop()
        print(f"[DEBUG] 集合 {collection_name} 已删除")
    else:
        print(f"[DEBUG] 集合 {collection_name} 不存在")

def init_all_databases():
    """初始化所有数据库和集合"""
    print("[DEBUG] 开始初始化所有数据库...")
    
    # 创建图片搜索数据库
    create_image_database()
    create_image_collection()
    create_image_index()
    
    # 创建个人知识库数据库
    create_knowledge_database()
    create_knowledge_collection()
    create_knowledge_index()
    
    # 创建金融数据库
    create_finance_database()
    create_finance_collection()
    create_finance_index()
    create_finance_sparse_index()  # 新增：BM25索引
    print("[DEBUG] 所有数据库初始化完成")

# 兼容原有函数名
def crete_database():
    return create_image_database()

def create_collection():
    return create_image_collection()

def create_index():
    return create_image_index()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Milvus数据库管理工具")
    parser.add_argument('--init', action='store_true', help='初始化所有数据库')
    parser.add_argument('--delete', action='store_true', help='删除所有数据库')
    args = parser.parse_args()
    if args.init:
        print("[INFO] 开始初始化所有数据库...")
        init_all_databases()
    elif args.delete:
        print("[INFO] 开始删除所有数据库...")
        # 可选：删除数据库
        delete_collection("text_image_db", "text_image_vector")
        delete_collection("personal_knowledge_db", "knowledge_chunks")
        delete_collection("finance_db", "finance_chunks")
        delete_database("text_image_db")
        delete_database("personal_knowledge_db")
        delete_database("finance_db")
    else:
        print("请指定操作参数: --init 初始化数据库, --delete 删除数据库")

    # 可选：删除数据库
    #delete_collection("text_image_db", "text_image_vector")
    #delete_collection("personal_knowledge_db", "knowledge_chunks")
    #delete_collection("finance_db", "finance_chunks")
    #delete_database("text_image_db")
    #delete_database("personal_knowledge_db")
    #delete_database("finance_db")
