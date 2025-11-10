import os
import sys
import torch
import numpy as np
from PIL import Image
from transformers import CLIPProcessor, CLIPModel, AutoModel
from pymilvus import Collection, connections, db
from pathlib import Path
import shutil
import tempfile
from dotenv import load_dotenv
import io
import base64
from typing import List, Dict, Any, Optional, Union
import json
import time
from dataclasses import dataclass, field

# 添加项目根目录到Python路径，便于模块导入
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# 导入必要的工具类
try:
    from agent.chunk_agent import ChunkAgent, ChunkConfig, ChunkStrategy
    from VLM_V_1.modeling_vlt import VLEncoder, text_hidden_state2embedding, BCEReranker
    # 直接使用本地的 MineruParser，而不是通过 DataAgent
    from mineru_parser import MineruParser
except ImportError as e:
    print(f"导入错误: {e}")
    print("请确保所有必要的模块都已安装")
    sys.exit(1)

# 加载环境变量
load_dotenv()

# ===================== 配置管理类 =====================

@dataclass
class InsertSearchConfig:
    """Insert Search 系统配置类"""
    
    # 文档解析配置
    output_dir: str = "knowledge_storage"
    cls_dir: str = "default"
    lang: str = "ch"
    enable_formula: bool = True
    enable_table: bool = True
    auto_caption: bool = True
    
    # 切片配置
    max_chunk_size: int = 1000
    min_chunk_size: int = 100
    overlap_size: int = 50
    text_strategy: str = "SEMANTIC"
    include_image_caption: bool = True
    include_table_caption: bool = True
    preserve_sentences: bool = True
    preserve_paragraphs: bool = True
    
    # 向量数据库配置
    milvus_host: str = "127.0.0.1"
    milvus_port: int = 19530
    
    # 模型配置
    search_model: str = "siglip"
    clip_model: str = "openai/clip-vit-base-patch32"
    vlm_model_dir: str = "./VLM_V_1"
    reranker_model: str = "maidalun1020/bce-reranker-base_v1"
    
    # 搜索配置
    default_topk: int = 5
    max_topk: int = 20
    default_similarity_threshold: float = 0.7
    
    # 数据目录配置
    data_dir: str = "./database_milvus/val2017"
    
    @classmethod
    def from_env(cls) -> 'InsertSearchConfig':
        """从环境变量创建配置"""
        return cls(
            output_dir=os.getenv("OUTPUT_DIR", "knowledge_storage"),
            cls_dir=os.getenv("CLS_DIR", "default"),
            lang=os.getenv("LANG", "ch"),
            enable_formula=os.getenv("ENABLE_FORMULA", "true").lower() == "true",
            enable_table=os.getenv("ENABLE_TABLE", "true").lower() == "true",
            auto_caption=os.getenv("AUTO_CAPTION", "true").lower() == "true",
            max_chunk_size=int(os.getenv("CHUNK_MAX_CHUNK_SIZE", "1000")),
            min_chunk_size=int(os.getenv("CHUNK_MIN_CHUNK_SIZE", "100")),
            overlap_size=int(os.getenv("CHUNK_OVERLAP_SIZE", "50")),
            text_strategy=os.getenv("CHUNK_TEXT_STRATEGY", "SEMANTIC"),
            include_image_caption=os.getenv("CHUNK_INCLUDE_IMAGE_CAPTION", "true").lower() == "true",
            include_table_caption=os.getenv("CHUNK_INCLUDE_TABLE_CAPTION", "true").lower() == "true",
            preserve_sentences=os.getenv("CHUNK_PRESERVE_SENTENCES", "true").lower() == "true",
            preserve_paragraphs=os.getenv("CHUNK_PRESERVE_PARAGRAPHS", "true").lower() == "true",
            milvus_host=os.getenv("MILVUS_HOST", "127.0.0.1"),
            milvus_port=int(os.getenv("MILVUS_PORT", "19530")),
            search_model=os.getenv("SEARCH_MODEL", "siglip"),
            clip_model=os.getenv("CLIP_MODEL", "openai/clip-vit-base-patch32"),
            vlm_model_dir=os.getenv("VLM_MODEL_DIR", "./VLM_V_1"),
            reranker_model=os.getenv("RERANKER_LOCAL_MODEL", "maidalun1020/bce-reranker-base_v1"),
            data_dir=os.getenv("DATA_DIR", "./database_milvus/val2017"),
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """转换为字典格式"""
        return {
            field.name: getattr(self, field.name)
            for field in self.__dataclass_fields__.values()
        }
    
    @classmethod
    def get_config_descriptions(cls) -> Dict[str, str]:
        """获取配置项说明"""
        return {
            "output_dir": "文档解析结果的输出目录",
            "cls_dir": "知识库分类目录名称",
            "lang": "文档解析语言，支持中文(ch)和英文(en)",
            "enable_formula": "是否启用数学公式解析",
            "enable_table": "是否启用表格解析",
            "auto_caption": "是否自动为图片生成描述",
            "max_chunk_size": "单个文本切片的最大字符数",
            "min_chunk_size": "单个文本切片的最小字符数",
            "overlap_size": "相邻切片的重叠字符数",
            "text_strategy": "文本切片策略(SEMANTIC/DOCUMENT_STRUCTURE/FIXED_SIZE)",
            "include_image_caption": "切片时是否包含图片描述",
            "include_table_caption": "切片时是否包含表格标题",
            "preserve_sentences": "切片时保持句子完整性",
            "preserve_paragraphs": "切片时保持段落完整性",
            "milvus_host": "Milvus数据库主机地址",
            "milvus_port": "Milvus数据库端口",
            "search_model": "搜索模型类型(siglip/clip)",
            "clip_model": "CLIP模型名称或路径",
            "vlm_model_dir": "VLM模型目录路径",
            "reranker_model": "重排序模型名称",
            "default_topk": "默认检索返回的结果数量",
            "max_topk": "最大检索结果数量限制",
            "default_similarity_threshold": "默认相似度阈值",
            "data_dir": "图片数据目录路径",
        }

# ===================== 全局状态管理 =====================

class GlobalState:
    """全局状态管理，避免使用大量global关键字"""
    def __init__(self):
        self.config: Optional[InsertSearchConfig] = None
        self.device: Optional[torch.device] = None
        self.clip_model = None
        self.processor = None
        # 支持多个数据库的集合
        self.image_collection = None
        self.knowledge_collection = None
        self.finance_collection = None
        self.current_db = "image"
        self.vl_encoder = None
        self.model = None
        self.encoder = None
        self.reranker = None
        self.chunkagent = None
        self.chunkconfig = None
        self.data_agent = None

G = GlobalState()

# ===================== 数据库管理 =====================

def switch_database(db_type: str = "image") -> None:
    """切换数据库"""
    if not G.config:
        raise RuntimeError("配置未初始化，请先调用 global_init()")
        
    try:
        if db_type == "image":
            connections.connect(host=G.config.milvus_host, port=G.config.milvus_port)
            db.using_database("text_image_db")
            G.image_collection = Collection("text_image_vector")
            G.image_collection.load()
            G.current_db = "image"
            print(f"[DEBUG] 已切换到图片搜索数据库 ({G.config.milvus_host}:{G.config.milvus_port})")
        elif db_type == "knowledge":
            connections.connect(host=G.config.milvus_host, port=G.config.milvus_port)
            db.using_database("personal_knowledge_db")
            G.knowledge_collection = Collection("knowledge_chunks")
            G.knowledge_collection.load()
            G.current_db = "knowledge"
            print(f"[DEBUG] 已切换到个人知识库数据库 ({G.config.milvus_host}:{G.config.milvus_port})")
        elif db_type == "finance":
            connections.connect(host=G.config.milvus_host, port=G.config.milvus_port)
            db.using_database("finance_db")
            G.finance_collection = Collection("finance_chunks")
            G.finance_collection.load()
            G.current_db = "finance"
            print(f"[DEBUG] 已切换到金融数据库 ({G.config.milvus_host}:{G.config.milvus_port})")
        else:
            raise ValueError(f"未知的数据库类型: {db_type}")
    except Exception as e:
        print(f"[ERROR] 切换数据库失败: {e}")
        raise

def get_current_collection() -> Collection:
    """获取当前活动的集合"""
    if G.current_db == "image":
        return G.image_collection
    elif G.current_db == "knowledge":
        return G.knowledge_collection
    elif G.current_db == "finance":
        return G.finance_collection
    else:
        raise ValueError(f"未知的当前数据库类型: {G.current_db}")

# ===================== 工具函数 =====================

def l2_normalize(embedding: np.ndarray) -> np.ndarray:
    """对embedding进行L2归一化"""
    norm = np.linalg.norm(embedding)
    return embedding if norm == 0 else embedding / norm

# ===================== 文档处理工具 =====================

def process_document_with_agents(file_path: str, config: InsertSearchConfig) -> List:
    """使用Agent工具链处理文档"""
    try:
        # 1. 直接使用 MineruParser 解析文档
        print(f"正在解析文档: {file_path}")
        
        # 确定输出目录
        file_stem = Path(file_path).stem
        output_dir = Path(config.output_dir) / config.cls_dir / file_stem
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # 2. 使用 MineruParser 解析文档
        content_list, md_content = MineruParser.parse_document(
            file_path=file_path,
            output_dir=str(output_dir / "mineru_output"),
            method="auto",
            lang=config.lang,
            backend="pipeline",
            formula=config.enable_formula,
            table=config.enable_table
        )

        # 添加详细的调试信息
        print(f"[DEBUG] 解析结果:")
        print(f"  - content_list 类型: {type(content_list)}")
        print(f"  - content_list 长度: {len(content_list) if content_list is not None else 'None'}")
        print(f"  - md_content 类型: {type(md_content)}")
        print(f"  - md_content 长度: {len(md_content) if md_content else 'None'}")
        
        # 检查输出目录中的文件
        output_files = list((output_dir / "mineru_output").rglob("*")) if (output_dir / "mineru_output").exists() else []
        print(f"  - 输出目录中的文件: {[f.name for f in output_files]}")
        
        # 修复内容检查逻辑
        if content_list is None and (not md_content or md_content.strip() == ""):
            print(f"文档解析失败: 未提取到内容")
            # 尝试手动查找生成的文件
            print(f"[DEBUG] 尝试在输出目录中查找生成的文件...")
            for root, dirs, files in os.walk(output_dir):
                for file in files:
                    full_file_path = os.path.join(root, file)
                    print(f"  - 找到文件: {full_file_path}")
                    
                    # 如果是content_list.json文件，尝试读取
                    if file.endswith('_content_list.json'):
                        try:
                            with open(full_file_path, 'r', encoding='utf-8') as f:
                                recovered_content_list = json.load(f)
                            print(f"  - 成功恢复content_list，包含{len(recovered_content_list)}个元素")
                            content_list = recovered_content_list
                        except Exception as e:
                            print(f"  - 读取content_list文件失败: {e}")
                    
                    # 如果是markdown文件，尝试读取
                    elif file.endswith('.md'):
                        try:
                            with open(full_file_path, 'r', encoding='utf-8') as f:
                                recovered_md_content = f.read()
                            print(f"  - 成功恢复markdown内容，长度{len(recovered_md_content)}字符")
                            md_content = recovered_md_content
                        except Exception as e:
                            print(f"  - 读取markdown文件失败: {e}")
            
            # 如果仍然没有内容，返回空列表
            if not content_list and not md_content:
                return []
        
        # 3. 保存 content_list.json 文件以便 ChunkAgent 使用
        content_list_path = output_dir / f"{file_stem}_content_list.json"
        with open(content_list_path, 'w', encoding='utf-8') as f:
            json.dump(content_list, f, ensure_ascii=False, indent=2)
        print(f"已保存 content_list.json 文件: {content_list_path}")
        
        # 4. 使用ChunkAgent进行切片
        if G.chunkagent is None:
            raise RuntimeError("ChunkAgent未初始化")
        
        # 5. 执行切片
        mineru_output_dir = str(output_dir / "mineru_output" / file_stem / "auto")
        chunks = G.chunkagent.chunk_document(
            str(content_list_path),
            mineru_output_dir,  # 使用MinerU输出目录而不是父级目录
            file_stem
        )
        
        return chunks
        
    except Exception as e:
        print(f"处理文档时出错: {e}")
        return []


def check_duplicates_and_confirm(chunks: List, collection: Collection) -> Dict[str, List]:
    """检查重复切片并提供确认机制"""
    duplicate_results = {'duplicates': [], 'new_items': []}
    
    for chunk in chunks:
        try:
            # 检查数据库中是否存在相同的切片
            existing = collection.query(
                expr=f'source_file == "{chunk.source_file}" && chunk_id == "{chunk.chunk_id}"',
                output_fields=["chunk_id"]
            )
            
            chunk_data = create_chunk_data_for_storage(chunk)
            
            if existing and len(existing) > 0:
                # 获取完整的现有文档信息
                existing_full = collection.query(
                    expr=f'chunk_id == "{existing[0]["chunk_id"]}"',
                    output_fields=["chunk_id", "text_content", "html_content", "parent_id", "relationships"]
                )
                if existing_full:
                    chunk_data['existing_doc'] = {
                        'id': existing_full[0]['chunk_id'],
                        'document': existing_full[0].get('text_content', ''),
                        'metadata': {
                            'html_content': existing_full[0].get('html_content', ''),
                            'parent_id': existing_full[0].get('parent_id', ''),
                            'relationships': existing_full[0].get('relationships', '[]')
                        }
                    }
                duplicate_results['duplicates'].append(chunk_data)
            else:
                duplicate_results['new_items'].append(chunk_data)
                
        except Exception as e:
            print(f"检查重复时出错: {e}")
            duplicate_results['new_items'].append(create_chunk_data_for_storage(chunk))
    
    return duplicate_results

def create_chunk_data_for_storage(chunk) -> Dict[str, Any]:
    """为存储创建切片数据"""
    chunk_data = {
        'content': chunk.content,
        'metadata': {
            'source_file': chunk.source_file or "",
            'chunk_type': chunk.chunk_type.value,
            'chunk_id': chunk.chunk_id,
            'page_idx': chunk.page_idx,
            'chunk_idx': chunk.chunk_idx,
            'parent_document': chunk.parent_document,
            **chunk.metadata
        }
    }
    
    # 为图像和表格类切片添加Base64数据
    if chunk.chunk_type.value in ['image', 'table'] and chunk.content_path:
        try:
            with open(chunk.content_path, 'rb') as f:
                image_data = base64.b64encode(f.read()).decode('utf-8')
                chunk_data['original_content'] = image_data
                chunk_data['metadata']['has_original_content'] = True
        except Exception as e:
            print(f"读取图片文件失败 {chunk.content_path}: {e}")
    
    return chunk_data

def generate_chunk_embedding(chunk, config: InsertSearchConfig) -> Optional[np.ndarray]:
    """根据切片类型生成向量"""
    try:
        chunk_type = chunk.chunk_type.value
        content = chunk.content
        metadata = chunk.metadata
        content_path = chunk.content_path
        
        if chunk_type == 'text':
            _, text_embedding = embeding_text(content)
            return l2_normalize(text_embedding)
            
        elif chunk_type == 'image':
            embedding_type = metadata.get('embedding_type', 'visual')
            if embedding_type == 'visual' and content_path and os.path.exists(content_path):
                try:
                    image = Image.open(content_path).convert('RGB')
                    _, img_embedding = embeding_img(image)
                    return l2_normalize(img_embedding)
                except Exception as e:
                    print(f"处理图片向量失败 {content_path}: {e}")
                    _, text_embedding = embeding_text(content)
                    return l2_normalize(text_embedding)
            else:
                _, text_embedding = embeding_text(content)
                return l2_normalize(text_embedding)
                
        elif chunk_type == 'table':
            embedding_type = metadata.get('embedding_type', 'text')
            if embedding_type == 'visual' and content_path and os.path.exists(content_path):
                try:
                    image = Image.open(content_path).convert('RGB')
                    _, img_embedding = embeding_img(image)
                    return l2_normalize(img_embedding)
                except Exception as e:
                    print(f"处理表格图片向量失败 {content_path}: {e}")
                    _, text_embedding = embeding_text(content)
                    return l2_normalize(text_embedding)
            else:
                _, text_embedding = embeding_text(content)
                return l2_normalize(text_embedding)
                
        elif chunk_type == 'equation':
            _, text_embedding = embeding_text(content)
            return l2_normalize(text_embedding)
            
        else:
            _, text_embedding = embeding_text(content)
            return l2_normalize(text_embedding)
            
    except Exception as e:
        print(f"生成切片向量失败: {e}")
        return None

def create_chunk_json_data(chunk, file_stem: str, config: InsertSearchConfig) -> str:
    """生成JSON格式的切片数据"""
    chunk_json_data = {
        "chunk_id": chunk.chunk_id,
        "chunk_type": chunk.chunk_type.value,
        "content": chunk.content,
        "metadata": chunk.metadata,
        "source_file": chunk.source_file or file_stem,
        "parent_document": chunk.parent_document or file_stem,
        "page_idx": chunk.page_idx,
        "chunk_idx": chunk.chunk_idx,
        "start_pos": chunk.start_pos,
        "end_pos": chunk.end_pos,
        "content_path": str(chunk.content_path) if chunk.content_path else None,
        "related_chunks": chunk.related_chunks,
        "embedding_type": chunk.metadata.get('embedding_type', 'text'),
        "processing_timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
    }
    
    return json.dumps(chunk_json_data, ensure_ascii=False, indent=2)

def create_relationships_json(chunk) -> str:
    """生成关系信息JSON"""
    relationships_data = {
        'related_chunks': chunk.related_chunks,
        'metadata': chunk.metadata,
        'chunk_type': chunk.chunk_type.value,
        'embedding_type': chunk.metadata.get('embedding_type', 'text')
    }
    return json.dumps(relationships_data, ensure_ascii=False)

# ===================== 全局初始化 =====================

def initialize_models(config: InsertSearchConfig) -> None:
    """初始化AI模型"""
    G.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"当前设备: {G.device} (CUDA可用: {torch.cuda.is_available()})")
    
    try:
        # 初始化BCE reranker
        G.reranker = BCEReranker(model_name=config.reranker_model, device=G.device)
        print(f"[INFO] BCE reranker 初始化完成: {config.reranker_model}")
    except Exception as e:
        print(f"[WARNING] BCE reranker 初始化失败: {e}")
        G.reranker = None

    # 初始化主模型
    if config.search_model == "siglip":
        G.model = AutoModel.from_pretrained(config.vlm_model_dir, trust_remote_code=True).to(
            G.device, dtype=torch.float16 if G.device.type == 'cuda' else torch.float32)
        G.model.eval()
        G.encoder = VLEncoder(G.model.config).to(
            G.device, dtype=torch.float16 if G.device.type == 'cuda' else torch.float32)
        G.encoder.eval()
        print(f"[INFO] SigLIP 模型已加载: {config.vlm_model_dir}")
    elif config.search_model == "clip":
        G.clip_model = CLIPModel.from_pretrained(config.clip_model)
        G.processor = CLIPProcessor.from_pretrained(config.clip_model)
        print(f"[INFO] CLIP 模型已加载: {config.clip_model}")
    else:
        raise ValueError(f"未知的模型类型: {config.search_model}")

def initialize_chunk_agent(config: InsertSearchConfig) -> None:
    """初始化ChunkAgent"""
    try:
        strategy_mapping = {
            "SEMANTIC": ChunkStrategy.SEMANTIC,
            "DOCUMENT_STRUCTURE": ChunkStrategy.DOCUMENT_STRUCTURE,
            "FIXED_SIZE": ChunkStrategy.FIXED_SIZE
        }
        
        chunk_strategy = strategy_mapping.get(config.text_strategy, ChunkStrategy.SEMANTIC)
        
        G.chunkconfig = ChunkConfig(
            max_chunk_size=config.max_chunk_size,
            min_chunk_size=config.min_chunk_size,
            overlap_size=config.overlap_size,
            text_strategy=chunk_strategy,
            include_image_caption=config.include_image_caption,
            include_table_caption=config.include_table_caption,
            preserve_sentences=config.preserve_sentences,
            preserve_paragraphs=config.preserve_paragraphs
        )
        
        G.chunkagent = ChunkAgent(G.chunkconfig)
        
        print("[INFO] ChunkAgent 初始化完成:")
        print(f"  - max_chunk_size: {config.max_chunk_size}")
        print(f"  - min_chunk_size: {config.min_chunk_size}")
        print(f"  - overlap_size: {config.overlap_size}")
        print(f"  - text_strategy: {config.text_strategy}")
        
    except Exception as e:
        print(f"[WARNING] ChunkAgent 初始化失败: {e}")
        G.chunkconfig = None
        G.chunkagent = None

def global_init(config: Optional[InsertSearchConfig] = None) -> None:
    """改进的全局初始化函数"""
    # 加载配置
    if config is None:
        config = InsertSearchConfig.from_env()
    G.config = config
    
    print(f"[INFO] 使用配置:")
    print(f"  - 搜索模型: {config.search_model}")
    print(f"  - 输出目录: {config.output_dir}")
    print(f"  - 语言: {config.lang}")
    
    # 初始化模型
    initialize_models(config)
    
    # 初始化ChunkAgent
    initialize_chunk_agent(config)
    
    # 初始化数据库连接
    switch_database("image")
    
    print("[INFO] 全局初始化完成")

# ===================== 搜索增强功能 =====================

def enhance_with_relationships(results, query_text: str, query_img=None):
    """使用 relationships 字段提升检索结果的相关性"""
    collection = get_current_collection()
    enhanced_results = []
    retrieved_ids = set()

    # 1. 初始检索结果，包含 relationships 字段
    for i, hit in enumerate(results[0]):
        try:
            # 调试信息：打印entity的类型
            print(f"[DEBUG] hit.entity 类型: {type(hit.entity)}")
            
            # 处理不同类型的entity对象
            chunk_id = ""
            text_content = ""
            json_content = ""
            parent_id = ""
            relationships = "[]"
            
            # 尝试从entity中提取字段 - 完全重写以避免getattr问题
            if hasattr(hit, 'entity') and hit.entity is not None:
                # 首先尝试作为字典处理
                if isinstance(hit.entity, dict):
                    chunk_id = hit.entity.get("chunk_id", "")
                    text_content = hit.entity.get("text_content", "")
                    json_content = hit.entity.get("html_content", "")
                    parent_id = hit.entity.get("parent_id", "")
                    relationships = hit.entity.get("relationships", "[]")
                    print(f"[DEBUG] 从hit.entity字典提取字段")
                # 如果是字符串类型，尝试JSON解析
                elif isinstance(hit.entity, str):
                    print(f"[DEBUG] hit.entity 是字符串: {hit.entity[:200]}")
                    try:
                        entity_data = json.loads(hit.entity)
                        chunk_id = entity_data.get("chunk_id", "")
                        text_content = entity_data.get("text_content", "")
                        json_content = entity_data.get("html_content", "")
                        parent_id = entity_data.get("parent_id", "")
                        relationships = entity_data.get("relationships", "[]")
                    except json.JSONDecodeError:
                        print(f"[DEBUG] 无法解析JSON字符串")
                        # 如果无法解析，假设字符串本身就是内容
                        chunk_id = f"entity_str_{i}"
                        text_content = hit.entity[:500] if len(hit.entity) > 500 else hit.entity
                        json_content = "{}"
                        parent_id = ""
                        relationships = "[]"
                # 对于其他类型的对象，使用更安全的方式
                else:
                    print(f"[DEBUG] 尝试从entity对象提取字段: {type(hit.entity)}")
                    try:
                        # 首先尝试检查是否有标准属性
                        chunk_id = getattr(hit.entity, 'chunk_id', None)
                        text_content = getattr(hit.entity, 'text_content', None)
                        json_content = getattr(hit.entity, 'html_content', None)
                        parent_id = getattr(hit.entity, 'parent_id', None)
                        relationships = getattr(hit.entity, 'relationships', None)

                        # 如果任何属性为None，设置为默认值
                        chunk_id = chunk_id if chunk_id is not None else ""
                        text_content = text_content if text_content is not None else ""
                        json_content = json_content if json_content is not None else "{}"
                        parent_id = parent_id if parent_id is not None else ""
                        relationships = relationships if relationships is not None else "[]"

                        print(f"[DEBUG] 成功从entity对象提取字段")
                    except Exception as e:
                        print(f"[DEBUG] 从entity对象提取字段失败: {e}")
                        # 作为最后的备选方案，使用基本值
                        chunk_id = f"hit_{i}"
                        text_content = f"无法提取实体内容: {str(e)}"
                        json_content = "{}"
                        parent_id = ""
                        relationships = "[]"
            else:
                print(f"[DEBUG] hit.entity 为空或不存在")
                # 使用基本的hit信息
                chunk_id = f"hit_{i}"
                text_content = f"Hit对象距离: {hit.distance}"
                json_content = "{}"
                parent_id = ""
                relationships = "[]"
                
            print(f"[DEBUG] 提取的字段 - ID: '{chunk_id}', 内容长度: {len(text_content) if text_content else 0}")
            
            distance = hit.distance
            score = 1 - distance

            # 解析JSON内容
            chunk_data = {}
            try:
                if json_content:
                    if isinstance(json_content, str):
                        chunk_data = json.loads(json_content)
                    elif isinstance(json_content, dict):
                        chunk_data = json_content
                    else:
                        chunk_data = {}
            except (json.JSONDecodeError, TypeError) as e:
                print(f"[DEBUG] 警告: 块 {chunk_id} 的JSON内容解析失败: {e}")
                chunk_data = {}

            # 确保 chunk_data 是字典类型
            if not isinstance(chunk_data, dict):
                chunk_data = {}
            
            # 如果所有关键字段都是空的，跳过这条结果
            if not chunk_id and not text_content:
                print(f"[DEBUG] 跳过空结果")
                continue
                
        except Exception as e:
            print(f"[ERROR] 处理搜索结果时出错: {e}")
            import traceback
            traceback.print_exc()
            # 不要跳过，创建一个错误结果项以保持返回格式一致
            enhanced_results.append({
                "id": f"error_{i}",
                "text": f"搜索结果处理出错: {str(e)}",
                "json_data": {},
                "parent_id": "",
                "score": 0.0,
                "relationships": "[]",
                "error": True
            })
            continue

        enhanced_results.append({
            "id": chunk_id,
            "text": text_content,
            "json_data": chunk_data,
            "parent_id": parent_id,
            "score": score,
            "relationships": relationships
        })
        retrieved_ids.add(chunk_id)

    # 2. 遍历 relationships，查找相关块
    for result in enhanced_results[:]:
        try:
            # 确保 result 是字典类型，防止 'str' object has no attribute 'get' 错误
            if isinstance(result, dict):
                rel_list = json.loads(result.get("relationships", "[]"))
            else:
                rel_list = []
        except Exception:
            rel_list = []

        for rel in rel_list:
            related_id = rel.get("target") if isinstance(rel, dict) else None
            if related_id and related_id not in retrieved_ids:
                try:
                    # 获取相关块内容
                    related_data = collection.query(
                        expr=f'chunk_id == "{related_id}"',
                        output_fields=["chunk_id", "text_content", "html_content", "parent_id", "relationships"]
                    )
                    if related_data:
                        related_text = related_data[0].get("text_content", "")
                        related_json_content = related_data[0].get("html_content", "")
                        related_parent = related_data[0].get("parent_id", "")
                        related_relationships = related_data[0].get("relationships", "[]")
                        
                        # 解析相关块的JSON内容
                        related_chunk_data = {}
                        try:
                            if related_json_content:
                                related_chunk_data = json.loads(related_json_content)
                        except json.JSONDecodeError:
                            related_chunk_data = {}
                        
                        # 简单相关性判断
                        if query_text and any(term in related_text.lower() for term in query_text.lower().split()):
                            enhanced_results.append({
                                "id": related_id,
                                "text": related_text,
                                "json_data": related_chunk_data,
                                "parent_id": related_parent,
                                "score": result["score"] * 0.9,
                                "relationships": related_relationships,
                                "relation": f"related to {result['id']}"
                            })
                            retrieved_ids.add(related_id)
                except Exception as e:
                    print(f"获取相关块 {related_id} 时出错: {e}")
                    continue

    # 3. 按分数排序
    enhanced_results.sort(key=lambda x: x["score"], reverse=True)
    return enhanced_results

def deduplicate_search_results(results: List[Dict]) -> List[Dict]:
    """对搜索结果进行去重，处理双入库的切片"""
    if not results:
        return []

    processed_chunks = {}
    deduplicated_results = []

    for result in results:
        # 确保 result 是字典类型，防止 'str' object has no attribute 'get' 错误
        if not isinstance(result, dict):
            continue  # 跳过非字典类型的结果

        metadata = result.get('metadata', {})

        # 确保 metadata 是字典类型
        if not isinstance(metadata, dict):
            metadata = {}

        chunk_type = metadata.get('chunk_type', 'unknown')
        
        if chunk_type in ['image', 'table']:
            # 构建切片的唯一标识符
            source_file = metadata.get('source_file', '')
            page_idx = metadata.get('page_idx', '')
            chunk_strategy = metadata.get('chunk_strategy', '')
            
            # 创建基础标识符
            if chunk_strategy.endswith('_visual'):
                base_strategy = chunk_strategy[:-7]
            elif chunk_strategy.endswith('_text') or chunk_strategy.endswith('_caption'):
                base_strategy = chunk_strategy.rsplit('_', 1)[0]
            else:
                base_strategy = chunk_strategy
            
            if chunk_type == 'image':
                image_path = metadata.get('image_path', '')
                base_key = f"{chunk_type}_{source_file}_{page_idx}_{image_path}_{base_strategy}"
            else:  # table
                table_image_path = metadata.get('table_image_path', '')
                base_key = f"{chunk_type}_{source_file}_{page_idx}_{table_image_path}_{base_strategy}"
            
            # 检查是否已经处理过这个切片
            if base_key in processed_chunks:
                # 合并相似度信息
                existing_result = processed_chunks[base_key]
                embedding_type = metadata.get('embedding_type', 'unknown')
                
                if embedding_type == 'visual':
                    existing_result['visual_similarity'] = 1 - result['distance']
                    existing_result['visual_distance'] = result['distance']
                elif embedding_type == 'text':
                    existing_result['text_similarity'] = 1 - result['distance']
                    existing_result['text_distance'] = result['distance']
                
                existing_result['is_dual_indexed'] = True
            else:
                # 第一次遇到这个切片
                embedding_type = metadata.get('embedding_type', 'unknown')
                
                new_result = result.copy()
                new_result['is_dual_indexed'] = False
                
                if embedding_type == 'visual':
                    new_result['visual_similarity'] = 1 - result['distance']
                    new_result['visual_distance'] = result['distance']
                elif embedding_type == 'text':
                    new_result['text_similarity'] = 1 - result['distance']
                    new_result['text_distance'] = result['distance']
                
                processed_chunks[base_key] = new_result
                deduplicated_results.append(new_result)
        else:
            # 其他类型的切片直接添加
            deduplicated_results.append(result)
    
    return deduplicated_results

# ===================== 核心搜索功能 =====================

def personal_knowledge_search(text: str, img_input=None, topk: int = 5) -> List[str]:
    """在个人知识库中搜索相关的多模态内容"""
    
    if not text and img_input is None:
        return ["请输入文本或上传图片进行搜索"]
    
    try:
        # 切换到个人知识库数据库
        switch_database("knowledge")
        collection = get_current_collection()
        
        # 生成查询向量
        if text and img_input is not None:
            # 多模态查询 - 融合文本和图片
            text_hidden_state, _ = embeding_text(text)
            if G.config.search_model == "siglip":
                img_hidden_state, _ = embeding_input_img(img_input)
            else:
                img_hidden_state, _ = embeding_img(img_input)
            # 融合
            _, query_embedding = embeding_fusion(text_hidden_state, img_hidden_state)
        elif text:
            # 纯文本查询
            _, query_embedding = embeding_text(text)
        else:
            # 纯图片查询
            _, query_embedding = embeding_img(img_input)

        query_embedding = l2_normalize(query_embedding)

        # 在个人知识库中进行相似性搜索
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=topk,
            expr=None,
            output_fields=["chunk_id", "text_content", "html_content", "parent_id", "relationships"],
            timeout=None,
            round_decimal=-1
        )
        
        print(f"[DEBUG] 搜索结果数量: {len(results)}")
        if results and len(results) > 0:
            print(f"[DEBUG] 第一个结果的数量: {len(results[0])}")
            if len(results[0]) > 0:
                first_hit = results[0][0]
                print(f"[DEBUG] 第一个hit对象类型: {type(first_hit)}")
                print(f"[DEBUG] 第一个hit的distance: {first_hit.distance}")
                if hasattr(first_hit, 'entity'):
                    print(f"[DEBUG] 第一个hit.entity类型: {type(first_hit.entity)}")
                    if isinstance(first_hit.entity, dict):
                        print(f"[DEBUG] 第一个hit.entity的keys: {list(first_hit.entity.keys())}")
        
        enhanced_results = enhance_with_relationships(results, text, img_input)

        # 处理搜索结果
        if enhanced_results:
            formatted_results = []
            for i, result in enumerate(enhanced_results):
                chunk_id = result.get("id", "未知ID")
                text_content = result.get("text", "无文本内容")
                json_data = result.get("json_data", {})
                parent_id = result.get("parent_id", "")
                score = result.get("score", 0)

                # 从JSON数据中提取信息，处理可能的解析错误
                try:
                    if isinstance(json_data, str):
                        json_data = json.loads(json_data)
                    elif not isinstance(json_data, dict):
                        json_data = {}
                except (json.JSONDecodeError, TypeError):
                    json_data = {}

                # 确保 json_data 是字典类型
                if not isinstance(json_data, dict):
                    json_data = {}

                chunk_type = json_data.get("chunk_type", "未知类型")
                embedding_type = json_data.get("embedding_type", "text")
                content_path = json_data.get("content_path", "")
                page_idx = json_data.get("page_idx", "未知")
                processing_timestamp = json_data.get("processing_timestamp", "")
                source_file = json_data.get("source_file", "")
                
                # 构建结果显示
                result_display = f"结果 {i+1}:\n"
                result_display += f"块ID: {chunk_id}\n"
                result_display += f"父级ID: {parent_id}\n"
                result_display += f"切片类型: {chunk_type}\n"
                result_display += f"向量类型: {embedding_type}\n"
                result_display += f"源文件: {source_file}\n"
                result_display += f"页面索引: {page_idx}\n"
                result_display += f"相似度分数: {score:.4f}\n"
                result_display += f"内容预览: {text_content[:500]}...\n"
                
                if content_path:
                    result_display += f"内容路径: {content_path}\n"
                if processing_timestamp:
                    result_display += f"处理时间: {processing_timestamp}\n"
                
                result_display += "-" * 60
                formatted_results.append(result_display)
                
            return formatted_results
        else:
            return ["未找到相关内容，请尝试其他查询"]
            
    except Exception as e:
        error_msg = f"搜索过程中出现错误: {str(e)}"
        print(error_msg)
        return [error_msg]


# ===================== 向量生成 =====================

def embeding_text(text: str):
    """将文本转为向量"""
    if G.config.search_model == "siglip":
        with torch.no_grad():
            text_hidden_state = G.encoder.encode_text(text)
            text_hidden_state_mean = text_hidden_state2embedding(text_hidden_state)
            text_hidden_state_list = text_hidden_state_mean.tolist()[0]
        return text_hidden_state, text_hidden_state_list
    else:
        text_inputs = G.processor(text=text, return_tensors="pt")
        with torch.no_grad():
            text_embeddings = G.clip_model.get_text_features(**text_inputs)
        text_embeddings_list = text_embeddings.flatten().detach().numpy().tolist()
        return text_embeddings, text_embeddings_list

def embeding_input_img(img_data):
    """将输入图片转为向量"""
    if G.config.search_model == "siglip":
        with torch.no_grad():
            vision_hidden_state = G.encoder.encode_image(img_data)
            if vision_hidden_state.dim() == 2:
                vision_hidden_state = vision_hidden_state.unsqueeze(0)
            vision_hidden_state_mean = torch.mean(vision_hidden_state, dim=1)
            vision_hidden_state_list = vision_hidden_state_mean.tolist()[0]
        return vision_hidden_state, vision_hidden_state_list
    else:
        img_embeding = G.processor(images=img_data, return_tensors="pt", padding=True)
        with torch.no_grad():
            image_embeddings = G.clip_model.get_image_features(**img_embeding)
        image_embeddings_list = image_embeddings.flatten().detach().numpy().tolist()
        return image_embeddings, image_embeddings_list

def embeding_img(img_data):
    """将图片转为向量并投射到文字向量空间"""
    if G.config.search_model == "siglip":
        with torch.no_grad():
            vision_hidden_state = G.encoder.encode_image(img_data)
            if vision_hidden_state.dim() == 2:
                vision_hidden_state = vision_hidden_state.unsqueeze(0)
            hidden_state = G.model.encode_image(vision_hidden_state)
            hidden_state_list = hidden_state.tolist()[0]
        return hidden_state, hidden_state_list
    else:
        img_embeding = G.processor(images=img_data, return_tensors="pt", padding=True)
        with torch.no_grad():
            image_embeddings = G.clip_model.get_image_features(**img_embeding)
        image_embeddings_list = image_embeddings.flatten().detach().numpy().tolist()
        return image_embeddings, image_embeddings_list

def embeding_fusion(text_hidden_state, vision_hidden_state):
    """将文本和图片向量进行融合"""
    if G.config.search_model == "siglip":
        with torch.no_grad():
            hidden_state = G.model.encode_fusion(text_hidden_state, vision_hidden_state)
            hidden_state_list = hidden_state.tolist()[0]
        return hidden_state, hidden_state_list
    else:
        with torch.no_grad():
            if not isinstance(text_hidden_state, torch.Tensor):
                text_hidden_state = torch.tensor(text_hidden_state, dtype=torch.float32)
            if not isinstance(vision_hidden_state, torch.Tensor):
                vision_hidden_state = torch.tensor(vision_hidden_state, dtype=torch.float32)
            
            fusion_embedding = torch.cat([
                text_hidden_state.flatten(),
                vision_hidden_state.flatten()
            ], dim=0).mean(dim=0, keepdim=True)
            
            fusion_embedding_list = fusion_embedding.detach().numpy().tolist()[0]
        return fusion_embedding, fusion_embedding_list

def rerank_with_bce(rerank_pairs: List[List[str]], model_name: Optional[str] = None, device: Optional[str] = None) -> List[float]:
    """使用 BCE reranker 对 rerank_pairs 进行重排序打分"""
    if not rerank_pairs or not isinstance(rerank_pairs, list):
        return []
    
    if G.reranker is None:
        print("[ERROR] BCE reranker 未初始化")
        return [0.0] * len(rerank_pairs)

    try:
        query = rerank_pairs[0][0] if rerank_pairs else ""
        docs = [pair[1] for pair in rerank_pairs]
        
        scores = G.reranker.rerank(query, docs)
        print(f"[DEBUG] BCE重排序成功，返回 {len(scores)} 个分数")
        return scores

    except Exception as e:
        print(f"[ERROR] 调用BCE重排序失败: {e}")
        # 返回简单的词汇重叠评分作为备用
        fallback_scores = []
        for query, doc in rerank_pairs:
            query_words = set(query.lower().split())
            doc_words = set(doc.lower().split())
            if not query_words:
                fallback_scores.append(0.0)
                continue
            intersection = query_words.intersection(doc_words)
            score = len(intersection) / len(query_words)
            fallback_scores.append(min(1.0, max(0.0, score)))
        return fallback_scores

# ===================== 数据库操作 =====================

def update_image_vector(data_path: str, operator: Collection) -> None:
    """遍历图片文件夹，批量生成图片向量并插入Milvus"""
    idxs, embedings, paths = [], [], []
    total_count = 0
    try:
        for dir_name in os.listdir(data_path):
            sub_dir = os.path.join(data_path, dir_name)
            if not os.path.isdir(sub_dir):
                continue
            for file in os.listdir(sub_dir):
                if not file.endswith('.jpg'):
                    continue
                print(f'正在处理: {dir_name}/{file}')
                image = Image.open(os.path.join(sub_dir, file)).convert('RGB')
                _, embeding = embeding_img(image)
                embeding = l2_normalize(embeding)

                idxs.append(total_count)
                embedings.append(embeding)
                paths.append(os.path.join(sub_dir, file))
                total_count += 1

                if total_count % 50 == 0:
                    data = [idxs, embedings, paths]
                    operator.insert(data)
                    print(f'已插入 {total_count} 条数据')
                    idxs, embedings, paths = [], [], []

            if idxs:
                data = [idxs, embedings, paths]
                operator.insert(data)
                print(f'已插入 {total_count} 条数据')
    except Exception as e:
        print(f"批量插入异常: {e}")
    print(f'图片向量更新完成，总计: {total_count} 条')

def doc_upload(uploaded_files, config: Optional[InsertSearchConfig] = None) -> str:
    """改进的文档上传函数，支持重复检测和确认"""
    if not uploaded_files:
        return "请先选择要上传的文件"
    
    if config is None:
        config = G.config
        if config is None:
            return "系统配置未初始化，请先调用 global_init()"
    
    processed_files = []
    all_errors = []

    # 切换到个人知识库数据库
    switch_database("knowledge")
    collection = get_current_collection()

    # 创建存储目录
    base_storage_dir = Path(config.output_dir)
    base_storage_dir.mkdir(exist_ok=True)

    for file_info in uploaded_files:
        if file_info is None:
            continue

        file_path = file_info.name
        file_name = os.path.basename(file_path)
        file_stem = Path(file_path).stem
        
        try:
            print(f"正在处理: {file_name}")
            
            # 使用改进的文档处理流程
            chunks = process_document_with_agents(file_path, config)
            
            if not chunks:
                error_msg = f"未能生成有效切片: {file_name}"
                all_errors.append(error_msg)
                continue
            
            print(f"[DEBUG] 文档 {file_name} 生成了 {len(chunks)} 个切片")
            
            chunk_count = 0
            for chunk in chunks:
                try:
                    # 正确访问chunk的属性
                    content = chunk.content
                    chunk_id = chunk.chunk_id
                    chunk_type = chunk.chunk_type.value  # 获取枚举值
                    page_idx = chunk.page_idx
                    source_file = chunk.source_file or file_stem
                    parent_document = chunk.parent_document or file_stem
                    
                    print(f"[DEBUG] 处理切片: {chunk_id}, 类型: {chunk_type}, 页面: {page_idx}")
                    
                    # 检查数据库中是否存在相同的切片
                    existing = collection.query(
                        expr=f'chunk_id == "{chunk_id}"',
                        output_fields=["chunk_id"]
                    )
                    
                    if existing and len(existing) > 0:
                        print(f"[INFO] 切片 {chunk_id} 已存在，跳过")
                        continue
                    
                    # 生成向量
                    embedding = generate_chunk_embedding(chunk, config)
                    if embedding is None:
                        print(f"[WARNING] 切片 {chunk_id} 向量生成失败，跳过")
                        continue
                    
                    # 构建存储的JSON数据 - 修正字段结构
                    chunk_json_data = {
                        "chunk_id": chunk_id,
                        "chunk_type": chunk_type,
                        "content": content,
                        "source_file": source_file,
                        "parent_document": parent_document,
                        "page_idx": page_idx if page_idx is not None else "未知",
                        "chunk_idx": chunk.chunk_idx,
                        "start_pos": chunk.start_pos,
                        "end_pos": chunk.end_pos,
                        "content_path": str(chunk.content_path) if chunk.content_path else None,
                        "related_chunks": chunk.related_chunks,
                        "metadata": chunk.metadata,  # 原始metadata
                        "embedding_type": chunk.metadata.get('embedding_type', 'text'),
                        "processing_timestamp": time.strftime('%Y-%m-%d %H:%M:%S')
                    }
                    
                    json_content = json.dumps(chunk_json_data, ensure_ascii=False, indent=2)
                    
                    # 生成关系信息
                    relationships_data = {
                        'related_chunks': chunk.related_chunks,
                        'metadata': chunk.metadata,
                        'chunk_type': chunk_type,
                        'embedding_type': chunk.metadata.get('embedding_type', 'text')
                    }
                    relationships_json = json.dumps(relationships_data, ensure_ascii=False)
                    
                    # 存储到数据库 - 确保字段顺序与数据库schema一致
                    collection.insert([
                        [chunk_id],                    # chunk_id
                        [embedding.tolist()],          # embedding
                        [json_content],                # html_content (实际存储JSON数据)
                        [parent_document],             # parent_id
                        [relationships_json],          # relationships
                        [content]                      # text_content
                    ])
                    
                    chunk_count += 1
                    print(f"[SUCCESS] 成功存储切片: {chunk_id}")
                    
                except Exception as e:
                    error_msg = f"{file_name} - 处理切片失败: {str(e)}"
                    all_errors.append(error_msg)
                    print(f"[ERROR] {error_msg}")
                    continue
            
            if chunk_count > 0:
                processed_files.append(f"{file_name} (共{chunk_count}块)")
                print(f"[SUCCESS] 处理完成: {file_name} - {chunk_count}块内容已存储")
            else:
                all_errors.append(f"{file_name} - 未生成任何有效内容块")

        except Exception as e:
            error_msg = f"处理文件 {file_name} 时出错: {str(e)}"
            all_errors.append(error_msg)
            print(f"[ERROR] {error_msg}")

    # 生成返回信息
    result_msg = ""
    if processed_files:
        result_msg += f"✅ 成功处理 {len(processed_files)} 个文件:\n"
        result_msg += "\n".join([f"  ✓ {name}" for name in processed_files])
        result_msg += f"\n\n📁 文件存储位置: {base_storage_dir.absolute()}"

    if all_errors:
        result_msg += f"\n\n❌ 处理失败 {len(all_errors)} 个错误:\n"
        result_msg += "\n".join([f"  ✗ {error}" for error in all_errors])

    if not processed_files and not all_errors:
        result_msg = "⚠️ 没有找到有效的文件进行处理"

    return result_msg


def image_search(text: str, img_input=None, topk: int = 6) -> Optional[List[str]]:
    """文本或图片检索图片"""
    if not text and img_input is None:
        return None

    try:
        # 切换到图片搜索数据库
        switch_database("image")
        collection = get_current_collection()

        if text:
            _, input_embeding = embeding_text(text)
            input_embeding = l2_normalize(input_embeding)
        else:
            _, input_embeding = embeding_img(img_input)
            input_embeding = l2_normalize(input_embeding)

        # 使用图片搜索数据库进行搜索
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        results = collection.search(
            data=[input_embeding],
            anns_field="embeding_img",
            param=search_params,
            limit=topk,
            expr=None,
            output_fields=["path"],
            timeout=None,
            round_decimal=-1
        )
        
        img_paths = []
        for hit in results[0]:
            # 修复潜在的 'str' object has no attribute 'get' 错误
            if isinstance(hit.entity, dict):
                img_paths.append(hit.entity.get("path"))
            elif isinstance(hit.entity, str):
                # hit.entity 是字符串，直接使用
                img_paths.append(hit.entity)
            else:
                # 尝试从对象获取属性
                try:
                    path = getattr(hit.entity, 'path', None)
                    if path is not None:
                        img_paths.append(str(path))
                    else:
                        img_paths.append(str(hit.entity))
                except Exception:
                    # 作为最后的备选方案，直接转换为字符串
                    img_paths.append(str(hit.entity))
        distances = [hit.distance for hit in results[0]]
        
        # 保存结果到文件
        with open('result.txt', 'w', encoding='utf-8') as f:
            for path, distance in zip(img_paths, distances):
                f.write(f"{path}, 距离: {distance}\n")
                print(f"路径: {path}, 距离: {distance}")

        return img_paths
    except Exception as e:
        print(f"图片搜索时出错: {e}")
        return []

# ===================== 便捷函数 =====================

def format_processing_results(processed_files: List[str], errors: List[str], base_storage_dir: Path) -> str:
    """格式化处理结果"""
    result_msg = ""
    if processed_files:
        result_msg += f"✅ 成功处理 {len(processed_files)} 个文件:\n"
        result_msg += "\n".join([f"  ✓ {name}" for name in processed_files])
        result_msg += f"\n\n📁 文件存储位置: {base_storage_dir.absolute()}"

    if errors:
        result_msg += f"\n\n❌ 处理失败 {len(errors)} 个错误:\n"
        result_msg += "\n".join([f"  ✗ {error}" for error in errors])

    if not processed_files and not errors:
        result_msg = "⚠️ 没有找到有效的文件进行处理"

    return result_msg

def get_system_info() -> Dict[str, Any]:
    """获取系统信息"""
    return {
        "config": G.config.to_dict() if G.config else None,
        "device": str(G.device) if G.device else None,
        "current_db": G.current_db,
        "models_loaded": {
            "search_model": G.config.search_model if G.config else None,
            "reranker": G.reranker is not None,
            "chunk_agent": G.chunkagent is not None,
            "data_agent": G.data_agent is not None
        }
    }

# ===================== 主程序入口 =====================

def main():
    """主程序入口"""
    # 初始化系统
    global_init()
    
    # 检查数据目录并更新图片向量
    if G.config and os.path.exists(G.config.data_dir):
        print(f"[INFO] 更新图片向量数据库: {G.config.data_dir}")
        update_image_vector(G.config.data_dir, get_current_collection())
    else:
        print(f"[WARNING] 数据目录不存在: {G.config.data_dir if G.config else 'N/A'}")
    
    # 显示系统信息
    system_info = get_system_info()
    print(f"[INFO] 系统初始化完成")
    print(f"  - 当前数据库: {system_info['current_db']}")
    print(f"  - 设备: {system_info['device']}")
    print(f"  - 模型状态: {system_info['models_loaded']}")
# 确保模块被导入时自动初始化
def ensure_initialized():
    """确保系统已初始化"""
    if G.config is None:
        print("[INFO] Auto initializing insert_search system...")
        try:
            global_init()
        except Exception as e:
            print(f"[WARNING] Auto initialization failed: {e}")
            print("[INFO] Will retry initialization on first use")

# Temporarily disable auto-initialization to avoid encoding issues
# ensure_initialized()
if __name__ == '__main__':
    main()
