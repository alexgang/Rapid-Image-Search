> 本项目是在 [https://github.com/Albert337/tiny_img_text_retrivery_system](https://github.com/Albert337/tiny_img_text_retrivery_system) 这个 CLIP 图片搜索 demo 的基础上修改和扩展而来。

> 项目的图片数据库路径以及模型路径可以在 `cfg/config.yaml` 文件中进行设定。

# Multimodal Search System with Personal Knowledge Base

This project implements a comprehensive multimodal search system based on CLIP/SigLip algorithms, supporting:
- **Image Search**: Text-to-image, image-to-image, and mixed (text+image) search
- **Personal Knowledge Base**: Document upload, parsing, and intelligent retrieval with relationship enhancement
- **Finance Database**: Professional financial document RAG system with hybrid search (vector + BM25)

---

## 1. Milvus Vector DB Docker Installation

First, install [Docker](https://docs.docker.com/get-docker/) if not already installed.

Then, pull and run the Milvus standalone Docker image:

docker pull milvusdb/milvus:latest 

###单独启动
docker run -d \
   --name milvus-standalone \
   --security-opt seccomp:unconfined \
   -e ETCD_USE_EMBED=true \
   -e ETCD_DATA_DIR=/var/lib/milvus/etcd \
   -e ETCD_CONFIG_PATH=/milvus/configs/embedEtcd.yaml \
   -e COMMON_STORAGETYPE=local \
   -v $(pwd)/volumes/milvus:/var/lib/milvus \
   -v $(pwd)/embedEtcd.yaml:/milvus/configs/embedEtcd.yaml \
   -v $(pwd)/user.yaml:/milvus/configs/user.yaml \
   -p 19530:19530 \
   -p 9091:9091 \
   -p 2379:2379 \
   --health-cmd="curl -f http://localhost:9091/healthz" \
   --health-interval=30s \
   --health-start-period=90s \
   --health-timeout=20s \
   --health-retries=3 \
   milvusdb/milvus:v2.4.14

 ###test connect
 python scripts/test_connect.py


- The default Milvus server will be available at `127.0.0.1:19530`.

---

## 2. Database Initialization with `scripts/test_connect.py`

Use the provided script to initialize the Milvus database, create collections, and build indexes for all three databases.

### 初始化所有数据库
python scripts/test_connect.py --init


### 删除所有数据库（慎用）
python scripts/test_connect.py --delete


### 数据库结构说明

This script will create three separate databases:

#### 2.1 图片搜索数据库 (`text_image_db`)
- **集合**: `text_image_vector`
- **用途**: 存储图片向量，支持文本-图片、图片-图片检索
- **字段**: `m_id`, `embeding_img`, `path`

#### 2.2 个人知识库数据库 (`personal_knowledge_db`)
- **集合**: `knowledge_chunks`
- **用途**: 存储多模态文档片段，支持关系增强检索
- **字段**: `chunk_id`, `embedding`, `html_content`, `parent_id`, `relationships`, `text_content`

#### 2.3 金融数据库 (`finance_db`)
- **集合**: `finance_chunks`
- **用途**: 专业金融文档RAG检索，支持混合搜索（向量+BM25）
- **字段**: `chunk_id`, `embedding`, `sparse_bm25`, `text_content`, `file_name`, `page`
- **特性**: 支持中文分词器和BM25稀疏向量检索

---


## 3. Start the Image Search Service

Install dependencies:

pip install -r requirements.txt


Then start the web service:

python scripts/main.py



- The web UI will be available at: [http://localhost:6006](http://localhost:6006)

---

### Web UI 访问地址

- **主页面**: [http://localhost:6006](http://localhost:6006)
- **Gradio Web UI**: [http://localhost:6006/gradio](http://localhost:6006/gradio)
- **静态文件访问**: [http://localhost:6006/datas](http://localhost:6006/datas)

系统基于 **FastAPI + Gradio** 构架，提供现代化的 Web 界面和 API 接口。

---

## 4. Web UI Usage

The web interface now provides **three main tabs**:

### 4.1 Image Search Tab

Supports three search modes:

- **Text-to-Image Search**:  
  Enter a text description in the "Text" box, leave the image input empty, and click "Search". The system will return images most relevant to the text.

- **Image-to-Image Search**:  
  Upload an image in the "Image" input, leave the text box empty, and click "Search". The system will return images visually similar to the uploaded image.

- **Mixed (Text+Image) Search**:  
  Enter both a text description and upload an image, then click "Search". The system will combine both modalities to find the most relevant images.

The top 6 results will be displayed on the right.

### 4.2 Personal Knowledge Base Tab

#### Document Upload
- **Supported Formats**: PDF, Word (.docx), PowerPoint (.pptx), Excel (.xlsx), Markdown (.md), Text (.txt)
- **Multimodal Processing**: Automatically extracts text, images, and tables from documents
- **Semantic Chunking**: Divides content into meaningful chunks while preserving relationships
- **Upload Process**: Select multiple files → Click "Process Upload" → View processing status

#### Knowledge Base Search
- **Text Search**: Enter keywords or questions to find relevant content chunks
- **Image Search**: Upload an image to find visually similar content
- **Mixed Search**: Combine text and image for more precise results
- **Relationship Enhancement**: Automatically includes related chunks to provide comprehensive results

#### Search Results
Each result displays:
- Chunk ID and Parent ID
- Similarity score
- Content preview
- Relationship information
- Enhancement details (if applicable)

### 4.3 Finance Database Tab *(NEW)*

专门的金融文档RAG检索系统，支持高级混合搜索模式。

#### 系统初始化
- **Initialize Finance RAG**: 点击按钮初始化金融RAG系统
- **Browse Source Files**: 浏览 `/datas` 目录下的所有源文件，支持 PDF 预览

#### 金融问答功能
- **检索模式选择**:
  - `hybrid`: 混合检索（向量+BM25+BCE重排序）**推荐**
  - `vector`: 纯向量检索（COSINE相似度）
  - `bm25`: 纯BM25文本检索
- **检索数量**: 1-10个结果可调
- **Generate Answer**: 检索+大模型生成综合答案
- **Search Only**: 仅检索相关文档片段

#### 高级特性
- **BCE重排序**: 集成 `bce-reranker-base_v1` 模型提升检索精度
- **中文分词**: 支持专业金融术语分词和匹配
- **页码修正**: 自动修正PDF页码偏移（+2页）
- **PDF链接**: 检索结果直接链接到源PDF文档
- **并发处理**: 支持多线程并发检索和生成

#### Finance RAG Pipeline
1. **数据准备**: 使用 `scripts/mineru_pipeline_all.py` 解析金融PDF文档
2. **向量化**: 生成文档片段的稠密向量和BM25稀疏向量
3. **混合检索**: 结合向量相似度和BM25文本匹配
4. **重排序**: BCE模型对候选结果重新排序
5. **答案生成**: 本地Ollama模型生成结构化答案

---

## 5. Finance Database Pipeline

### 5.1 Document Processing with MinerU

使用先进的 MinerU 文档解析引擎：

处理所有PDF文档并生成RAG数据
python scripts/mineru_pipeline_all.py


**处理流程**:
1. **PDF解析**: MinerU提取文本、图片、表格
2. **结构化转换**: 转换为带关系的JSON格式
3. **图片描述**: 可选的多模态模型自动补全图片描述
4. **分页处理**: 按页面组织内容
5. **生成chunks**: 输出 `all_pdf_page_chunks.json`

### 5.2 RAG System Features

- **Hybrid Search**: 向量检索 + BM25文本匹配 + BCE重排序
- **Multi-threaded**: 支持并发检索，最大3个工作线程
- **Auto Page Correction**: 自动修正PDF页码偏移
- **Structured Output**: JSON格式的结构化答案输出
- **Local LLM**: 集成本地Ollama模型（qwen3:8b）

### 5.3 Environment Configuration

在 `scripts/.env` 中配置：

VLM配置（图片描述）
VLM_PROVIDER_TYPE=local VLM_LOCAL_MODEL=qwen2.5vl:3b VLM_ENABLE_IMAGE_CAPTION=true
LLM配置（答案生成）
OLLAMA_BASE_URL=http://localhost:11434 LLM_LOCAL_MODEL=qwen3:8b
Reranker配置
RERANKER_LOCAL_MODEL=maidalun1020/bce-reranker-base_v1

---

## 6. Personal Knowledge Base Features

### 6.1 Document Processing Pipeline
1. **Structure Analysis**: Extracts document hierarchy and sections
2. **Multimodal Extraction**: Identifies text, images, and tables
3. **HTML Conversion**: Converts to structured HTML preserving relationships
4. **Semantic Chunking**: Creates meaningful chunks with size limits
5. **Vector Generation**: Creates multimodal embeddings for each chunk
6. **Relationship Mapping**: Maintains connections between chunks, images, and tables

### 6.2 Advanced Search Capabilities
- **Relationship-Enhanced Retrieval**: Uses stored relationships to expand search results
- **Multimodal Query Processing**: Handles text, image, or combined queries
- **Semantic Similarity**: L2-normalized COSINE similarity for accurate matching
- **Contextual Results**: Provides related chunks for comprehensive understanding

### 6.3 Supported Document Types
- **PDF**: Full text, images, and table extraction with structure preservation
- **Word (.docx)**: Text and embedded image extraction
- **PowerPoint (.pptx)**: Slide content and image extraction
- **Excel (.xlsx)**: Worksheet data as structured tables
- **Markdown (.md)**: Formatted text with HTML conversion
- **Text (.txt)**: Plain text content

---

## 7. Configuration

Edit `cfg/config.yaml` to configure:
- Model paths and types (CLIP/SigLip)
- Database names and collection settings
- Processing parameters and chunk sizes
- Device settings (CPU/GPU)

Edit `scripts/.env` to configure:
- VLM provider and model settings
- Local LLM configuration
- API keys and base URLs
- Feature toggles

---

## 8. Notes

- Ensure Milvus is running before starting the service
- For best performance, use a machine with GPU and correct CUDA version for PyTorch
- The system automatically switches between databases based on the active tab
- Document processing may take time depending on file size and complexity
- Finance database requires `all_pdf_page_chunks.json` generated by MinerU pipeline
- To clear databases, use `python scripts/test_connect.py --delete`

---

## 9. Example Usage

### Image Search Example
![Image Search Example](https://github.com/user-attachments/assets/bdcbdd69-e728-4a57-80dc-907d50237233)

### Personal Knowledge Base Workflow
1. **Upload Documents**: Select PDF/Word/PPT files → Click "Process Upload"
2. **Search Knowledge**: Enter "artificial intelligence trends" → View related chunks
3. **Review Results**: Check similarity scores, relationships, and content previews
4. **Enhanced Results**: System automatically includes related content for comprehensive answers

### Finance Database Workflow
1. **Prepare Data**: Run `python scripts/mineru_pipeline_all.py` to process PDFs
2. **Initialize System**: Click "Initialize Finance RAG" in web UI
3. **Browse Files**: Use "Browse Source Files" to explore available documents
4. **Ask Questions**: Enter financial queries like "公司营收增长情况"
5. **Review Results**: Get structured answers with source file and page references
6. **Access PDFs**: Click PDF links to view original documents

---

## 10. CUDA Version PyTorch Installation

Install PyTorch according to your CUDA version, for example (CUDA 11.8 or 12.1):

pip install torch torchvision torchaudio --index-url https://pytorch.tuna.tsinghua.edu.cn/simple

Then install other dependencies:
pip install -r requirements.txt

---

## 11. API Reference

### Key Functions
- `personal_knowledge_search(text, img_input, topk=5)`: Search personal knowledge base
- `doc_upload(uploaded_files)`: Process and store uploaded documents
- `enhance_with_relationships(results, query_text, query_img)`: Enhance search results with relationships
- `switch_database(db_type)`: Switch between image, knowledge, and finance databases
- `finance_qa(question, search_mode, top_k)`: Financial Q&A with structured output
- `rerank_with_bce(rerank_pairs)`: BCE reranker for result re-ranking

### Database Schema
- **Image Database**: `text_image_db.text_image_vector` (m_id, embeding_img, path)
- **Knowledge Database**: `personal_knowledge_db.knowledge_chunks` (chunk_id, embedding, html_content, parent_id, relationships, text_content)
- **Finance Database**: `finance_db.finance_chunks` (chunk_id, embedding, sparse_bm25, text_content, file_name, page)

---

## 12. Todo

### Completed Features:
- [x] Implement image search (text-to-image, image-to-image, mixed)
- [x] PDF parsing upgrade to MinerU: https://github.com/opendatalab/MinerU
- [x] Adding reranker module (BCE) and OCR model to improve accuracy
- [x] Optimize database indexing and search performance
- [x] Finance database with hybrid search (vector + BM25)
- [x] Concurrent image caption processing
- [x] Auto page correction for PDF references
- [x] Web UI upgrade to FastAPI + Gradio

### Planned Features:
- [ ] Multimodality model upgrade to SigLIP2
- [ ] Adding more document types support (e.g., epub, mobi)
- [ ] Optimize web UI for better user experience
- [ ] Add user authentication and access control
- [ ] Deploy to cloud platforms for scalability
- [ ] Add logging and monitoring for system health
- [ ] Add more advanced search features (e.g., fuzzy search, filters)
- [ ] Improve document processing speed and efficiency
- [ ] Add support for more languages in document processing
- [ ] Implement feedback loop for continuous improvement
- [ ] Add more examples and documentation for users
