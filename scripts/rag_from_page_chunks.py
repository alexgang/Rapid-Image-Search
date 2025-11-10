import json
import os
import hashlib
from typing import List, Dict, Any
from tqdm import tqdm
import sys
sys.path.append(os.path.dirname(__file__))
# Import the embeding_text function from insert_search.py
from insert_search import embeding_text, l2_normalize, switch_database, get_current_collection, rerank_with_bce

from dotenv import load_dotenv
import requests  # 替换 OpenAI 为 requests
# 统一加载项目根目录的.env
load_dotenv()

class PageChunkLoader:
    def __init__(self, json_path: str):
        self.json_path = json_path
    def load_chunks(self) -> List[Dict[str, Any]]:
        with open(self.json_path, 'r', encoding='utf-8') as f:
            return json.load(f)

class EmbeddingModel:
    def __init__(self, batch_size: int = 64):
        self.batch_size = batch_size
        # No need for API configuration since we're using local models

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """使用 insert_search.py 中的 embeding_text 函数生成文本嵌入"""
        embeddings = []
        for text in tqdm(texts, desc="生成文本嵌入"):
            try:
                # 使用 insert_search.py 中的 embeding_text 函数
                _, text_embedding = embeding_text(text)
                # 应用 L2 归一化
                normalized_embedding = l2_normalize(text_embedding)
                embeddings.append(normalized_embedding.tolist())
            except Exception as e:
                print(f"处理文本嵌入时出错: {e}")
                # 如果出错，使用零向量作为备用
                embeddings.append([0.0] * 768)  # 假设嵌入维度为768
        return embeddings

    def embed_text(self, text: str) -> List[float]:
        """生成单个文本的嵌入"""
        return self.embed_texts([text])[0]

class MilvusVectorStore:
    """使用 Milvus 作为向量存储的类"""
    def __init__(self, db_type="finance", enable_bm25=True, ollama_client=None):
        self.db_type = db_type
        self.collection = None
        self.enable_bm25 = enable_bm25
        self.ollama_client = ollama_client  # 新增
        self._init_milvus()
    
    def _init_milvus(self):
        """初始化 Milvus 连接和集合"""
        try:
            # 切换到指定的数据库
            switch_database(self.db_type)
            self.collection = get_current_collection()
            print(f"[INFO] 成功连接到 {self.db_type} 数据库，BM25支持: {'启用' if self.enable_bm25 else '禁用'}")
        except Exception as e:
            print(f"[ERROR] 初始化 Milvus 失败: {e}")
            raise
    
    def add_chunks(self, chunks: List[Dict[str, Any]], embeddings: List[List[float]]):
        """将chunks和对应的embeddings添加到Milvus数据库"""
        if not chunks or not embeddings:
            print("[WARNING] 没有数据要添加")
            return
        
        if len(chunks) != len(embeddings):
            raise ValueError(f"chunks数量({len(chunks)})与embeddings数量({len(embeddings)})不匹配")
        
        try:
            # 准备插入数据
            chunk_ids = []
            embedding_data = []
            text_contents = []
            file_names = []
            pages = []
            MAX_LEN = 32768

            def safe_truncate(t):
                if not isinstance(t, str):
                    t = str(t) if t is not None else ""
                return t[:MAX_LEN]

            for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
                chunk_id = f"finance_chunk_{hash(str(chunk))% (2**31)}"  # 生成唯一ID
                chunk_ids.append(chunk_id)
                embedding_data.append(embedding)
                text_contents.append(safe_truncate(chunk.get('content', '')))
                file_names.append(chunk.get('metadata', {}).get('file_name', ''))
                pages.append(str(chunk.get('metadata', {}).get('page', '')))

            # 数据验证
            print(f"chunk_ids: {len(chunk_ids)}, embedding_data: {len(embedding_data)}, text_contents: {len(text_contents)}, file_names: {len(file_names)}, pages: {len(pages)}")
            assert len(chunk_ids) == len(embedding_data) == len(text_contents) == len(file_names) == len(pages), "所有字段长度必须一致且非0"
            assert len(chunk_ids) > 0, "插入数据不能为空"
            
            # 修复：插入5个字段（包含sparse_bm25字段，由Function自动生成）
            data = [chunk_ids, embedding_data, text_contents, file_names, pages]     
            
            mr = self.collection.insert(data)
            print(f"[INFO] 成功插入 {len(chunks)} 个chunks到 {self.db_type} 数据库")
            
            # 刷新数据确保持久化
            self.collection.flush()
            
        except Exception as e:
            print(f"[ERROR] 插入数据失败: {e}")
            raise
    
    def search(self, query_embedding: List[float] = None, query_text: str = "", 
               top_k: int = 3, search_mode: str = "vector") -> List[Dict[str, Any]]:
        """
        在Milvus中搜索相似向量
        Args:
            query_embedding: 查询向量（用于稠密向量搜索）
            query_text: 查询文本（用于BM25搜索）
            top_k: 返回结果数量
            search_mode: 搜索模式 "vector", "bm25", "hybrid"
        """
        try:
            if search_mode == "bm25" and self.enable_bm25:
                return self._bm25_search(query_text, top_k)
            elif search_mode == "hybrid" and self.enable_bm25:
                return self._hybrid_search(query_embedding, query_text, top_k)
            else:
                return self._vector_search(query_embedding, top_k)
                
        except Exception as e:
            print(f"[ERROR] 搜索失败: {e}")
            return []
    
    def _vector_search(self, query_embedding: List[float], top_k: int) -> List[Dict[str, Any]]:
        """稠密向量搜索"""
        if query_embedding is None:
            return []
            
        # 归一化查询向量
        query_embedding = l2_normalize(query_embedding).tolist()
        
        # 搜索参数
        search_params = {"metric_type": "COSINE", "params": {"nprobe": 10}}
        
        # 执行搜索
        results = self.collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=None,
            output_fields=["chunk_id", "text_content", "file_name", "page"],
            timeout=None,
            round_decimal=-1
        )
        
        return self._format_results(results, "vector")
    
    def _bm25_search(self, query_text: str, top_k: int) -> List[Dict[str, Any]]:
        """使用Milvus内置BM25搜索"""
        if not query_text.strip():
            return []
        
        
        # BM25搜索参数
        search_params = {
            "metric_type": "BM25",
            "params": {'drop_ratio_search': 0.2}  # BM25参数
        }
        
        # 执行稀疏向量搜索
        results = self.collection.search(
            data=[query_text],
            anns_field="sparse_bm25",
            param=search_params,
            limit=top_k,
            expr=None,
            output_fields=["chunk_id", "text_content", "file_name", "page"],
            timeout=None,
            round_decimal=-1
        )
        
        return self._format_results(results, "bm25")
    
    
    def _hybrid_search(self, query_embedding: List[float], query_text: str, top_k: int) -> List[Dict[str, Any]]:
        """混合搜索：使用BCE reranker模型重新排序结果"""
        if query_embedding is None or not query_text.strip():
            # 回退到单一模式搜索
            if query_embedding is not None:
                return self._vector_search(query_embedding, top_k)
            elif query_text.strip():
                return self._bm25_search(query_text, top_k)
            else:
                return []
    
        try:
            # 准备混合搜索请求
            query_embedding = l2_normalize(query_embedding).tolist()
        
            # 分别执行稠密和稀疏搜索，获取更多候选结果用于重排
            candidate_num = top_k * 3  # 获取3倍的候选结果用于重排
        
            dense_results = self._vector_search(query_embedding, candidate_num)
            sparse_results = self._bm25_search(query_text, candidate_num)
        
            print(f"[DEBUG] dense_search 结果数量: {len(dense_results)}")
            for r in dense_results[:5]:
                print(r.get('id'), r.get('content')[:50])
            print(f"[DEBUG] sparse_search 结果数量: {len(sparse_results)}")
            for r in sparse_results[:5]:
                print(r.get('id'), r.get('content')[:50])
        
            # 合并去重候选结果
            candidates = self._merge_candidates(dense_results, sparse_results)
            for r in candidates[:5]:
                print(r.get('id'), r.get('content')[:50])

            if not candidates:
                return []
        
            print(f"[DEBUG] 合并后候选结果数量: {len(candidates)}")
        
            # 使用 bce-reranker-base_v1模型重新排序
            reranked_results = self._rerank_with_bce(query_text, candidates)
        
            # 格式化结果确保格式一致，并返回top_k结果
            formatted_results = self._format_hybrid_results_consistent(reranked_results[:top_k])
        
            return formatted_results
        
        except Exception as e:
            print(f"[ERROR] 混合搜索失败: {e}")
            # 回退到向量搜索
            return self._vector_search(query_embedding, top_k)

    def _merge_candidates(self, dense_results: List[Dict], sparse_results: List[Dict]) -> List[Dict]:
        """合并并去重候选结果"""
        candidates_dict = {}
    
        # 添加稠密搜索结果
        for result in dense_results:
            content = result.get('content', '')
            chunk_id = result.get('id', '')
            key = f"{chunk_id}_{content[:50]}"  # 使用chunk_id和内容前50字符作为唯一标识
            if key not in candidates_dict:
                result['source_search'] = 'dense'
                candidates_dict[key] = result
    
        # 添加稀疏搜索结果
        for result in sparse_results:
            content = result.get('content', '')
            chunk_id = result.get('id', '')
            key = f"{chunk_id}_{content[:50]}"
            if key not in candidates_dict:
                result['source_search'] = 'sparse'
                candidates_dict[key] = result
            else:
                # 如果已存在，标记为混合来源
                candidates_dict[key]['source_search'] = 'hybrid'
    
        return list(candidates_dict.values())

    def _rerank_with_bce(self, query: str, candidates: List[Dict]) -> List[Dict]:
        """使用BCE reranker模型对候选结果重新排序"""
        if not candidates:
            return []
    
        try:
            # 准备重排序请求
            rerank_pairs = []
            for candidate in candidates:
                content = candidate.get('content', '')
                rerank_pairs.append([query, content])
        
            # 调用BCE reranker进行重排序
            scores = rerank_with_bce(rerank_pairs)
        
            if not scores or len(scores) != len(candidates):
                print("[WARNING] bce 重排序失败，使用原始分数")
                return candidates
        
            # 添加重排序分数
            for i, candidate in enumerate(candidates):
                candidate['rerank_score'] = scores[i]
                candidate['search_type'] = 'hybrid_bce'
        
            # 按重排序分数降序排列
            reranked_results = sorted(candidates, key=lambda x: x.get('rerank_score', 0), reverse=True)
        
            print(f"[DEBUG] Reranker 重排序完成，结果数量: {len(reranked_results)}")
            for i, result in enumerate(reranked_results[:5]):  # 显示前5个结果的分数
                print(f"  Rank {i+1}: score={result.get('rerank_score', 0):.4f}, "
                      f"source={result.get('source_search', '')}, "
                      f"content={result.get('content', '')[:50]}...")
        
            return reranked_results
        
        except Exception as e:
            print(f"[ERROR] BCE重排序失败: {e}")
            return candidates


        

    def _fallback_scoring(self, sentence_pairs: List[List[str]]) -> List[float]:
        """备用评分方法：基于文本相似度的简单评分"""
        scores = []
        for query, doc in sentence_pairs:
            # 简单的词汇重叠评分
            query_words = set(query.lower().split())
            doc_words = set(doc.lower().split())
        
            if not query_words:
                scores.append(0.0)
                continue
            
            intersection = query_words.intersection(doc_words)
            score = len(intersection) / len(query_words)
            scores.append(min(1.0, max(0.0, score)))
    
        return scores

    
    
    
    def _format_results(self, milvus_results, search_type: str) -> List[Dict[str, Any]]:
        """格式化Milvus搜索结果"""
        search_results = []
        if milvus_results and len(milvus_results[0]) > 0:
            for hit in milvus_results[0]:
                chunk_data = {
                    'id': hit.entity.get("chunk_id", ""),
                    'content': hit.entity.get("text_content", ""),
                    'metadata': {
                        'file_name': hit.entity.get("file_name", ""),
                        'page': hit.entity.get("page", "")
                    },
                    'score': 1 - hit.distance if hasattr(hit, 'distance') else hit.score,
                    'search_type': search_type
                }
                search_results.append(chunk_data)
        
        return search_results
    
    def _format_hybrid_results_consistent(self, results: List[Dict]) -> List[Dict[str, Any]]:
        """格式化混合搜索结果，确保与其他搜索方法的格式一致"""
        formatted_results = []
    
        for result in results:
            # 确保结果格式与 _format_results 方法产生的格式一致
            formatted_result = {
                'id': result.get('id', ''),
                'content': result.get('content', ''),
                'metadata': result.get('metadata', {}),
                'score': result.get('rerank_score', result.get('score', 0.0)),  # 优先使用重排序分数
                'search_type': 'hybrid_bce'
            }
            formatted_results.append(formatted_result)
    
        return formatted_results

# 为了兼容性，保留SimpleVectorStore作为别名
SimpleVectorStore = MilvusVectorStore

class OllamaClient:
    """Ollama本地大模型客户端"""
    def __init__(self, base_url: str = "http://localhost:11434", model_name: str = "qwen3:4b"):
        self.base_url = base_url.rstrip('/')
        self.model_name = model_name
        
    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.2, max_tokens: int = 1024) -> str:
        """
        调用Ollama生成回答
        Args:
            messages: 消息列表，格式为 [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]
            temperature: 生成温度
            max_tokens: 最大token数
        Returns:
            生成的回答文本
        """
        try:
            # 合并所有消息为单个prompt
            prompt = ""
            for message in messages:
                role = message.get("role", "")
                content = message.get("content", "")
                if role == "system":
                    prompt += f"System: {content}\n\n"
                elif role == "user":
                    prompt += f"User: {content}\n\n"
            
            prompt += "Assistant: "
            
            # Ollama API 请求格式
            payload = {
                "model": self.model_name,
                "prompt": prompt,
                "think": False,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens,
                }
            }
            
            # 发送请求到Ollama
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                headers={"Content-Type": "application/json"},
                timeout=600
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get("response", "").strip()
                
            else:
                print(f"[ERROR] Ollama API 请求失败: {response.status_code} - {response.text}")
                return ""
                
        except requests.exceptions.RequestException as e:
            print(f"[ERROR] 连接Ollama失败: {e}")
            return ""
        except Exception as e:
            print(f"[ERROR] Ollama调用异常: {e}")
            return ""



class SimpleRAG:
    def __init__(self, chunk_json_path: str, model_path: str = None, batch_size: int = 32, db_type: str = "finance"):
        self.loader = PageChunkLoader(chunk_json_path)
        self.embedding_model = EmbeddingModel(batch_size=batch_size)
        
        
        # 初始化Ollama客户端
        ollama_base_url = os.getenv('OLLAMA_BASE_URL', 'http://localhost:11434')
        ollama_model = os.getenv('LLM_LOCAL_MODEL', 'qwen3:4b')
        self.ollama_client = OllamaClient(base_url=ollama_base_url, model_name=ollama_model)
        self.vector_store = MilvusVectorStore(db_type=db_type, ollama_client=self.ollama_client)  # 使用新的Milvus向量存储
        
    def setup(self):
        # 判断Milvus数据库是否已经有数据
        try:
            collection = self.vector_store.collection
            if collection is not None:
                count = collection.num_entities
                if count > 0:
                    print(f"[INFO] 向量数据库已存在 {count} 条数据，无需重复添加。")
                    return
        except Exception as e:
            print(f"[WARNING] 检查Milvus数据量失败: {e}")

        print("加载所有页chunk...")
        chunks = self.loader.load_chunks()
        print(f"共加载 {len(chunks)} 个chunk")
        print("生成嵌入...")
        embeddings = self.embedding_model.embed_texts([c['content'] for c in chunks])
        print("存储向量到Milvus...")
        self.vector_store.add_chunks(chunks, embeddings)
        print("RAG向量库构建完成！")
        
    def query(self, question: str, top_k: int = 3, search_mode: str = "hybrid") -> Dict[str, Any]:
        q_emb = self.embedding_model.embed_text(question)
        results = self.vector_store.search(q_emb, question, top_k, search_mode)
        return {
            "question": question,
            "chunks": results
        }

    def generate_answer(self, question: str, top_k: int = 3, search_mode: str = "hybrid") -> Dict[str, Any]:
        """
        检索+大模型生成式回答，返回结构化结果（使用Ollama）
        """
        q_emb = self.embedding_model.embed_text(question)
        chunks = self.vector_store.search(q_emb, question, top_k, search_mode)
        
        # 拼接检索内容，带上元数据
        context = "\n".join([
            f"[文件名]{c['metadata']['file_name']} [页码]{c['metadata']['page']}\n{c['content']}" for c in chunks
        ])
        
        # 明确要求输出JSON格式 answer/page/filename
        prompt = (
            f"你是一名专业的金融分析助手，请根据以下检索到的内容回答用户问题。\n"
            f"请严格按照如下JSON格式输出：\n"
            f'{{"answer": "你的简洁回答", "filename": "来源文件名", "page": "来源页码"}}\n'
            f"检索内容：\n{context}\n\n问题：{question}\n"
            f"请确保输出内容为合法JSON字符串，不要输出多余内容。"
        )
        
        # 使用Ollama替代OpenAI
        messages = [
            {"role": "system", "content": "你是一名专业的金融分析助手。"},
            {"role": "user", "content": prompt}
        ]
        
        raw = self.ollama_client.generate(messages, temperature=0.2, max_tokens=1024)
        
        # 解析响应
        import json as pyjson
        sys.path.append(os.path.dirname(__file__))
        try:
            from extract_json_array import extract_json_array
        except ImportError:
            def extract_json_array(text, mode='objects'):
                """简单的JSON提取函数，作为备用"""
                import re
                json_pattern = r'\{[^{}]*\}'
                matches = re.findall(json_pattern, text)
                if matches:
                    return f'[{matches[0]}]'
                return None
        
        # 用 extract_json_array 提取 JSON 对象
        json_str = extract_json_array(raw, mode='objects')
        if json_str:
            try:
                arr = pyjson.loads(json_str)
                # 只取第一个对象
                if isinstance(arr, list) and arr:
                    j = arr[0]
                    answer = j.get('answer', '')
                    filename = j.get('filename', '')
                    page = j.get('page', '')
                else:
                    answer = raw
                    filename = chunks[0]['metadata']['file_name'] if chunks else ''
                    page = chunks[0]['metadata']['page'] if chunks else ''
            except Exception as e:
                print(f"[WARNING] JSON解析失败: {e}")
                answer = raw
                filename = chunks[0]['metadata']['file_name'] if chunks else ''
                page = chunks[0]['metadata']['page'] if chunks else ''
        else:
            answer = raw
            filename = chunks[0]['metadata']['file_name'] if chunks else ''
            page = chunks[0]['metadata']['page'] if chunks else ''
            
        # 结构化输出
        return {
            "question": question,
            "answer": answer,
            "filename": filename,
            "page": page,
            "retrieval_chunks": chunks
        }

if __name__ == '__main__':

    # 路径可根据实际情况调整
    chunk_json_path = os.path.join(os.path.dirname(__file__), 'all_pdf_page_chunks.json')
    rag = SimpleRAG(chunk_json_path, db_type="finance")  # 指定使用finance数据库
    rag.setup()

    # 控制测试时读取的题目数量，默认只随机抽取10个，实际跑全部时设为None
    TEST_SAMPLE_NUM = 1  # 设置为None则全部跑
    FILL_UNANSWERED = True  # 未回答的也输出默认内容

    # 批量评测脚本：读取测试集，检索+大模型生成，输出结构化结果
    test_path = os.path.join(os.path.dirname(__file__), 'datas/多模态RAG图文问答挑战赛测试集.json')
    if os.path.exists(test_path):
        with open(test_path, 'r', encoding='utf-8') as f:
            test_data = json.load(f)
        import concurrent.futures
        import random

        # 记录所有原始索引
        all_indices = list(range(len(test_data)))
        # 随机抽取部分题目用于测试
        selected_indices = all_indices
        if TEST_SAMPLE_NUM is not None and TEST_SAMPLE_NUM > 0:
            if len(test_data) > TEST_SAMPLE_NUM:
                selected_indices = sorted(random.sample(all_indices, TEST_SAMPLE_NUM))

        def process_one(idx):
            item = test_data[idx]
            question = item['question']
            tqdm.write(f"[{selected_indices.index(idx)+1}/{len(selected_indices)}] 正在处理: {question[:50]}...")
            result = rag.generate_answer(question, top_k=5, search_mode="hybrid")
            return idx, result

        results = []
        if selected_indices:
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as executor:
                results = list(tqdm(executor.map(process_one, selected_indices), total=len(selected_indices), desc='并发批量生成'))

        # 先输出一份未过滤的原始结果（含 idx）
        import json
        raw_out_path = os.path.join(os.path.dirname(__file__), 'rag_top1_pred_raw.json')
        with open(raw_out_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f'已输出原始未过滤结果到: {raw_out_path}')

        # 只保留结果部分，并去除 retrieval_chunks 字段
        idx2result = {idx: {k: v for k, v in r.items() if k != 'retrieval_chunks'} for idx, r in results}
        filtered_results = []
        for idx, item in enumerate(test_data):
            if idx in idx2result:
                filtered_results.append(idx2result[idx])
            elif FILL_UNANSWERED:
                # 未被回答的，补默认内容
                filtered_results.append({
                    "question": item.get("question", ""),
                    "answer": "",
                    "filename": "",
                    "page": "",
                })
        # 输出结构化结果到json
        out_path = os.path.join(os.path.dirname(__file__), 'rag_top1_pred.json')
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(filtered_results, f, ensure_ascii=False, indent=2)
        print(f'已输出结构化检索+大模型生成结果到: {out_path}')

