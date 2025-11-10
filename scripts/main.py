import os
import sys
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
import gradio as gr
import uvicorn
from insert_search import image_search, doc_upload, personal_knowledge_search, switch_database, global_init

global_init()

# 导入金融RAG功能
sys.path.append(os.path.dirname(__file__))
from rag_from_page_chunks import SimpleRAG

# 全局变量存储RAG实例
finance_rag = None

def get_pdf_file_path(filename):
    """获取PDF文件的实际路径"""
    if not filename:
        return None
    
    # 在datas目录下查找PDF文件
    datas_dir = os.path.join(os.path.dirname(__file__), 'datas')
    
    # 递归搜索datas目录下的所有PDF文件
    for root, dirs, files in os.walk(datas_dir):
        for file in files:
            if file == filename and file.lower().endswith('.pdf'):
                return os.path.join(root, file)
    
    return None

def create_pdf_link(filename, page=None):
    """创建PDF文件链接的HTML"""
    if not filename:
        return "无文件信息"
    
    pdf_path = get_pdf_file_path(filename)
    if not pdf_path or not os.path.exists(pdf_path):
        return f"文件未找到: {filename}"
    
    # 修改：使用 /datas/ 作为Web访问路径
    web_path = f"/datas/{filename}"
    
    # 生成HTML链接
    if page:
        link_text = f"📄 {filename} (第{page}页)"
        return f'<a href="{web_path}#page={page}" target="_blank">{link_text}</a>'
    else:
        link_text = f"📄 {filename}"
        return f'<a href="{web_path}" target="_blank">{link_text}</a>'

def initialize_finance_rag():
    """初始化金融RAG系统"""
    global finance_rag
    try:
        chunk_json_path = os.path.join(os.path.dirname(__file__), 'all_pdf_page_chunks.json')
        if not os.path.exists(chunk_json_path):
            return "错误：未找到 all_pdf_page_chunks.json 文件，请先运行数据处理流程"
        
        finance_rag = SimpleRAG(chunk_json_path, db_type="finance")
        return "金融RAG系统初始化成功"
    except Exception as e:
        return f"金融RAG系统初始化失败: {str(e)}"

def finance_qa(question, search_mode="hybrid", top_k=5):
    """金融问答接口"""
    global finance_rag
    
    if not question.strip():
        return "请输入问题", "", "", "", ""
    
    if finance_rag is None:
        init_result = initialize_finance_rag()
        if "失败" in init_result or "错误" in init_result:
            return init_result, "", "", "", ""
    
    try:
        # 生成答案
        result = finance_rag.generate_answer(question, search_mode=search_mode, top_k=top_k)
        
        # 格式化检索结果
        chunks_info = []
        pdf_links = []
        
        for i, chunk in enumerate(result.get('retrieval_chunks', []), 1):
            filename = chunk['metadata']['file_name']
            raw_page = chunk['metadata']['page']
            
            # 修正页码偏移 +2
            try:
                corrected_page = str(int(raw_page) + 2)
            except (ValueError, TypeError):
                corrected_page = raw_page  # 如果不是数字，保持原值
            
            # 创建PDF链接
            pdf_link = create_pdf_link(filename, corrected_page)
            pdf_links.append(pdf_link)
            
            chunks_info.append(
                f"**检索结果 {i}:**\n"
                f"- 文件: {filename}\n"
                f"- 页码: {corrected_page}\n"
                f"- 搜索类型: {chunk.get('search_type', 'unknown')}\n"
                f"- 相似度: {chunk['score']:.4f}\n"
                f"- 内容: {chunk['content'][:200]}...\n"
            )
        
        retrieval_info = "\n".join(chunks_info)
        
        # 创建所有PDF链接的HTML
        all_pdf_links = "<br>".join(pdf_links) if pdf_links else "无PDF链接"
        
        # 修正返回的页码
        result_page = result.get('page', '')
        try:
            corrected_result_page = str(int(result_page) + 2)
        except (ValueError, TypeError):
            corrected_result_page = result_page
        
        return (
            result.get('answer', '未找到相关答案'),
            result.get('filename', ''),
            corrected_result_page,
            retrieval_info,
            all_pdf_links
        )
        
    except Exception as e:
        return f"查询失败: {str(e)}", "", "", "", ""

def finance_simple_search(question, search_mode="hybrid", top_k=3):
    """金融简单检索接口（不生成答案）"""
    global finance_rag
    
    if not question.strip():
        return "请输入查询内容", ""
    
    if finance_rag is None:
        init_result = initialize_finance_rag()
        if "失败" in init_result or "错误" in init_result:
            return init_result, ""
    
    try:
        # 只检索，不生成答案
        query_result = finance_rag.query(question, search_mode=search_mode, top_k=top_k)
        chunks = query_result.get('chunks', [])
        
        if not chunks:
            return "未找到相关内容", ""
        
        # 格式化检索结果
        results = []
        pdf_links = []
        
        for i, chunk in enumerate(chunks, 1):
            filename = chunk['metadata']['file_name']
            raw_page = chunk['metadata']['page']
            
            # 修正页码偏移 +2
            try:
                corrected_page = str(int(raw_page) + 2)
            except (ValueError, TypeError):
                corrected_page = raw_page  # 如果不是数字，保持原值
            
            # 创建PDF链接
            pdf_link = create_pdf_link(filename, corrected_page)
            pdf_links.append(pdf_link)
            
            results.append(
                f"**结果 {i}:**\n"
                f"文件: {filename}\n"
                f"页码: {corrected_page}\n"
                f"搜索类型: {chunk.get('search_type', 'unknown')}\n"
                f"相似度: {chunk['score']:.4f}\n"
                f"内容: {chunk['content'][:300]}...\n"
                f"{'-'*50}\n"
            )
        
        results_text = "\n".join(results)
        all_pdf_links = "<br>".join(pdf_links) if pdf_links else "无PDF链接"
        
        return results_text, all_pdf_links
        
    except Exception as e:
        return f"检索失败: {str(e)}", ""

def finance_simple_search(question, search_mode="hybrid", top_k=3):
    """金融简单检索接口（不生成答案）"""
    global finance_rag
    
    if not question.strip():
        return "请输入查询内容", ""
    
    if finance_rag is None:
        init_result = initialize_finance_rag()
        if "失败" in init_result or "错误" in init_result:
            return init_result, ""
    
    try:
        # 只检索，不生成答案
        query_result = finance_rag.query(question, search_mode=search_mode, top_k=top_k)
        chunks = query_result.get('chunks', [])
        
        if not chunks:
            return "未找到相关内容", ""
        
        # 格式化检索结果
        results = []
        pdf_links = []
        
        for i, chunk in enumerate(chunks, 1):
            filename = chunk['metadata']['file_name']
            page = chunk['metadata']['page']
            
            # 创建PDF链接
            pdf_link = create_pdf_link(filename, page)
            pdf_links.append(pdf_link)
            
            results.append(
                f"**结果 {i}:**\n"
                f"文件: {filename}\n"
                f"页码: {page}\n"
                f"搜索类型: {chunk.get('search_type', 'unknown')}\n"
                f"相似度: {chunk['score']:.4f}\n"
                f"内容: {chunk['content'][:300]}...\n"
                f"{'-'*50}\n"
            )
        
        results_text = "\n".join(results)
        all_pdf_links = "<br>".join(pdf_links) if pdf_links else "无PDF链接"
        
        return results_text, all_pdf_links
        
    except Exception as e:
        return f"检索失败: {str(e)}", ""

def browse_source_files():
    """浏览/datas目录下的所有源文件"""
    try:
        datas_dir = os.path.join(os.path.dirname(__file__), 'datas')
        if not os.path.exists(datas_dir):
            return "datas目录不存在"
        
        files_info = []
        total_files = 0
        
        # 递归遍历datas目录
        for root, dirs, files in os.walk(datas_dir):
            for file in files:
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, datas_dir)
                file_size = os.path.getsize(file_path)
                
                # 格式化文件大小
                if file_size < 1024:
                    size_str = f"{file_size} B"
                elif file_size < 1024 * 1024:
                    size_str = f"{file_size / 1024:.1f} KB"
                else:
                    size_str = f"{file_size / (1024 * 1024):.1f} MB"
                
                # 获取文件扩展名
                file_ext = os.path.splitext(file)[1].lower()
                
                # 创建文件链接（如果是PDF）
                if file_ext == '.pdf':
                    web_link = f"/datas/{relative_path.replace(os.sep, '/')}"
                    file_info = f"📄 **{relative_path}** ({size_str})\n   🔗 [查看PDF]({web_link})\n"
                else:
                    file_info = f"📁 **{relative_path}** ({size_str})\n"
                
                files_info.append(file_info)
                total_files += 1
        
        if not files_info:
            return "datas目录为空"
        
        # 按文件名排序
        files_info.sort()
        
        result = f"### 📂 数据源文件目录 (共 {total_files} 个文件)\n\n"
        result += "\n".join(files_info)
        
        return result
        
    except Exception as e:
        return f"浏览文件失败: {str(e)}"


def create_gradio_app():
    """创建Gradio应用"""
    app = gr.Blocks(
        theme='default',
        title="Multimodal Search System",
        css=".gradio-container, .gradio-container button {background-color: #009FCC} footer {visibility: hidden}"
    )
    
    with app:
        with gr.Tabs():
            # Tab 1: Image search
            with gr.TabItem("Image search"):
                gr.Markdown("### 🖼️ 图片搜索数据库")
                gr.Markdown("*当前使用: text_image_db*")
                
                with gr.Row():
                    with gr.Column():
                        text = gr.TextArea(
                            label="Text",
                            placeholder="Enter description...",
                            value="",
                        )
                        img_input = gr.Image(type="pil", label="Image")
                        btn = gr.Button(value="Search")
                    with gr.Column():
                        with gr.Row():
                            output_images = [gr.Image(type="pil", label=None) for _ in range(6)]
                
                # 在搜索前切换到图片数据库
                def image_search_with_db_switch(text, img_input):
                    try:
                        switch_database("image")
                        return image_search(text, img_input)
                    except Exception as e:
                        print(f"图片搜索切换数据库失败: {e}")
                        return []
                
                btn.click(image_search_with_db_switch, inputs=[text, img_input], outputs=output_images, show_progress=True)

            # Tab 2: Personal Knowledge Base
            with gr.TabItem("Personal Knowledge Base"):
                gr.Markdown("### 📚 个人知识库数据库")
                gr.Markdown("*当前使用: personal_knowledge_db*")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        # 上传文档区域
                        gr.Markdown("### 📂 文档上传")
                        file_upload = gr.File(
                            label="Upload Documents",
                            file_types=[".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".txt", ".md"],
                            file_count="multiple"
                        )
                        upload_btn = gr.Button(value="Process Upload", variant="primary")
                        upload_status = gr.Textbox(
                            label="Upload Status", 
                            placeholder="选择文件后点击Process Upload按钮开始处理",
                            max_lines=5
                        )
                        
                        # 搜索区域
                        gr.Markdown("### 🔍 知识库搜索")
                        search_text = gr.TextArea(
                            label="搜索文本",
                            placeholder="输入要搜索的内容...",
                            lines=3
                        )
                        search_image = gr.Image(
                            type="pil", 
                            label="搜索图片",
                            height=200
                        )
                        search_btn = gr.Button(value="Search Knowledge Base", variant="secondary")
                    
                    with gr.Column(scale=2):
                        # 搜索结果显示区域
                        gr.Markdown("### 📋 搜索结果")
                        search_results = gr.Textbox(
                            label="搜索结果",
                            placeholder="搜索结果将在这里显示...",
                            lines=20,
                            max_lines=30,
                            show_copy_button=True
                        )
                
                # 在上传前切换到个人知识库数据库
                def doc_upload_with_db_switch(uploaded_files):
                    try:
                        switch_database("knowledge")
                        return doc_upload(uploaded_files)
                    except Exception as e:
                        print(f"文档上传切换数据库失败: {e}")
                        return f"数据库切换失败: {e}"
                
                # 在搜索前切换到个人知识库数据库
                def knowledge_search_with_db_switch(text, img):
                    try:
                        switch_database("knowledge")
                        results = personal_knowledge_search(text, img)
                        return "\n\n".join(results)
                    except Exception as e:
                        print(f"知识库搜索切换数据库失败: {e}")
                        return f"搜索失败: {e}"
                
                # 绑定事件
                upload_btn.click(
                    doc_upload_with_db_switch, 
                    inputs=[file_upload], 
                    outputs=upload_status, 
                    show_progress=True
                )
                
                search_btn.click(
                    knowledge_search_with_db_switch,
                    inputs=[search_text, search_image],
                    outputs=search_results,
                    show_progress=True
                )

            # Tab 3: Finance Database
            with gr.TabItem("Finance Database"):
                gr.Markdown("### 💰 金融数据库问答系统")
                gr.Markdown("*当前使用: finance_db (支持混合检索)*")
                
                with gr.Row():
                    with gr.Column(scale=1):
                        # 初始化区域
                        gr.Markdown("### 🚀 系统初始化")
                        init_btn = gr.Button(value="Initialize Finance RAG", variant="primary")
                        init_status = gr.Textbox(
                            label="初始化状态",
                            placeholder="点击Initialize按钮初始化金融RAG系统",
                            lines=2
                        )
                        
                        # 新增：文件浏览区域
                        gr.Markdown("### 📂 数据源文件")
                        browse_btn = gr.Button(value="Browse Source Files", variant="secondary")

                        # 问答区域
                        gr.Markdown("### ❓ 金融问答")
                        question_input = gr.TextArea(
                            label="您的问题",
                            placeholder="请输入金融相关问题...",
                            lines=3
                        )
                        
                        with gr.Row():
                            search_mode = gr.Dropdown(
                                label="检索模式",
                                choices=["hybrid", "vector", "bm25"],
                                value="hybrid"
                            )
                            top_k = gr.Slider(
                                label="检索数量",
                                minimum=1,
                                maximum=10,
                                value=5,
                                step=1
                            )
                        
                        qa_btn = gr.Button(value="Generate Answer", variant="secondary")
                        search_only_btn = gr.Button(value="Search Only", variant="secondary")
                    
                    with gr.Column(scale=2):
                        # 答案显示区域
                        gr.Markdown("### 💡 AI 答案")
                        answer_output = gr.Textbox(
                            label="生成的答案",
                            placeholder="AI生成的答案将在这里显示...",
                            lines=6,
                            max_lines=10,
                            show_copy_button=True
                        )
                        
                        with gr.Row():
                            source_file = gr.Textbox(
                                label="来源文件",
                                placeholder="答案来源文件",
                                interactive=False
                            )
                            source_page = gr.Textbox(
                                label="来源页码",
                                placeholder="答案来源页码",
                                interactive=False
                            )
                        
                        # PDF链接显示区域
                        gr.Markdown("### 🔗 PDF文件链接")
                        pdf_links_display = gr.HTML(
                            label="PDF文件链接",
                            value="<p>PDF文件链接将在这里显示...</p>"
                        )
                        
                        # 检索结果显示区域
                        gr.Markdown("### 🔍 检索结果详情")
                        retrieval_details = gr.Textbox(
                            label="检索结果",
                            placeholder="检索的相关文档片段将在这里显示...",
                            lines=12,
                            max_lines=15,
                            show_copy_button=True
                        )

                # 新增：文件浏览结果显示区域
                with gr.Row():
                    file_browser_output = gr.Markdown(
                        label="文件浏览结果",
                        value="点击 'Browse Source Files' 按钮查看数据源文件",
                        visible=True
                    )                

                # 绑定事件
                init_btn.click(
                    initialize_finance_rag,
                    outputs=init_status,
                    show_progress=True
                )

                # 新增：绑定文件浏览按钮
                browse_btn.click(
                    browse_source_files,
                    outputs=file_browser_output,
                    show_progress=True
                )
    
                qa_btn.click(
                    finance_qa,
                    inputs=[question_input, search_mode, top_k],
                    outputs=[answer_output, source_file, source_page, retrieval_details, pdf_links_display],
                    show_progress=True
                )
                
                search_only_btn.click(
                    finance_simple_search,
                    inputs=[question_input, search_mode, top_k],
                    outputs=[retrieval_details, pdf_links_display],
                    show_progress=True
                )

        # 添加数据库状态显示
        with gr.Row():
            gr.Markdown("### 📊 数据库状态")
            db_status = gr.Textbox(
                label="当前数据库信息",
                value="系统启动时默认连接到图片搜索数据库。金融数据库支持: 混合检索(hybrid), 向量检索(vector), BM25检索(bm25)",
                interactive=False
            )
    
    return app

def main():
    """主函数 - 创建FastAPI应用并挂载Gradio"""
    # 创建FastAPI应用
    fastapi_app = FastAPI(title="Multimodal Search System")
    
    # 挂载datas目录为静态文件
    datas_dir = os.path.join(os.path.dirname(__file__), "datas")
    if os.path.exists(datas_dir):
        fastapi_app.mount("/datas", StaticFiles(directory=datas_dir), name="datas")
        print(f"[INFO] 已挂载静态文件目录: {datas_dir} -> /datas")
    else:
        print(f"[WARNING] datas目录不存在: {datas_dir}")
    
    # 创建并挂载Gradio应用
    gr.close_all()
    gradio_app = create_gradio_app()
    
    # 使用gr.mount_gradio_app挂载Gradio到FastAPI
    fastapi_app = gr.mount_gradio_app(fastapi_app, gradio_app, path="/gradio")
    
    return fastapi_app

if __name__ == '__main__':
    app = main()
    # 使用uvicorn启动FastAPI应用
    uvicorn.run(
        app, 
        host="0.0.0.0", 
        port=6006,
        log_level="info"
    )
