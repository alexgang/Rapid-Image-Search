import os
from pathlib import Path
import json
from collections import defaultdict
import asyncio
from dotenv import load_dotenv
from image_utils.async_image_analysis import AsyncImageAnalysis

# 加载环境变量
load_dotenv()

def get_vlm_config():
    """
    从环境变量获取VLM配置
    """
    # 从环境变量读取配置，支持云端和本地模式切换
    provider_type = os.getenv('VLM_PROVIDER_TYPE', 'cloud')  # cloud 或 local
    
    if provider_type.lower() == 'local':
        # 本地Ollama配置
        return {
            "provider": os.getenv('VLM_LOCAL_PROVIDER', 'ollama'),
            "model": os.getenv('VLM_LOCAL_MODEL', 'qwen2.5vl:3b'),
            "api_key": os.getenv('VLM_LOCAL_API_KEY', '1234567890'),
            "base_url": os.getenv('VLM_LOCAL_BASE_URL', 'http://localhost:11434'),
            "provider_type": "local"
        }
    else:
        # 云端配置
        return {
            "provider": os.getenv('VLM_CLOUD_PROVIDER', 'guiji'),
            "model": os.getenv('VLM_CLOUD_MODEL', 'THUDM/GLM-4.1V-9B-Thinking'),
            "api_key": os.getenv('LOCAL_API_KEY'),
            "base_url": os.getenv('LOCAL_BASE_URL'),
            "provider_type": "cloud"
        }

def parse_all_pdfs(datas_dir, output_base_dir):
    """
    步骤1：解析所有PDF，输出内容到 data_base_json_content/
    """
    from mineru_parse_pdf import do_parse
    datas_dir = Path(datas_dir)
    output_base_dir = Path(output_base_dir)
    pdf_files = list(datas_dir.rglob('*.pdf'))
    if not pdf_files:
        print(f"未找到PDF文件于: {datas_dir}")
        return
    for pdf_path in pdf_files:
        file_name = pdf_path.stem
        output_dir = output_base_dir / file_name
        output_json_path = output_dir / file_name / 'auto' / f'{file_name}_content_list.json'
        if output_json_path.exists():
            print(f"已存在，跳过: {output_json_path}")
            continue
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()        
        output_dir.mkdir(parents=True, exist_ok=True)
        do_parse(
            output_dir=str(output_dir),
            pdf_file_names=[file_name],
            pdf_bytes_list=[pdf_bytes],
            p_lang_list=["ch"],
            backend="pipeline",
            f_draw_layout_bbox=False,
            f_draw_span_bbox=False,
            f_dump_md=True,
            f_dump_middle_json=False,
            f_dump_model_output=False,
            f_dump_orig_pdf=False,
            f_dump_content_list=True,
            start_page_id=0
        )
        print(f"已输出: {output_dir / 'auto' / (file_name + '_content_list.json')}")

def group_by_page(content_list):
    pages = defaultdict(list)
    for item in content_list:
        page_idx = item.get('page_idx', 0)
        pages[page_idx].append(item)
    return dict(pages)

def item_to_markdown(item, enable_image_caption=True, base_dir=None, vlm_config=None):
    """
    enable_image_caption: 是否启用多模态视觉分析（图片caption补全），默认True。
    vlm_config: VLM配置，如果为None则从环境变量加载
    """
    if vlm_config is None:
        vlm_config = get_vlm_config()
    
    # 检查是否启用图片描述功能
    enable_image_caption = os.getenv('VLM_ENABLE_IMAGE_CAPTION', 'true').lower() == 'true'
    
    if item['type'] == 'text':
        level = item.get('text_level', 0)
        text = item.get('text', '')
        if level == 1:
            return f"# {text}\n\n"
        elif level == 2:
            return f"## {text}\n\n"
        else:
            return f"{text}\n\n"
    elif item['type'] == 'image':
        captions = item.get('image_caption', [])
        caption = captions[0] if captions else ''
        img_path = item.get('img_path', '')
        abs_img_path = os.path.join(base_dir, img_path) if base_dir and img_path and not os.path.isabs(img_path) else img_path
        
        # 如果没有caption，且允许视觉分析，调用多模态API补全
        print(f"caption: {caption}")
        if enable_image_caption and abs_img_path and os.path.exists(abs_img_path):
            try:
                provider_type = vlm_config.get("provider_type", "cloud")
                print(f"开始调用{provider_type}VLM模型补全caption: {vlm_config['model']}")
                
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                
                async def get_caption():
                    async with AsyncImageAnalysis(
                        provider=vlm_config["provider"],
                        api_key=vlm_config["api_key"],
                        base_url=vlm_config["base_url"],
                        vision_model=vlm_config["model"]
                    ) as analyzer:
                        result = await analyzer.analyze_image(local_image_path=abs_img_path)
                        return result.get('description') or result.get('title') or ''

                vlm_caption = loop.run_until_complete(get_caption())
                # 把vlm_caption添加到caption后面，用逗号分隔
                if vlm_caption:
                    caption = f"{caption}, {vlm_caption}" if caption else vlm_caption
                    print(f"{provider_type}VLM模型补全caption成功: {vlm_caption}")
                    item['image_caption'] = [caption]
                loop.close()
                
            except Exception as e:
                print(f"图片解释失败: {abs_img_path}, {e}")
        
        md = f"![{caption}]({abs_img_path})\n"
        return md + "\n"
    elif item['type'] == 'table':
        captions = item.get('table_caption', [])
        caption = captions[0] if captions else ''
        table_html = item.get('table_body', '')
        img_path = item.get('img_path', '')
        md = ''
        if caption:
            md += f"**{caption}**\n"
        if img_path:
            md += f"![{caption}]({img_path})\n"
        md += f"{table_html}\n\n"
        return md
    else:
        return '\n'

def assemble_pages_to_markdown(pages, base_dir=None, vlm_config=None):
    """
    将页面内容转换为markdown，支持VLM配置
    """
    page_md = {}
    for page_idx in sorted(pages.keys()):
        md = ''
        for item in pages[page_idx]:
            md += item_to_markdown(item, enable_image_caption=True, base_dir=base_dir, vlm_config=vlm_config)
        page_md[page_idx] = md
    return page_md

def process_all_pdfs_to_page_json(input_base_dir, output_base_dir):
    """
    步骤2：将 content_list.json 转为 page_content.json
    """
    # 从环境变量加载VLM配置
    vlm_config = get_vlm_config()
    
    input_base_dir = Path(input_base_dir)
    output_base_dir = Path(output_base_dir)
    pdf_dirs = [d for d in input_base_dir.iterdir() if d.is_dir()]
    
    for pdf_dir in pdf_dirs:
        file_name = pdf_dir.name
        output_dir = output_base_dir / file_name
        output_json_path = output_dir / f'{file_name}_page_content.json'
        if output_json_path.exists():
            print(f"已存在，跳过: {output_json_path}")
            continue  # 跳过已处理
        json_path = pdf_dir / 'auto' / f'{file_name}_content_list.json'
        if not json_path.exists():
            sub_dir = pdf_dir / file_name
            json_path2 = sub_dir / 'auto' / f'{file_name}_content_list.json'
            if json_path2.exists():
                json_path = json_path2
            else:
                print(f"未找到: {json_path} 也未找到: {json_path2}")
                continue
        with open(json_path, 'r', encoding='utf-8') as f:
            content_list = json.load(f)
        pages = group_by_page(content_list)
        page_md = assemble_pages_to_markdown(pages, base_dir=json_path.parent, vlm_config=vlm_config)
        output_dir = output_base_dir / file_name
        output_dir.mkdir(parents=True, exist_ok=True)
        output_json_path = output_dir / f'{file_name}_page_content.json'
        with open(output_json_path, 'w', encoding='utf-8') as f:
            json.dump(page_md, f, ensure_ascii=False, indent=2)
        print(f"已输出: {output_json_path}")

def process_page_content_to_chunks(input_base_dir, output_json_path):
    """
    步骤3：将 page_content.json 合并为 all_pdf_page_chunks.json
    """
    input_base_dir = Path(input_base_dir)
    all_chunks = []
    for pdf_dir in input_base_dir.iterdir():
        if not pdf_dir.is_dir():
            continue
        file_name = pdf_dir.name
        page_content_path = pdf_dir / f"{file_name}_page_content.json"
        if not page_content_path.exists():
            sub_dir = pdf_dir / file_name
            page_content_path2 = sub_dir / f"{file_name}_page_content.json"
            if page_content_path2.exists():
                page_content_path = page_content_path2
            else:
                print(f"未找到: {page_content_path} 也未找到: {page_content_path2}")
                continue
        with open(page_content_path, 'r', encoding='utf-8') as f:
            page_dict = json.load(f)
        for page_idx, content in page_dict.items():
            chunk = {
                "id": f"{file_name}_page_{page_idx}",
                "content": content,
                "metadata": {
                    "page": page_idx,
                    "file_name": file_name + ".pdf"
                }
            }
            all_chunks.append(chunk)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(all_chunks, f, ensure_ascii=False, indent=2)
    print(f"已输出: {output_json_path}")

def main():
    base_dir = Path(__file__).parent
    datas_dir = base_dir / 'datas'
    content_dir = base_dir / 'data_base_json_content'
    page_dir = base_dir / 'data_base_json_page_content'
    chunk_json_path = base_dir / 'all_pdf_page_chunks.json'
    
    # 从环境变量加载并显示VLM配置
    vlm_config = get_vlm_config()
    provider_type = vlm_config.get("provider_type", "cloud")
    enable_caption = os.getenv('VLM_ENABLE_IMAGE_CAPTION', 'true').lower() == 'true'
    print(f"当前VLM配置: {provider_type}模式，模型: {vlm_config['model']}")
    print(f"图片描述功能: {'启用' if enable_caption else '禁用'}")
    
    # 步骤1：PDF → content_list.json
    parse_all_pdfs(datas_dir, content_dir)
    # 步骤2：content_list.json → page_content.json
    process_all_pdfs_to_page_json(content_dir, page_dir)
    # 步骤3：page_content.json → all_pdf_page_chunks.json
    process_page_content_to_chunks(page_dir, chunk_json_path)
    print("全部处理完成！")

if __name__ == '__main__':
    main()
