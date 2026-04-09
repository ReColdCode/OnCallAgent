"""知识检索工具 - 从向量数据库中检索相关信息"""

from typing import List, Tuple

from langchain_core.documents import Document
from langchain_core.tools import tool
from loguru import logger

from app.config import config
from app.services.vector_store_manager import vector_store_manager


@tool(response_format="content_and_artifact")
def retrieve_knowledge(query: str) -> Tuple[str, List[Document]]:
    """从知识库中检索相关信息来回答问题
    
    当用户的问题涉及专业知识、文档内容或需要参考资料时，使用此工具。
    
    Args:
        query: 用户的问题或查询
        
    Returns:
        Tuple[str, List[Document]]: (格式化的上下文文本, 原始文档列表)
    """
    try:
        logger.info(f"知识检索工具被调用: query='{query}'")
        
        # 直接执行相似度检索，避免额外的 VectorStore 包装层
        raw_docs = vector_store_manager.similarity_search(query, k=config.rag_top_k)

        if not raw_docs:
            logger.warning("未检索到相关文档")
            return "没有找到相关信息。", []

        # 打印原始召回结果摘要，便于判断是召回不准还是模型没用好
        for doc in raw_docs:
            metadata = doc.metadata
            distance = metadata.get("_distance")
            source = metadata.get("_file_name", metadata.get("_source", "未知来源"))
            title = " > ".join(
                [metadata[key] for key in ["h1", "h2", "h3"] if metadata.get(key)]
            ) or "无标题"
            preview = doc.page_content.replace("\n", " ")[:120]
            logger.info(
                "知识检索候选: "
                f"distance={distance}, source={source}, title={title}, preview={preview}"
            )

        threshold = config.rag_similarity_threshold
        docs = [
            doc for doc in raw_docs
            if doc.metadata.get("_distance") is not None and doc.metadata["_distance"] <= threshold
        ]

        if not docs:
            logger.warning(
                f"检索到 {len(raw_docs)} 个候选文档，但都低于相关性阈值要求: "
                f"threshold={threshold}"
            )
            return (
                f"检索到了候选资料，但相关性不足（当前阈值: {threshold}），因此未采用这些结果作答。",
                [],
            )
        
        # 格式化文档为上下文
        context = format_docs(docs)
        
        logger.info(
            f"检索到 {len(raw_docs)} 个候选文档，"
            f"通过阈值过滤后保留 {len(docs)} 个相关文档"
        )
        return context, docs
        
    except Exception as e:
        logger.error(f"知识检索工具调用失败: {e}")
        return f"检索知识时发生错误: {str(e)}", []


def format_docs(docs: List[Document]) -> str:
    """
    格式化文档列表为上下文文本
    
    Args:
        docs: 文档列表
        
    Returns:
        str: 格式化的上下文文本
    """
    formatted_parts = []
    
    for i, doc in enumerate(docs, 1):
        # 提取元数据
        metadata = doc.metadata
        source = metadata.get("_file_name", "未知来源")
        
        # 提取标题信息 (如果有)
        headers = []
        for key in ["h1", "h2", "h3"]:
            if key in metadata and metadata[key]:
                headers.append(metadata[key])
        
        header_str = " > ".join(headers) if headers else ""
        
        # 构建格式化文本
        formatted = f"【参考资料 {i}】"
        distance = metadata.get("_distance")
        if distance is not None:
            formatted += f"\n相关性距离: {distance:.4f}"
        if header_str:
            formatted += f"\n标题: {header_str}"
        formatted += f"\n来源: {source}"
        formatted += f"\n内容:\n{doc.page_content}\n"
        
        formatted_parts.append(formatted)
    
    return "\n".join(formatted_parts)
