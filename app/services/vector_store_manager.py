"""向量存储管理器 - 直接基于 pymilvus 操作，避免额外连接层不一致"""

from __future__ import annotations

import uuid
from typing import Any, List

from langchain_core.documents import Document
from loguru import logger

from app.core.milvus_client import milvus_manager
from app.services.vector_embedding_service import vector_embedding_service


class VectorStoreManager:
    """向量存储管理器"""

    def _get_collection(self):
        """获取已连接的 collection，不存在时自动连接"""
        try:
            return milvus_manager.get_collection()
        except RuntimeError:
            logger.info("Milvus collection 尚未初始化，开始自动连接...")
            milvus_manager.connect()
            return milvus_manager.get_collection()

    def add_documents(self, documents: List[Document]) -> List[str]:
        """
        批量添加文档到向量存储

        Args:
            documents: 文档列表

        Returns:
            List[str]: 文档 ID 列表
        """
        if not documents:
            return []

        try:
            import time

            start_time = time.time()
            collection = self._get_collection()

            contents = [doc.page_content for doc in documents]
            embeddings = vector_embedding_service.embed_documents(contents)
            ids = [str(uuid.uuid4()) for _ in documents]
            metadatas = [doc.metadata for doc in documents]

            collection.insert([ids, embeddings, contents, metadatas])
            collection.flush()

            elapsed = time.time() - start_time
            logger.info(
                f"批量添加 {len(documents)} 个文档到 VectorStore 完成, "
                f"耗时: {elapsed:.2f}秒, 平均: {elapsed/len(documents):.2f}秒/个"
            )
            return ids
        except Exception as e:
            logger.error(f"添加文档失败: {e}")
            raise

    def delete_by_source(self, file_path: str) -> int:
        """
        删除指定文件的所有文档

        Args:
            file_path: 文件路径

        Returns:
            int: 删除的文档数量
        """
        try:
            collection = self._get_collection()
            expr = f'metadata["_source"] == "{file_path}"'
            result = collection.delete(expr)
            deleted_count = result.delete_count if hasattr(result, "delete_count") else 0
            logger.info(f"删除文件旧数据: {file_path}, 删除数量: {deleted_count}")
            return deleted_count
        except Exception as e:
            logger.warning(f"删除旧数据失败 (可能是首次索引): {e}")
            return 0

    @staticmethod
    def _extract_entity_value(entity: Any, field: str):
        """兼容不同 pymilvus entity 读取方式"""
        if entity is None:
            return None
        if hasattr(entity, "get"):
            return entity.get(field)
        return getattr(entity, field, None)

    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """
        相似度搜索

        Args:
            query: 查询文本
            k: 返回结果数量

        Returns:
            List[Document]: 相关文档列表
        """
        try:
            collection = self._get_collection()
            query_vector = vector_embedding_service.embed_query(query)

            search_result = collection.search(
                data=[query_vector],
                anns_field="vector",
                param={"metric_type": "L2", "params": {"nprobe": 10}},
                limit=k,
                output_fields=["content", "metadata"],
            )

            docs: list[Document] = []
            for hits in search_result:
                for rank, hit in enumerate(hits, 1):
                    entity = hit.entity
                    content = self._extract_entity_value(entity, "content")
                    metadata = self._extract_entity_value(entity, "metadata") or {}
                    distance = getattr(hit, "distance", None)
                    metadata["_distance"] = distance
                    metadata["_rank"] = rank
                    docs.append(
                        Document(
                            page_content=content or "",
                            metadata=metadata,
                        )
                    )

            logger.debug(f"相似度搜索完成: query='{query}', 结果数={len(docs)}")
            return docs
        except Exception as e:
            logger.error(f"相似度搜索失败: {e}")
            return []


# 全局单例
vector_store_manager = VectorStoreManager()
