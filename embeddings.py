from langchain_core.embeddings import Embeddings
from typing import List


class CustomEmbeddings(Embeddings):
    """Кастомный класс эмбеддингов для работы с готовыми эмбеддингами"""

    def __init__(self, embeddings_dict=None):
        self.embeddings_dict = embeddings_dict or {}

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Получение эмбеддингов для списка документов"""
        embeddings = []
        for text in texts:
            # Ищем эмбеддинг по тексту или используем нулевой вектор
            embedding = self.embeddings_dict.get(text, [0.0] * 1024)
            embeddings.append(embedding)
        return embeddings

    def embed_query(self, text: str) -> List[float]:
        """Получение эмбеддинга для запроса"""
        # Для запросов возвращаем нулевой вектор
        return [0.0] * 1024
