"""
Конфигурационные параметры для лабораторной работы №3
"""

# API ключи (если нужны новые эмбеддинги)
EMBEDDING_API_KEY = ""  # Оставьте пустым, если используете готовые эмбеддинги
EMBEDDING_BASE_URL = "https://foundation-models.api.cloud.ru/v1"
EMBEDDING_MODEL = "BAAI/bge-m3"

GIGACHAT_CREDENTIALS = "OThhZGVINTgtN2E0Mi00YmExLTgzMTctM2YwNjFmNGI0NzNK0mM2YzYzMGjILTczMGQtNDk3MC04MjRltWQwZjBkZWRkM2U5Mg="
GIGACHAT_SCOPE = "GIGACHAT_API_B2B"
GIGACHAT_MODEL = "Gigachat-2-Pro"

# Пути к данным
DATA_FILE = "arxiv_embeddings202505211515.csv"
VECTOR_DB_DIR = "./chroma_db"
COLLECTION_NAME = "arxiv_papers"

# Параметры
SUBSET_SIZE = 1000
RANDOM_SEED = 42
USE_PREEMBEDDED = True  # Использовать предвычисленные эмбеддинги
