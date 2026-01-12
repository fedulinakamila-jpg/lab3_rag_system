from langchain_community.embeddings import FakeEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from config import VECTOR_DB_DIR, COLLECTION_NAME


def create_simple_vector_store(documents, persist_directory=VECTOR_DB_DIR):
    """Создает простое векторное хранилище без API вызовов"""

    print("Создание тестового векторного хранилища с FakeEmbeddings...")

    # Создаем fake эмбеддинги (для тестирования)
    fake_embeddings = FakeEmbeddings(size=1024)

    # Преобразуем документы в формат LangChain
    langchain_docs = []

    for doc in documents:
        langchain_docs.append(Document(
            page_content=doc['page_content'],
            metadata=doc['metadata']
        ))

    # Создаем хранилище
    vectorstore = Chroma.from_documents(
        documents=langchain_docs,
        embedding=fake_embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=persist_directory
    )

    print("Тестовое векторное хранилище создано!")
    return vectorstore


def load_vector_store(embeddings=None, persist_directory=VECTOR_DB_DIR):
    """Загружает существующее векторное хранилище"""
    if embeddings is None:
        from embeddings import CustomEmbeddings
        embeddings = CustomEmbeddings()

    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=COLLECTION_NAME
    )
    print("Векторное хранилище загружено!")
    return vectorstore


def test_vector_store(vectorstore, query="машинное обучение", k=3):
    """Тестирует работу векторного хранилища"""
    print(f"\nРезультаты поиска по запросу '{query}':")
    results = vectorstore.similarity_search(query, k=k)

    for i, doc in enumerate(results, 1):
        print(f"\n{i}. {doc.page_content[:200]}...")
        print(f"   Метаданные: {doc.metadata}")

    return results
