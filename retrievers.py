import time
from typing import Dict, Any


def create_retrievers(vectorstore):
    """Создает различные типы ретриверов"""

    # Базовый ретривер
    retriever_similarity = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 5}
    )

    # MMR ретривер
    retriever_mmr = vectorstore.as_retriever(
        search_type="mmr",
        search_kwargs={
            "k": 5,
            "fetch_k": 20,
            "lambda_mult": 0.5
        }
    )

    # Ретривер с порогом схожести
    retriever_threshold = vectorstore.as_retriever(
        search_type="similarity_score_threshold",
        search_kwargs={
            "score_threshold": 0.7,
            "k": 10
        }
    )

    return {
        "similarity": retriever_similarity,
        "mmr": retriever_mmr,
        "threshold": retriever_threshold
    }


def compare_search_results(retrievers, query="обработка естественного языка"):
    """Сравнивает результаты разных типов поиска"""
    print("\nСравнение результатов поиска:")

    docs_similarity = retrievers["similarity"].invoke(query)
    docs_mmr = retrievers["mmr"].invoke(query)

    print("\n=== Similarity Search ===")
    for i, doc in enumerate(docs_similarity[:3], 1):
        print(f"{i}. {doc.page_content[:100]}...")

    print("\n=== MMR Search ===")
    for i, doc in enumerate(docs_mmr[:3], 1):
        print(f"{i}. {doc.page_content[:100]}...")

    print("\n" + "-" * 80)


def experiment_with_mmr(vectorstore, query="искусственный интеллект"):
    """Эксперименты с параметром lambda_mult в MMR"""
    print("Эксперименты с параметром lambda_mult в MMR:")

    lambda_values = [0.0, 0.3, 0.5, 0.7, 1.0]

    for lambda_val in lambda_values:
        print(f"\nlambda_mult = {lambda_val}:")

        retriever_mmr_test = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": 3,
                "fetch_k": 10,
                "lambda_mult": lambda_val
            }
        )

        docs_mmr_test = retriever_mmr_test.invoke(query)
        print(f"  Найдено документов: {len(docs_mmr_test)}")

        # Анализ разнообразия категорий
        categories = []
        for i, doc in enumerate(docs_mmr_test, 1):
            category = doc.metadata.get('main_category', 'Неизвестно')
            categories.append(category)
            print(f"  {i}. Категория: {category} - {doc.page_content[:100]}...")

        unique_cats = set(categories)
        diversity_ratio = len(unique_cats) / len(categories) if categories else 0
        print(f"  Уникальных категорий: {len(unique_cats)} из {len(categories)}")
        print(f"  Коэффициент разнообразия: {diversity_ratio:.2f}")


def search_time(retriever, query, iterations=3):
    """Измеряет среднее время поиска"""
    times = []

    for _ in range(iterations):
        start_time = time.time()
        results = retriever.invoke(query)
        end_time = time.time()
        times.append(end_time - start_time)

    avg_time = sum(times) / len(times)
    return avg_time, len(results)


def compare_search_speed(vectorstore):
    """Сравнение времени работы разных типов поиска"""
    print("\nСравнение времени работы разных типов поиска:")

    # Создание разных ретриверов для сравнения
    retrievers_dict = {
        "similarity (k=3)": vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 3}
        ),
        "similarity (k=10)": vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 10}
        ),
        "mmr (lambda=0.0)": vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 20, "lambda_mult": 0.0}
        ),
        "mmr (lambda=0.5)": vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 20, "lambda_mult": 0.5}
        ),
        "mmr (lambda=1.0)": vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 3, "fetch_k": 20, "lambda_mult": 1.0}
        ),
    }

    # Тестовые запросы
    test_queries = ["глубокое обучение", "агенты", "компьютерное зрение"]

    for query in test_queries:
        print("-" * 80)
        print(f"\nЗапрос: '{query}'")

        results_table = []

        for retriever_name, retriever in retrievers_dict.items():
            avg_time, docs_count = search_time(retriever, query, iterations=2)
            results_table.append({
                'name': retriever_name,
                'time': avg_time,
                'docs': docs_count
            })

        # Сортировка по времени
        results_table.sort(key=lambda x: x['time'])

        # Таблица результатов
        print(f"{'Тип поиска':<30} {'Время (сек)':<15} {'Документов':<10}")
        print("-" * 55)
        for result in results_table:
            print(f"{result['name']:<30} {result['time']:<15.4f} {result['docs']:<10}")

        # Анализ
        fastest = results_table[0]
        slowest = results_table[-1]
        speedup = slowest['time'] / fastest['time'] if fastest['time'] > 0 else 0

        print(f"\n  Самый быстрый: {fastest['name']} ({fastest['time']:.4f} сек)")
        print(f"  Самый медленный: {slowest['name']} ({slowest['time']:.4f} сек)")
        print(f"  Разница: {speedup:.1f}x")
