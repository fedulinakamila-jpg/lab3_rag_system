import os
from data_loader import load_embeddings_to_dataframe, analyze_dataset, prepare_documents_with_embeddings
from vector_store import create_simple_vector_store, load_vector_store, test_vector_store
from retrievers import create_retrievers, compare_search_results, experiment_with_mmr, compare_search_speed
from rag_system import create_llm, create_prompt_template, create_rag_chain, test_rag_system, interactive_rag_qa
from config import DATA_FILE, SUBSET_SIZE, RANDOM_SEED


def main():
    print("=" * 80)
    print("ЛАБОРАТОРНАЯ РАБОТА №3: Разработка RAG-системы (ТЕСТОВЫЙ РЕЖИМ)")
    print("=" * 80)

    # Часть 1: Загрузка и подготовка данных
    print("\n1. ЗАГРУЗКА И ПОДГОТОВКА ДАННЫХ")
    print("-" * 80)

    df = load_embeddings_to_dataframe(DATA_FILE)
    if df is None:
        print("Не удалось загрузить данные. Завершение работы.")
        return

    analyze_dataset(df)

    # Случайный выбор подмножества
    df_min = df.sample(n=SUBSET_SIZE, random_state=RANDOM_SEED, replace=False)
    print(f"\nВыбрано подмножество из {len(df_min)} статей")

    # Подготавливаем документы с эмбеддингами
    print("\nПодготовка документов...")
    documents, embeddings_dict = prepare_documents_with_embeddings(df_min, limit=SUBSET_SIZE)

    # Просмотр примера документа
    if documents:
        print("\nПример документа:")
        print(f"Содержимое: {documents[0]['page_content'][:200]}...")
        print(f"Метаданные: {documents[0]['metadata']}")

    # Часть 2: Векторное хранилище
    print("\n\n2. СОЗДАНИЕ ВЕКТОРНОГО ХРАНИЛИЩА")
    print("-" * 80)

    # Создаем или загружаем векторное хранилище
    if os.path.exists("./chroma_db"):
        print("Обнаружено существующее хранилище. Загрузка...")
        vectorstore = load_vector_store()
    else:
        print("Создание нового тестового векторного хранилища...")
        # Используем упрощенную версию для тестирования
        vectorstore = create_simple_vector_store(documents)

    # Тестирование хранилища
    test_vector_store(vectorstore, query="машинное обучение", k=2)

    # Часть 3: Ретриверы
    print("\n\n3. СОЗДАНИЕ И ТЕСТИРОВАНИЕ РЕТРИВЕРОВ")
    print("-" * 80)

    retrievers = create_retrievers(vectorstore)

    # Тестирование базового ретривера
    print("\nТестирование базового ретривера...")
    query = "глубокое обучение"
    retrieved_docs = retrievers["similarity"].invoke(query)
    print(f"Найдено документов: {len(retrieved_docs)}")
    for i, doc in enumerate(retrieved_docs[:2], 1):
        print(f"\nДокумент {i}:")
        print(doc.page_content[:150] + "...")

    # Сравнение результатов
    compare_search_results(retrievers, query="искусственный интеллект")

    # Эксперименты с MMR
    experiment_with_mmr(vectorstore, query="нейронные сети")

    # Сравнение скорости поиска
    compare_search_speed(vectorstore)

    # Часть 4: RAG-система
    print("\n\n4. РАЗРАБОТКА RAG-СИСТЕМЫ")
    print("-" * 80)

    # Создание языковой модели
    print("Инициализация языковой модели GigaChat...")
    try:
        llm = create_llm()
        print("Языковая модель успешно инициализирована")

        # Тест языковой модели
        test_response = llm.invoke("Привет! Ответь кратко: что такое машинное обучение?")
        print(f"Тест модели: {test_response.content[:100]}...\n")

        # Создание RAG системы
        prompt = create_prompt_template()
        rag_chain = create_rag_chain(retrievers["similarity"], llm, prompt)

        # Тестирование RAG системы
        test_rag_system(rag_chain)

        # Интерактивный режим
        print("\n\n5. ИНТЕРАКТИВНЫЙ РЕЖИМ")
        print("-" * 80)

        use_interactive = input("\nЗапустить интерактивный режим? (да/нет): ").strip().lower()
        if use_interactive in ['да', 'yes', 'y', 'д']:
            interactive_rag_qa(rag_chain, retrievers["similarity"])

    except Exception as e:
        print(f"Ошибка инициализации языковой модели: {e}")
        print("\nСовет: Проверьте GIGACHAT_CREDENTIALS в config.py")
        print("Продолжаем без языковой модели...")

    print("\n" + "=" * 80)
    print("Лабораторная работа №3 завершена!")
    print("=" * 80)


if __name__ == "__main__":
    main()
