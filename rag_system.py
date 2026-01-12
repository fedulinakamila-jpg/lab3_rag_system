from langchain_gigachat.chat_models import GigaChat
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from typing import List
from langchain_core.documents import Document
from config import GIGACHAT_CREDENTIALS, GIGACHAT_SCOPE, GIGACHAT_MODEL


def create_llm():
    """Создает языковую модель GigaChat"""
    llm = GigaChat(
        credentials=GIGACHAT_CREDENTIALS,
        scope=GIGACHAT_SCOPE,
        model=GIGACHAT_MODEL,
        verify_ssl_certs=False,
        timeout=30
    )
    return llm


def create_prompt_template():
    """Создает шаблон промпта для RAG"""
    prompt_template = """Ты -- научный ассистент, специализирующийся на анализе научных статей.
Твоя задача -- отвечать на вопросы пользователя, основываясь ТОЛЬКО на предоставленном контексте из научных статей ArXiv.

Правила:
1. Используй только информацию из контекста ниже
2. Если в контексте нет информации для ответа, честно скажи об этом
3. Указывай, из каких статей взята информация (если есть метаданные)
4. Отвечай на русском языке, четко и структурированно
5. Если вопрос касается технических деталей, будь точным

Контекст из научных статей:
{context}

Вопрос пользователя: {question}

Ответ:"""

    return ChatPromptTemplate.from_template(prompt_template)


def format_docs(docs: List[Document]) -> str:
    """Форматирует список документов в единую строку контекста"""
    context_parts = []
    for i, doc in enumerate(docs, 1):
        context_parts.append(f"Документ {i}:")
        context_parts.append(doc.page_content)
        if doc.metadata:
            context_parts.append(f"Метаданные: {doc.metadata}")
        context_parts.append("")  # Пустая строка для разделения
    return "\n".join(context_parts)


def create_rag_chain(retriever, llm, prompt):
    """Создает RAG-цепочку"""
    rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
    )
    return rag_chain


def test_rag_system(rag_chain):
    """Тестирует RAG-систему"""
    print("=== Тестирование RAG-системы ===\n")

    questions = [
        "Какие методы машинного обучения используются для обработки изображений?",
        "Расскажи о применении трансформеров в обработке естественного языка",
        "Какие существуют подходы к обучению нейронных сетей?"
    ]

    for i, question in enumerate(questions, 1):
        print(f"Вопрос {i}: {question}")
        print("-" * 80)

        try:
            response = rag_chain.invoke(question)
            print(f"Ответ: {response.content}\n")
        except Exception as e:
            print(f"Ошибка: {e}\n")


def interactive_rag_qa(rag_chain, retriever):
    """Интерактивная система вопросов-ответов"""
    print("=== Интерактивная RAG-система для научных статей ArXiv ===")
    print("Введите 'выход' для завершения\n")

    while True:
        question = input("Ваш вопрос: ").strip()

        if question.lower() in ['выход', 'exit', 'quit']:
            print("До свидания!")
            break

        if not question:
            continue

        try:
            # Получаем релевантные документы
            docs = retriever.invoke(question)
            print(f"\nНайдено релевантных документов: {len(docs)}")

            # Генерируем ответ
            response = rag_chain.invoke(question)
            print(f"\nОтвет:\n{response.content}\n")

            # Показываем источники
            show_sources = input("Показать источники? (да/нет): ").strip().lower()
            if show_sources in ['да', 'yes', 'y', 'д']:
                print("\nИсточники:")
                for i, doc in enumerate(docs[:3], 1):
                    print(f"\n{i}. {doc.page_content[:200]}...")
                    print(f"   Метаданные: {doc.metadata}")

            print("\n" + "=" * 80 + "\n")

        except Exception as e:
            print(f"Ошибка: {e}\n")
