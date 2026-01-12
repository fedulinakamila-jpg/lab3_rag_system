import pandas as pd
import numpy as np
from langchain_core.documents import Document


def load_embeddings_to_dataframe(filepath):
    """Загружает данные эмбеддингов из CSV файла в pandas DataFrame"""
    try:
        df = pd.read_csv(filepath)
        print(f"Загружено {len(df)} записей из файла {filepath}")
        print(f"Колонки: {df.columns.tolist()}")
        print("\nПервые 3 записи:")
        print(df.head(3))
        return df
    except Exception as e:
        print(f"Произошла ошибка при загрузке данных: {e}")
        return None


def analyze_dataset(df):
    """Анализ структуры датасета"""
    print(f"Размер датасета: {df.shape}")
    print(f"\nТипы данных:\n{df.dtypes}")
    print(f"\nПроверка пропущенных значений:\n{df.isnull().sum()}")

    # Статистика по категориям
    print("\n" + "=" * 80)
    print("Статистика по категориям")

    if 'main_category' in df.columns:
        main_cat_stats = df["main_category"].value_counts()
        print("\nОсновные категории (топ-20):")
        for i, (category, count) in enumerate(main_cat_stats.head(20).items(), 1):
            percentage = (count / len(df)) * 100
            print(f"{i:2}. {category}: {count} статей ({percentage:.1f}%)")

    if 'categories' in df.columns:
        print("\nКоличество категорий на статью:")
        df["num_categories"] = df["categories"].str.split(',').str.len().fillna(0)
        category_counts = df["num_categories"].value_counts().sort_index()
        for num_cats, count in category_counts.items():
            percentage = (count / len(df)) * 100
            print(f"{num_cats} категория(и): {count} статей ({percentage:.1f}%)")

        # Анализ всех категорий
        print("\nАнализ всех категорий:")
        all_categories = []
        for categories_str in df["categories"].dropna():
            categories_list = str(categories_str).replace('{', '').replace('}', '').replace('"', '').split(',')
            all_categories.extend([cat.strip() for cat in categories_list])

        all_categories_series = pd.Series(all_categories)
        print(f"Всего упоминаний категорий: {len(all_categories)}")
        print(f"Уникальных категорий: {all_categories_series.nunique()}")

        top_categories = all_categories_series.value_counts().head(20)
        print("\nТоп-20 самых частых категорий:")
        for i, (cat, count) in enumerate(top_categories.items(), 1):
            percentage = (count / len(all_categories)) * 100
            print(f"{i:2}. {cat}: {count} упоминаний ({percentage:.1f}%)")

    print("\n" + "=" * 80)


def prepare_documents_with_embeddings(df, limit=1000):
    """Преобразует DataFrame в список документов LangChain с эмбеддингами"""
    documents = []
    embeddings_dict = {}

    # Возьмите первые limit записей
    df_subset = df.head(limit)

    for idx, row in df_subset.iterrows():
        # Формирование содержимого документа
        page_content = ""
        if 'title' in row and pd.notna(row['title']):
            page_content += f"Название: {row['title']}\n"
        if 'abstract' in row and pd.notna(row['abstract']):
            page_content += f"Аннотация: {row['abstract']}\n"
        if 'authors' in row and pd.notna(row['authors']):
            page_content += f"Авторы: {row['authors']}\n"

        # Метаданные
        metadata = {}

        if 'main_category' in row and pd.notna(row['main_category']):
            metadata['main_category'] = row['main_category']
        if 'categories' in row and pd.notna(row['categories']):
            metadata['categories'] = row['categories']
        if 'year' in row and pd.notna(row['year']):
            metadata['year'] = int(row['year'])
        if 'article_id' in row and pd.notna(row['article_id']):
            metadata['article_id'] = row['article_id']

        documents.append({
            'page_content': page_content,
            'metadata': metadata
        })

        # Сохраняем эмбеддинг
        if 'embedding_bge_m3' in row and pd.notna(row['embedding_bge_m3']):
            try:
                embedding_str = row['embedding_bge_m3']
                if isinstance(embedding_str, str):
                    embedding = [float(x) for x in embedding_str.strip('[]').split(',')]
                    embeddings_dict[page_content] = embedding
            except Exception as e:
                print(f"Ошибка парсинга эмбеддинга для строки {idx}: {e}")

    print(f"Подготовлено {len(documents)} документов с {len(embeddings_dict)} эмбеддингами")
    return documents, embeddings_dict


# Функция для обратной совместимости
def prepare_documents(df, limit=1000):
    """Старая функция для обратной совместимости"""
    documents = []

    df_subset = df.head(limit)

    for idx, row in df_subset.iterrows():
        page_content = ""
        if 'title' in row and pd.notna(row['title']):
            page_content += f"Название: {row['title']}\n"
        if 'abstract' in row and pd.notna(row['abstract']):
            page_content += f"Аннотация: {row['abstract']}\n"
        if 'authors' in row and pd.notna(row['authors']):
            page_content += f"Авторы: {row['authors']}\n"

        metadata = {}

        if 'main_category' in row and pd.notna(row['main_category']):
            metadata['main_category'] = row['main_category']
        if 'categories' in row and pd.notna(row['categories']):
            metadata['categories'] = row['categories']
        if 'year' in row and pd.notna(row['year']):
            metadata['year'] = int(row['year'])
        if 'article_id' in row and pd.notna(row['article_id']):
            metadata['article_id'] = row['article_id']

        documents.append(Document(
            page_content=page_content,
            metadata=metadata
        ))

    print(f"Подготовлено {len(documents)} документов")
    return documents
