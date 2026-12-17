# GraphRAG Studio

Исследование графовых и гибридных методов поиска
на датасете MultiHopRAG с оптимизацией расхода токенов.

![Python](https://img.shields.io/badge/Python-3.11-81D8D0)
![Tests](https://img.shields.io/badge/Tests-20%20passed-81D8D0)
![Graph](https://img.shields.io/badge/Graph-NetworkX-F4A6C8)
![Interface](https://img.shields.io/badge/UI-Streamlit-F4A6C8)

## Цель работы

Исследовать эффективность GraphRAG в задачах
многошагового поиска информации, сравнить его
с классическим Vector RAG и минимизировать
объём контекста, передаваемого языковой модели.

## Основные результаты

| Показатель | Значение |
|---|---:|
| Статей в базе знаний | 609 |
| Вопросов в датасете | 2 556 |
| Validation | 511 |
| Test | 2 045 |
| Текстовых чанков | 6 867 |
| Узлов графа | 27 618 |
| Рёбер графа | 162 873 |
| LLM-токенов при построении графа | 0 |
| Автоматических тестов | 20 |

## Архитектура

```mermaid
flowchart TD
    A[MultiHopRAG corpus] --> B[Text chunking]
    A --> C[spaCy NER]
    B --> D[BM25 index]
    B --> E[BGE embeddings]
    C --> F[Knowledge Graph]

    Q[User query] --> V[Vector retrieval]
    E --> V
    V --> N{Null detection}
    N -->|Reject| R[Insufficient evidence]
    N -->|Continue| H[Weighted RRF]
    D --> H
    F --> H
    V --> H
    H --> S[Context compression]
    S --> L[Bonsai2-27B]
    L --> O[Answer and citations]

    style F fill:#F4A6C8,color:#101316
    style H fill:#81D8D0,color:#101316
    style S fill:#C4B5FD,color:#101316
    style N fill:#C4B5FD,color:#101316
    style O fill:#81D8D0,color:#101316
```

## Граф знаний

Граф построен с использованием spaCy и NetworkX.
Хранение реализовано в формате GraphML.

Типы узлов:

- Документы.
- Люди и организации.
- Географические объекты.
- События и продукты.
- Даты публикаций.
- Источники статей.

Типы связей:

| Связь | Количество |
|---|---:|
| MENTIONS | 48 707 |
| CO_OCCURS | 112 948 |
| PUBLISHED_ON | 609 |
| PUBLISHED_BY | 609 |

Построение графа занимает около 228 секунд.
Размер GraphML составляет около 28,3 МиБ.

При индексации не используются запросы к LLM.

## Методы поиска

- **Vector RAG** — семантический поиск с BGE-small.
- **BM25** — лексический поиск.
- **GraphRAG** — поиск через сущности и связи графа.
- **Hybrid RAG** — объединение BM25 и Vector RAG.
- **Hybrid GraphRAG** — объединение трёх методов.
- **Optimized GraphRAG** — гибридный поиск,
  сжатие контекста и раннее отклонение null-запросов.

Для объединения результатов используется
Weighted Reciprocal Rank Fusion (RRF).

Параметры подбираются на validation.
Финальное сравнение выполняется на test.

## Результаты экспериментов

### Сравнение методов при k = 5

| Метод | Recall@5 | Hit@5 | MRR@5 | Context tokens |
|---|---:|---:|---:|---:|
| Vector RAG | 0.6112 | 0.9069 | 0.7251 | 1290.46 |
| BM25 | 0.6717 | 0.9357 | 0.7875 | 1357.39 |
| GraphRAG | 0.3869 | 0.6608 | 0.4283 | 1361.01 |
| Hybrid RAG | 0.7042 | 0.9529 | 0.7951 | 1356.53 |
| Hybrid GraphRAG | 0.6986 | 0.9451 | 0.7868 | 1332.55 |
| Hybrid GraphRAG C128 | 0.6986 | 0.9451 | 0.7868 | 705.86 |
| Optimized GraphRAG | 0.6853 | 0.9252 | 0.7728 | 645.19 |

Optimized GraphRAG относительно Vector RAG:

- Прирост Recall@5 на 7,41 процентного пункта.
- Сокращение среднего контекста примерно на 50%.
- Прирост Hit@5 на 1,83 процентного пункта.

![Retrieval quality](reports/figures/01_quality_comparison.png)

### Pareto-фронт

Исследуется компромисс между качеством поиска
и количеством токенов контекста.

![Pareto recall](reports/figures/02_pareto_recall.png)

Дополнительно анализируется приближённое покрытие
фактов, поскольку Recall документов не отражает
потери информации при сжатии текста.

![Pareto evidence](reports/figures/03_pareto_evidence.png)

### Типы вопросов

Оценка проводится для inference, comparison,
temporal и null-запросов.

Null-запросы оцениваются отдельно как задача
бинарной классификации.

![Question types](reports/figures/04_question_types.png)

### Сжатие контекста

Используется экстрактивное сжатие:
выбираются предложения, наиболее релевантные запросу.

Исследованы бюджеты 64, 96, 128 и 192 токена
на текстовый фрагмент.

Бюджет 128 выбран как компромисс между
размером контекста и сохранением фактов.

![Compression](reports/figures/05_compression_tradeoff.png)

### Null Detection

Ранний отказ основан на максимальной
косинусной близости векторного поиска.

| Метрика | Test |
|---|---:|
| Precision | 0.7865 |
| Recall | 0.5809 |
| F1 | 0.6683 |
| Accuracy | 0.9320 |
| False rejection rate | 0.0211 |

140 null-запросов были правильно отклонены.
38 ответимых запросов были ошибочно отклонены.

![Null detection](reports/figures/06_null_confusion.png)

### Реальный расход токенов LLM

На четырёх демонстрационных запросах:

| Метод | API tokens |
|---|---:|
| Vector RAG | 6 841 |
| Optimized GraphRAG | 3 797 |

Экономия составила около 44,5%.

При раннем отказе запрос к LLM не выполняется.

Демонстрационные примеры не являются полноценной
статистической оценкой качества генерации.

![API tokens](reports/figures/07_api_token_usage.png)

## Интерактивный интерфейс

GraphRAG Studio включает четыре раздела:

- **Playground** — сравнение методов на живых запросах.
- **Knowledge Graph** — исследование сущностей и связей.
- **Analytics** — метрики и результаты экспериментов.
- **Architecture** — описание устройства системы.

## Технологический стек

| Компонент | Технология |
|---|---|
| Язык | Python 3.11 |
| Управление зависимостями | uv |
| Датасет | Hugging Face Datasets |
| Эмбеддинги | BAAI/bge-small-en-v1.5 |
| Извлечение сущностей | spaCy |
| Граф | NetworkX, GraphML |
| Лексический поиск | BM25 |
| Генерация | Bonsai2-27B |
| Подсчёт контекстных токенов | tiktoken |
| Визуализация | Matplotlib, PyVis |
| Интерфейс | Streamlit |
| Тестирование | pytest |

## Установка и запуск

Требуется установленный uv.

```bash
git clone https://github.com/masha363/graphrag-mlops.git
cd graphrag-mlops

uv sync
uv run python -m spacy download en_core_web_sm
```

Для генерации ответов необходимо создать локальный
файл окружения:

```bash
cp .env.example .env
```

Укажите собственный API-ключ в файле `.env`.
Не добавляйте этот файл в Git.

### Подготовка данных

```bash
uv run python -c "from graphrag_mlops.dataset import prepare_dataset; prepare_dataset()"
uv run python experiments/build_graph.py
```

Векторный индекс автоматически создаётся
при первом запуске поиска.

### Запуск интерфейса

```bash
uv run streamlit run app.py
```

Интерфейс доступен по адресу:

http://localhost:8501

### Воспроизведение экспериментов

```bash
uv run python experiments/evaluate_baselines.py --split validation
uv run python experiments/evaluate_graph.py --split validation
uv run python experiments/tune_hybrid.py
uv run python experiments/evaluate_compression.py
uv run python experiments/tune_null.py
uv run python experiments/evaluate_final.py
uv run python experiments/demo_pipeline.py
uv run python experiments/plot_results.py
uv run python experiments/visualize_graph.py
```

### Тестирование

```bash
uv run pytest -q
```

## Структура проекта

```text
graphrag-mlops/
├── src/graphrag_mlops/
│   ├── dataset.py
│   ├── chunking.py
│   ├── knowledge_graph.py
│   ├── retrieval/
│   ├── compression.py
│   ├── null_detection.py
│   ├── metrics.py
│   ├── evaluation.py
│   ├── pipeline.py
│   ├── llm.py
│   ├── visualization.py
│   └── theme.py
├── experiments/
├── configs/
├── tests/
├── reports/
│   ├── figures/
│   └── results/
├── .streamlit/
├── .env.example
├── app.py
├── pyproject.toml
├── uv.lock
└── README.md
```

## Ограничения

- Связи CO_OCCURS отражают совместное упоминание,
  а не обязательно семантическое отношение.
- Чистый графовый поиск уступает Vector RAG и BM25.
- Гибрид без графа показывает лучший Recall@5.
- Сжатие контекста может приводить к потере фактов.
- Fact Coverage является приближённой лексической
  метрикой, а не оценкой семантической корректности.
- Null Detection допускает ложные отклонения.
- Высокий Recall не гарантирует правильный ответ LLM.
- Контекстные токены не включают весь служебный
  промпт и метаданные API.

## Вывод

Гибридизация, экстрактивное сжатие и раннее
отклонение неответимых запросов позволяют повысить
эффективность RAG-системы.

Optimized GraphRAG обеспечивает более высокий
Recall@5 по сравнению с обычным Vector RAG
при примерно двукратном сокращении контекста.

При этом самостоятельный вклад графового компонента
в улучшение качества не подтверждён однозначно:
лучший Recall показал гибрид без графа.

## Источники

- [MultiHopRAG Dataset](https://huggingface.co/datasets/yixuantt/MultiHopRAG)
- [BGE-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5)
- [NetworkX](https://networkx.org/)
- [spaCy](https://spacy.io/)
- [Streamlit](https://streamlit.io/)

## Итоговый отчёт

[Полный отчёт по исследованию GraphRAG (PDF)](reports/GraphRAG_Report.pdf)
