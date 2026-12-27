# SHROOM Text Benchmark

[Релиз v1.1.0 на Hugging Face](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/tree/v1.1.0) · [Исходный тест v1.0.0](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/tree/v1.0.0) · [Протокол и условия источников](v1_1/README.md) · [Метрики по каждому набору](v1/reference_metrics.json) · [Сравнение моделей](../docs/rag-mix/RESULTS.md)

В английский тест входят 314 ответов TechQA, 510 CUAD и 645 TRIVIA+. Из 1 469 ответов в 393 есть хотя бы одна ошибка. Всего размечено 1 256 ошибочных предложений из 5 975. Каждая пара «вопрос и контекст» может встречаться несколько раз. Всего таких пар 1 124.

**Основная метрика — микро-F1 по предложениям.** Засчитываем попадание, если подсветка затрагивает хотя бы один непробельный символ ошибочного предложения. Учитываем и лишние выделенные предложения. На одинаковых данных RAGTruth получил 50,05%, а RAGTruth → Mixed получил 71,36%. Для настройки порогов и выбора чекпоинта используем dev. Тест уже много раз анализировался.

## Обучение и валидация в v1.1.0

| Выборка | Всего ответов | С ошибками | Файл после сборки |
|---|---:|---:|---|
| Train | 4 888 | 1 312 | `train.jsonl` |
| Validation | 1 122 | 305 | `validation.jsonl` |
| Test | 1 469 | 393 | `test.jsonl` |

Все три выборки содержат TechQA, CUAD и TRIVIA+. Состав и порядок строк зафиксированы в индексах на Hugging Face. В [манифесте](v1_1/splits.json) есть хеши, ревизии и число исключённых примеров. Полные нормализованные контексты между выборками не пересекаются. В TechQA у 61 из 157 тестовых вопросов есть хотя бы один документ, встречавшийся в обучении. В тесте TRIVIA+ сохранены пять пар одинаковых входов с разной разметкой.

Для сборки всех трёх выборок запустите из корня проекта с Python 3.10+ и PyArrow 17+ следующую команду.

```bash
python benchmark/v1_1/build_splits.py --out data/shroom-v1
```

Для воспроизведения исходного дообучения Mixed добавьте `--mixed`. Тогда в `data/shroom-v1/mixed/` появятся `train.jsonl` (16 141 ответ) и `dev.jsonl` (2 129 ответов). Они уже включают три источника бенчмарка, RAGTruth QA и RAGognize. Формат и SHA-256 соответствуют [архиву обучения](../output/analysis/rag-datasets/mix/data.json). В обоих режимах доступны флаги `--skip-test` и `--offline`.

## Как повторить оценку

Запускайте из корня проекта с Python 3.10+ и PyArrow 17+. В публичном индексе нет текстов и эталонной разметки. Сборщик загружает файлы авторов и проверяет хеши. Данные для некоммерческих исследований остаются локально.

```bash
(cd benchmark/v1 && shasum -a 256 -c SHA256SUMS)
python benchmark/v1/materialize.py --out data/shroom-v1
```

В модель передаём только поля `prompt`, `context` и `response` из `data/shroom-v1/inputs.jsonl`. Поле `id` используем для привязки предсказаний. В [описании формата](v1/README.md#score-a-detector) есть примеры предсказаний. Для повторной сборки без сети укажите `--offline --source-dir` и каталог с оригиналами из [манифеста](v1/manifest.json).

```bash
python benchmark/v1/score.py --verify-v1 --gold data/shroom-v1/test.jsonl \
    --predictions predictions.jsonl --out metrics.json
```

## Зафиксированная версия

- Ревизия [e6827cca](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/commit/e6827cca51acac7d484f6e751ecb58807608c755) добавляет обучение и валидацию. Для повторной упаковки используйте `python scripts/freeze_training_splits.py --pack .scratch/hub-release` с пустым каталогом. Для проверки индексов по локальному архиву используйте `--out .scratch/splits-audit` вместо `--pack`.

- Ревизия Hugging Face [7549f3d7](https://huggingface.co/datasets/ruslann00/shroom-text-benchmark-v1/commit/7549f3d7622758acb5c13c385d805c9773bff746) содержит файлы из `benchmark/v1/`.
- SHA-256 файла `test.jsonl` равен `89e8fa0e3b64261e5c4e425a5c02f225d5f6bb976aa0a483ffd9498bbe1c361f`.
- Для аудита с исходными артефактами прогонов используйте `python scripts/freeze_benchmark_v1.py --out .scratch/benchmark-audit`. Скрипт сверяет все строки и хеши предсказаний из локального архива. Для побайтового воспроизведения индекса нужна версия PyArrow, записанная в метаданных Parquet.
- При изменении состава, нормализации или правил оценки выпускаем отдельную версию. Файлы релиза v1.0.0 сохраняем без изменений.
