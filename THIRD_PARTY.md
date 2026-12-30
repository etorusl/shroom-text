# Источники и лицензии

Основа эксперимента — [Sckwoky at SHROOM-Visions, arXiv 2611.14100](https://arxiv.org/abs/2611.14100).
Использованы [репозиторий авторов, ревизия 3ac76c3](https://github.com/sckwokyboom/Vision-Hallucination-Detector/tree/3ac76c33326f42c298cd40137c295bc2c4f5acc7) и их [лицензия MIT](https://github.com/sckwokyboom/Vision-Hallucination-Detector/blob/main/LICENSE).
Файл `shroom/en_protocol.json` содержит идентификаторы из `splits/en.eval_protocol.json`.
Логика промпта, адаптеров, локатора, потерь, декодирования, классификации и оценки адаптирована из материалов репозитория.

Данные [SHROOM-Visions](https://helsinki-nlp.github.io/shroom/2026) и веса [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it) загружаются отдельно. Условия их использования см. на страницах соответствующих проектов.

```text
MIT License

Copyright (c) 2026 sckwokyboom

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Текстовые данные и результаты

- [RAGTruth](https://github.com/ParticleMedia/RAGTruth/tree/c103204b9ce28d6bbad859304bf30de72b8ed8fe) — Wu et al. (2024), [статья](https://aclanthology.org/2024.acl-long.585/), © 2023 Particle Media, [MIT](output/data/RAGTruth-LICENSE). Исходные вопросы и документы QA происходят из [MS MARCO](https://microsoft.github.io/msmarco/), Nguyen et al. (2016). Для анализа полных текстов скрипт восстанавливает их локально из исходного набора.
- [RAGognize](https://huggingface.co/datasets/F4biian/RAGognize/tree/aab54518c2a7c0d25fff8bffbf5337d0321de142) — Fabian Ridder, Laurin Lessel и Malte Schilling (2026), [статья](https://arxiv.org/abs/2604.15945). Тексты документов основаны на Wikipedia, © Wikimedia Foundation и авторы Wikipedia. Данные и их преобразованные версии распространяются по [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). В файлах примеров RAGognize ответы разделены по генераторам, добавлены ID, позиции ошибок, прогнозы, счётчики токенов и оценки совпадения. В отчётах есть переводы и сокращённые описания. В наборе интервалов для пересчёта удалён текст.
- [Английский бенчмарк](benchmark/README.md) объединяет TechQA и CUAD из RAGBench и TRIVIA+. В [карточке выборок](benchmark/v1_1/README.md) перечислены источники и условия использования. Веса [Mixed](runs/rag-mix-01/inference.pt) и [токенной модели](runs/token-qa-r16-01/best.pt) содержат обученные адаптеры и головы. Для Mixed учитывайте ограничение TRIVIA+ на некоммерческое использование.
- В [текстовом чекпоинте](runs/ragtruth-echo/best.pt) сохранены обученные адаптеры и головы поверх [Gemma 4 12B IT](https://huggingface.co/google/gemma-4-12B-it/tree/43c9d014b231474fa7212dbb48a762566c2b255d). Базовые веса загружаются по ссылке на модель. Условия исходных проектов и данных сохраняются.
