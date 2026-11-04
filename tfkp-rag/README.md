# Доказательный RAG по ТФКП

**ФИО:** Абдуллоева Мафтуна · **Группа:** М05-512д

RAG по учебнику Горяйнова–Половинкина «Лекции по ТФКП» (2025): выбор всех верных вариантов, краткое обоснование, ссылки на исходные `block_id`, отказ при недостаточности данных. Генерация — только Qwen3.5-4B через OpenAI-совместимый endpoint. Отчёт — [report.md](report.md).

## Данные и модель

Комплект к заданию не выдавался, поэтому всё собрано скриптами из этого репозитория (PDF, корпус и dev-набор в репозиторий не входят):

```bash
python scripts/make_corpus.py --pdf data/Л_ТФКП_Горяйнов_Половинкин_2025.pdf --output data/corpus.jsonl
python scripts/make_dev_set.py --qa docs/tfkp_15_qa.md --corpus data/corpus.jsonl --out data/
```

`make_corpus.py` собирает текст и формулы геометрически: кириллица без ToUnicode, дробные черты и z̄ в этом PDF нарисованы линиями. Ручные уточнения эталонных ссылок лежат в `dev_gold_overrides.json` с обоснованиями.

`runtime.json` описывает модель (ревизия Qwen3.5-4B), сервер (llama.cpp build 12098, GGUF `unsloth/Qwen3.5-4B-GGUF` Q4_K_M, закреплённая ревизия), параметры генерации (temperature 0, без thinking) и ресурсы. Простой baseline — пресет `single` (BM25, 5 блоков, один вызов, замороженный промпт `SYSTEM_BASELINE`); его средняя стоимость — `C_ref`.

Локальный сервер:

```bash
python scripts/serve_llm.py          # скачать закреплённый GGUF и запустить llama-server на :8000
python scripts/serve_llm.py --check  # проверка ответа и поля usage
```

`llama-server` берётся из `$LLAMA_SERVER`, из `PATH` (`brew install llama.cpp`) или из `tools/llama.cpp/<build>/` (распакованный релиз github.com/ggml-org/llama.cpp).

## Запуск

Python 3.11, чистое окружение:

```bash
python -m pip install -r requirements.txt
python build_index.py --corpus /path/to/corpus.jsonl --output ./index --config config.json
export LLM_BASE_URL=http://127.0.0.1:8000/v1 LLM_MODEL=qwen3.5-4b LLM_API_KEY=local SUBMISSION_ID=local
python predict.py --index ./index --questions /path/to/questions.jsonl \
                  --output ./answers.jsonl --trace ./trace.jsonl --config config.json
```

`build_index.py` скачивает веса embedding/reranker и токенизатор Qwen в `./index/hf_cache`. `predict.py` работает офлайн (`HF_HUB_OFFLINE=1`), сеть нужна только для LLM endpoint. Каждый запрос несёт заголовки `X-Question-ID` и `X-Submission-ID`. Диагностика адаптивного цикла пишется рядом с trace: `trace.debug.jsonl`.

Эксперименты и оценка:

```bash
python run_experiments.py --corpus data/corpus.jsonl --questions data/dev_questions.jsonl \
    --gold data/dev_gold.jsonl --config config.json      # -> experiments.csv, dev_answers.jsonl, dev_trace.jsonl
python evaluate.py --answers dev_answers.jsonl --gold data/dev_gold.jsonl \
    --questions data/dev_questions.jsonl --trace dev_trace.jsonl --c-ref 3768.3
python scripts/retrieval_recall.py --index ./index --questions data/dev_questions.jsonl \
    --gold data/dev_gold.jsonl --config config.json      # recall поиска без LLM
python scripts/compare_runs.py --gold ... --questions ... --baseline RUN_DIR RUN_DIR...
python tests/test_textnorm.py
```

## Ресурсы

| | |
|---|---|
| Оборудование | MacBook Pro, Apple M1, 8 ГБ унифицированной памяти, macOS 15; поиск — CPU, LLM — Metal |
| LLM | Qwen3.5-4B Q4_K_M (2.55 ГиБ), llama.cpp 0.8.0-dev build 12098; ~195 ток/с prompt, ~18 ток/с генерация |
| Сборка индекса | 86–94 с при скачанных весах; 1301–2818 с со скачиванием весов |
| Пиковая RAM сборки / ответов | ~1 ГБ / 814 МиБ (без llama-server) |
| Размер индекса без весов / с весами | 16 МБ / 3.3 ГБ |
| Задержка на вопрос (медиана) | итоговая система 51 с, baseline 22 с |
| Embedding | `intfloat/multilingual-e5-base`, 278 043 648 параметров, ревизия в `config.json` |
| Reranker | `BAAI/bge-reranker-v2-m3`, 567 755 777 параметров, ревизия в `config.json` |

## Архитектура

```
corpus.jsonl ──► textnorm: текст + формулы
                   ├─ BM25: стеммы слов + мат. n-граммы + понятийные токены + ссылки (ref_teorema_5_3)
                   ├─ dense (e5): текст с вербализацией формул
                   └─ refs: где определены «Теорема 5.3», «(5.2)»
вопрос + варианты ──► запросы (вопрос, вопрос+вариант_i, все варианты)
                   ──► BM25 + dense → RRF × приоритет формулировок (теорема/опр./следствие ↑, доказательство ↓)
                   ──► bge-reranker (top-32) → 4 блока + 1 блок по ссылке, бюджет 1800 токенов
                   ──► Qwen (JSON: calc, оценка каждого варианта, answer_ids, abstain, need_search, citations)
                   ──► [адаптивно] need_search ≠ "" → повторный поиск → 2-й вызов; JSON не разобран → повтор
                   ──► постобработка (валидация id, ≤3 ссылки только из показанных блоков)
```

Файлы: `textnorm.py` (формулы), `retriever.py` (поиск), `prompts.py`, `llm.py` (лимиты), `build_index.py`, `predict.py`, `evaluate.py`, `run_experiments.py`; `scripts/` (корпус, dev-набор, сервер LLM, закрепление ревизий, поиск блоков, recall поиска, сравнение прогонов, подсчёт параметров); `tests/` (тесты нормализации, заглушка LLM).

## Результаты на dev (15 вопросов)

| | acc | Q | mean_cost | итог |
|---|---|---|---|---|
| без контекста | 0.667 | — | 1235 | — |
| baseline (`single`) | 0.800 | 0.742 | 3768 | 74.2 |
| итоговая система | 0.800 | 0.750 | 3338 | 75.0 |

Абляции и разбор — в [report.md](report.md). Разница между конфигурациями укладывается в шум повторных прогонов (±1 вопрос).
