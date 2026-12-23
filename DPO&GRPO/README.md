# ДЗ 4 · DPO и GRPO для Qwen3.5-0.8B

**Абдуллоева Мафтуна · М05-512д · МФТИ**

**Итоговый адаптер —** [Maftuna09/qwen3.5-0.8b-dpo](https://huggingface.co/Maftuna09/qwen3.5-0.8b-dpo) 
[Maftuna09/qwen3.5-0.8b-grpo](https://huggingface.co/Maftuna09/qwen3.5-0.8b-grpo)

[Условие](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo) · [Отчёт](report.md) · [Эксперименты](experiments.csv) · [Ноутбук](HW04_T4.ipynb)

**База на M1** — 127 из 300 (42,33%), в среднем 89,93 токена. При отсечении после 80 токенов верно 73 из 300 (24,33%). [Проверенные ответы базы](dev_answers_mps.jsonl) · [Проверка чисел из отчёта](check_local.py).

**Сравнение на M1** — при 16 обучающих генерациях на метод и одинаковом префиксе dev у DPO верно 18/48, у GRPO и базы по 17/48. Преимущество статистически не подтверждено. [Кривая награды](reward_curve.png) построена по двум шагам GRPO.

Результаты с Apple M1 и Colab учитываются раздельно. Размер неполной выборки dev входит в имя прогона в CSV. Ноль в `generations` у базы означает отсутствие обучающих генераций. Измерения в отчёте подтверждаются сохранёнными ответами.

| Метод | Готовый мини-адаптер M1 | Основной запуск T4 |
|---|---|---|
| DPO, β = 0,1 | [Скачать из папки проекта](adapters/mini_dpo) | `adapters/dpo` после запуска |
| GRPO, β = 0 | [Скачать из папки проекта](adapters/mini_grpo) | `adapters/grpo` после запуска |

Артефакты с T4 и публичные ссылки на Hub или GitHub Release пока не получены. Мини-адаптеры содержат по 159 744 параметра, по 626 КиБ на файл. Проверить уже полученные измерения можно без GPU командой `python3 check_local.py` после загрузки данных.

## Запуск в Colab

Загрузите [HW04_T4.ipynb](HW04_T4.ipynb) в [Google Colab](https://colab.research.google.com/), выберите T4 GPU и нажмите **Выполнить все**. Клонировать репозиторий, выдавать токен или копировать ячейки не нужно. Требуется сеть для загрузки пакетов, трёх файлов курса и открытых весов модели.

После первого батча dev и каждого этапа обновляется `/content/HW04.zip`. Его можно скачать через панель файлов во время работы. Внутри сессии прогресс записывается после каждого батча, архив во время длинного инференса обновляется каждые 144 ответа. При завершении всех этапов браузер получит запрос на скачивание. Для продолжения в чистой сессии загрузите свой архив под именем `HW04.zip` в `/content` и повторите запуск. В текущей сессии сразу повторите Run all. Незаконченный этап обучения начинается заново. Пары, готовые адаптеры и предыдущие ответы сохраняются.

## Команды из репозитория

Все команды ниже выполняются из папки ДЗ. Из корня репозитория сначала выполните

```bash
cd 'DPO&GRPO'
```

На T4 с предустановленным PyTorch (авторы курса проверяли 2.14.1) полный запуск выполняется так

```bash
python -m pip install -r requirements.txt
python fetch_data.py
python run.py all
python verify.py
```

Вместо `python run.py all` можно последовательно выполнять отдельные этапы

```bash
python run.py pilot      # первые 48 задач dev, база
python run.py pairs      # 24 задачи train по 4 решения
python run.py dpo        # DPO и оценка на тех же 48 задачах
python run.py grpo       # GRPO, кривая награды и оценка
python run.py dpo_beta   # повтор DPO с β = 0,5
python run.py dev        # расширение до 300 задач для всех четырёх прогонов
python run.py test       # 1319 задач для базы и двух основных адаптеров
python results.py        # пересчёт отчёта и CSV из work/
```

Для эксперимента с другими настройками используйте отдельную чистую рабочую папку. В `work/` хранятся сэмплы, пары, измерения, логи и ответы для продолжения запуска. Рабочие файлы, исходные данные, архивы и адаптеры основной серии исключены из Git. Для двух мини-адаптеров разрешены только конфигурации PEFT и небольшие файлы LoRA.

## Проверка предсказаний

Для повторного инференса достаточно установить `requirements.txt`, скачать данные командой `python fetch_data.py` и распаковать адаптеры. Вместо пути можно указать ID репозитория PEFT на Hugging Face. Примеры используют другие имена выходных файлов, чтобы сохранить исходную выдачу.

```bash
python predict.py --adapter none --input data/test_inputs.jsonl --output work/repeat_base.jsonl
python predict.py --adapter adapters/dpo --input data/test_inputs.jsonl --output work/repeat_dpo.jsonl
python predict.py --adapter adapters/grpo --input data/test_inputs.jsonl --output work/repeat_grpo.jsonl
python verify.py --repeat work/repeat_grpo.jsonl test_answers_grpo.jsonl
python score.py --pred dev_answers_dpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_grpo.jsonl --ref data/dev.jsonl --base dev_answers_base.jsonl
python score.py --pred dev_answers_dpo_beta.jsonl --ref data/dev.jsonl --base dev_answers_dpo.jsonl
```

Промпт, версия модели, отключение thinking, размер батча 48 и жадная генерация до 160 токенов общие для всех трёх вариантов. Скрипт сохраняет весь декодированный ответ и извлекает первое подходящее число официальной функцией из `score.py`. Ответ без маркера получает `null`. При нехватке памяти батч делится пополам. На другом размере батча из-за FP16 возможны численные расхождения. Проверка `--repeat` принимает и подмножество теста, два пропуска числа совпадением не считает.

## Перенос результатов из Colab

В папке ДЗ на компьютере с Python 3.12 выполните

```bash
python3 fetch_data.py
python3 import_colab.py ~/Downloads/HW04.zip
python3 verify.py --partial
```

Импорт проверяет результаты, обновляет отчёт и добавляет полные файлы ответов. Для итоговой проверки выполните `python3 verify.py` без `--partial`. Для публикации каждого основного адаптера нужны только `adapter_config.json` и `adapter_model.safetensors` из соответствующего каталога. Публикация в Hub не запускается автоматически.

## Локальная проверка

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-mac.txt
python fetch_data.py
python -m unittest -v test_hw04
python mac_dev.py
python ablate_length.py
python local_results.py
python score.py --pred dev_answers_mps.jsonl --ref data/dev.jsonl
python check_local.py
```

`mac_dev.py` использует Metal, FP16 и батч 8. Для уже скачанной копии модели можно указать каталог в `LOCAL_MODEL`. Первые 16 ответов второго пилота входят в замер M1. Команда `python build_colab.py` заново собирает ноутбук из исходников. Тесты сравнивают содержимое встроенных файлов с этими исходниками и проверяют оба тренера на крошечной случайно инициализированной конфигурации без скачивания весов.

Начальные промпты можно сравнить командой `python pilot_prompts.py`. Абляция длины использует первые 80 токенов жадного ответа из прогона с лимитом 160. Файл `pilots/mps.jsonl` содержит также длину и наблюдения времени и памяти. Первые два батча получены в отдельном запуске на 16 задачах за 47,799 с.

### Мини-эксперимент

Для проверки обучения в условиях 8 ГБ RAM предусмотрен отдельный эксперимент с четырьмя задачами train. Каждый этап ограничен двумя минутами. Все данные мини-эксперимента в CSV помечены `mini_`. При наличии результатов T4 в отчёте приоритет имеет их график. Выполняйте из активного окружения Python 3.12 с зависимостями для Mac.

```bash
python mini.py pairs
python mini.py dpo
python mini.py grpo
python mini.py eval_dpo
python mini.py eval_grpo
python mini.py extend_dpo
python mini.py extend_grpo
python mini_results.py
python local_results.py
```

Этапы `eval_*` считают первые 16 задач, `extend_*` продолжают до 48. В отчёт попадает общий префикс двух файлов. Если прерывание произошло после очередного батча, можно повторить соответствующий `extend_*`.

Сохранённые мини-адаптеры [DPO](adapters/mini_dpo) и [GRPO](adapters/mini_grpo) можно загрузить напрямую из папки ДЗ. На T4 для проверки без обучения выполните

```bash
python predict.py --adapter adapters/mini_dpo --input data/dev.jsonl --output work/repeat_mini_dpo.jsonl
python predict.py --adapter adapters/mini_grpo --input data/dev.jsonl --output work/repeat_mini_grpo.jsonl
```

Для мини-прогона на Metal базовая модель и объединение с адаптером работают в FP16. В основной серии на T4 объединение выполняется в FP32 до приведения к FP16. Между устройствами и размерами батчей возможны расхождения. Предсказания мини-эксперимента не используются в файлах теста основной серии.

Файлы данных получены из [репозитория курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw04_dpo_grpo/data), их SHA-256 проверяются при загрузке. `score.py` взят из задания без изменений. Базовая модель [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) закреплена на ревизии `2fc06364715b967f1860aea9cf38778875588b17`.
