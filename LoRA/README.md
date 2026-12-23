# ДЗ 3 · Вызов инструментов с Qwen3.5-0.8B

**ФИО** — Абдуллоева Мафтуна

**Группа** — М05-512д

**Итоговый адаптер** — [Maftuna09/qwen3.5-0.8b-lora-d](https://huggingface.co/Maftuna09/qwen3.5-0.8b-lora-d)

[Условие курса](https://github.com/Dustin-RS/LLM_MIPT/tree/mipt_26f/homeworks/hw03_lora_tools) · [Отчёт](report.md) · [Эксперименты](experiments.csv) · [Дополнительные метрики](diagnostics.csv)

На 300 запросах dev итоговый адаптер получил **238/300 (79,33%) exact match**. На Apple M1 сравнивались A–D. По максимальному EM выбран D, 236 верных против 235 у C. Финал обучен заново в Colab на Tesla T4. Шаги 293 и 391 дали одинаковый EM, поэтому сохранена более ранняя точка. На T4 сформированы обе тестовые выдачи. У адаптера разобрано 497/500 ответов, повтор на случайной подвыборке совпал 50/50. Точность на закрытом тесте неизвестна.

## Проверка на T4 без обучения

Задание находится в папке `LoRA` репозитория `LLM`. Из корня клонированного репозитория один раз выполните

```bash
cd LoRA
```

Все дальнейшие команды выполняйте из этой папки. В Colab выберите T4 GPU, перейдите в папку задания через `%cd /content/LLM/LoRA` (если репозиторий клонирован в `/content/LLM`) и добавьте `!` перед командами оболочки или используйте блок `%%bash`. Команда ниже загружает публичный адаптер с Hugging Face без токена. Для локальной копии передайте в `--adapter` путь к папке с четырьмя распакованными файлами.

```bash
python -m pip install -r requirements.txt
python -c "import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())"
python fetch_data.py --test
python predict.py --adapter Maftuna09/qwen3.5-0.8b-lora-d --input data/test_inputs.jsonl --output repeat_hub.jsonl
python validate_predictions.py --input data/test_inputs.jsonl --expected 500 --pred test_answers.jsonl --repeat repeat_hub.jsonl
```

Команда проверки записывает повтор отдельно. Для базовой модели используйте `python predict.py --adapter none --input data/test_inputs.jsonl --output repeat_base.jsonl`. Для своего JSONL достаточно заменить вход и выход. Строка входа содержит уникальный строковый `id`, `query` и `tools`. На выходе у каждого id есть `calls` со списком вызовов, пустым списком при отказе или `null` при ошибке разбора. Для инференса не нужны train, dev, ноутбук или локальная история обучения.

Базовая модель — [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B), ревизия `2fc06364715b967f1860aea9cf38778875588b17`. Веса загружаются через `AutoModelForCausalLM`. Для проверки использована [версия адаптера `f48383b`](https://huggingface.co/Maftuna09/qwen3.5-0.8b-lora-d/tree/f48383b097b9efbe4e1dee7d4effb371ccc5df28). В корне адаптера должны лежать `adapter_config.json`, `adapter_model.safetensors`, `inference.json` и `README.md`. Файл `inference.json` включает NF4 при загрузке. Для совпадения с тестовой выдачей оставьте стандартные настройки CUDA — батч 8, жадная генерация, один луч, лимит 320 токенов, thinking выключен.

В Colab использован установленный PyTorch 2.14.1+cu130, CUDA 13.0. Остальные версии закреплены в `requirements.txt`. При установке pip сообщил о несовместимости предустановленного cuDF 26.6.0 с pyarrow 27.0.0. Проект не импортирует cuDF. Обучение и инференс прошли в этой среде. Используйте отдельную сессию Colab.

## Повторное обучение финальной конфигурации

Эти команды нужны только для независимого воспроизведения. Запускайте их в отдельной копии. Опубликованный результат воспроизводится через адаптер выше. Случайные числа и различия реализаций вычислений могут изменить результат нового обучения.

```bash
python fetch_data.py
LORA_DEVICE=cuda LORA_CUDA_SAVE_STEPS=25 python train.py --variant D --out runs/reproduced --full --checkpointing
python evaluate.py --adapter runs/reproduced/step-293 --out runs/reproduced/dev-293
python evaluate.py --adapter runs/reproduced/step-391 --out runs/reproduced/dev-391
python score.py --pred runs/reproduced/dev-293/dev_answers.jsonl --ref data/dev.jsonl
python score.py --pred runs/reproduced/dev-391/dev_answers.jsonl --ref data/dev.jsonl
```

Выберите точку с максимальным exact match, при равенстве — первую. В данном прогоне это шаг 293. В `experiments.csv` для final указано время до выбранного шага. Полное время и сравнение обеих точек есть в отчёте. Повтор той же команды обучения с тем же каталогом и окружением продолжает работу с сохранённого состояния.

Для воспроизведения всей серии в отдельной рабочей копии см. [COLAB.md](COLAB.md). Скрипты генерации отчёта, таблиц и тестовых ответов записывают новые файлы поверх одноимённых результатов. Текст отчёта в этом репозитории доработан после автоматической сборки. Материалы проверки — [GRADING.md](GRADING.md), [пояснения](DEFENSE.md), [диагностика базовой модели](BASELINE_AUDIT.md).

Данные — [закреплённая версия материалов курса](https://github.com/Dustin-RS/LLM_MIPT/tree/1347d27bbeef34551cee8e9ac4983541487af2f4/homeworks/hw03_lora_tools) на основе Salesforce xLAM, CC BY 4.0. Для обучения использован только train курса и полученные из него отрицательные примеры. Dev служит для оценки и выбора модели. Тестовые запросы использованы только для инференса и его проверки.
