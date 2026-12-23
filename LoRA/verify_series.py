"""Независимая сверка метрик перед выбором модели и подготовкой файлов сдачи."""

import argparse
import hashlib
import math
import random
import zipfile
from pathlib import Path

from run_experiments import VARIANTS, choose, load, results
from score import score
from src.common import MODEL, REVISION, SEED, dump, read, save
from validate_predictions import validate

ROOT = Path("runs")


def verify_dev(name, row, refs):
    folder = ROOT / name
    if name not in ("zero", "few"):
        cfg = load(folder / "train.json")["config"]
        full = name == "final"
        if (cfg["train_rows"], cfg["steps"], cfg["pilot"], cfg["smoke"]) != (
            6250 if full else 1250,
            391 if full else 79,
            False,
            False,
        ):
            raise ValueError(f"{name} — неверный размер эксперимента")
        if not all(
            math.isfinite(row[k]) and row[k] > 0
            for k in ("train_minutes", "peak_memory_gb", "trainable_params", "train_loss")
        ):
            raise ValueError(f"{name} — недостоверные ресурсы или loss")
        folder = folder / f"dev-{row['step']}"
    preds = read(folder / "dev_answers.jsonl")
    validate(refs, preds, 300, 0)
    actual = score(preds, refs)
    for k, v in dict(
        dev_accuracy=actual["accuracy"],
        name_accuracy=actual["name_accuracy"],
        positive=actual["by_group"]["с инструментом"][0],
        negative=actual["by_group"]["без инструмента"][0],
        valid_share=actual["valid_share"],
        n=actual["n"],
    ).items():
        if row[k] != v:
            raise ValueError(f"Расхождение {name} по {k}")
    raw = folder / "dev.raw.jsonl"
    if raw.exists():
        records = read(raw)
        if [(r["id"], r["valid"]) for r in records] != [
            (p["id"], p["calls"] is not None) for p in preds
        ]:
            raise ValueError(f"Проверьте журнал генерации {name}")
        print(name, "достигли лимита", sum(r["limit"] for r in records))
    return actual["accuracy"]


def selection():
    if hashlib.sha256(Path("score.py").read_bytes()).hexdigest() != (
        "3783103806f0364aac954bfdd1b52262a57f0dbda4d229b21b74564999649120"
    ):
        raise ValueError("Изменён score.py")
    rows = results(ROOT)
    refs = read("data/dev.jsonl")
    em = {key: verify_dev(key, rows[key], refs) for key in ("zero", "few", *VARIANTS)}
    winner = choose(ROOT)
    for name in VARIANTS:
        if (
            rows[name]["infer_batch"] != rows["A"]["infer_batch"]
            or rows[name]["infer_device"] != rows["A"]["infer_device"]
        ):
            raise ValueError("Изменились условия оценки")
    deltas = {a + "-" + b: round(100 * (em[b] - em[a]), 4) for a, b in zip("ABC", "BCD", strict=True)}
    audit = dict(winner=winner, dev_em=em, change_pp=deltas)
    dump(ROOT / "comparison.json", audit)
    print(audit, flush=True)
    return winner


def release(winner):
    final = load(ROOT / "final/result.json")
    refs = read("data/dev.jsonl")
    em = verify_dev("final", final, refs)
    if final["variant"] != winner or em != max(
        c["dev_accuracy"] for c in load(ROOT / "final/checkpoints.json")
    ):
        raise ValueError("Нарушена процедура выбора")
    errors = read(ROOT / "final/errors.jsonl")
    report = Path("report.md").read_text()
    if (
        len(report.split()) > 1500
        or "Черновик" in report
        or sum(f"**{e['id']} ·" in report for e in errors) < 5
    ):
        raise ValueError("Проверьте отчёт и примеры ошибок")
    inputs = read("data/test_inputs.jsonl")
    base = validate(inputs, read("test_answers_base.jsonl"), 500, 0)
    answers = validate(inputs, read("test_answers.jsonl"), 500)
    subset = random.Random(SEED).sample(inputs, 50)
    repeat = validate(subset, read(ROOT / "repeat.jsonl"), 50, 0)
    matched = sum(v is not None and answers[k] == v for k, v in repeat.items())
    if matched < 45:
        raise ValueError("Локальная повторяемость ниже 90%")
    folder = ROOT / "adapter"
    meta = load(folder / "inference.json")
    if meta["revision"] != REVISION or meta["variant"] != winner or meta["nf4"] != (winner == "D"):
        raise ValueError("Проверьте метаданные адаптера")
    cfg = load(folder / "adapter_config.json")
    if cfg["base_model_name_or_path"] != MODEL:
        raise ValueError("Ошибка базовой модели")
    selected = ROOT / "final" / f"step-{final['step']}"
    for file in ("adapter_model.safetensors", "adapter_config.json", "inference.json"):
        if (selected / file).read_bytes() != (folder / file).read_bytes():
            raise ValueError(f"Неверная копия {file}")
    card = f"""---
base_model: {MODEL}
library_name: peft
language: en
tags:
- lora
- function-calling
---

# Tool calling with Qwen3.5-0.8B

PEFT adapter for the MIPT course, homework 3. Base revision `{REVISION}`.
Variant {winner}, rank {cfg["r"]}, alpha {cfg["lora_alpha"]}, NF4 {meta["nf4"]}.
Selected step {final["step"]}. Exact match on the 300 course dev requests was {em:.2%}.
Dev was used for model selection. No test labels were available.

Training used only the course train split (5,000 examples derived from
[Salesforce xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k),
CC BY 4.0) plus 1,250 train-derived negatives.
Use the accompanying repository and keep inference.json beside the adapter.

```bash
python predict.py --adapter ./adapter --input inputs.jsonl --output answers.jsonl
```

The model may omit calls or produce incorrect arguments. Validate outputs before use.
"""
    save(folder / "README.md", card)
    with zipfile.ZipFile("adapter.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("adapter_config.json", "adapter_model.safetensors", "inference.json", "README.md"):
            z.write(folder / name, name)
    with zipfile.ZipFile("adapter.zip") as z:
        if z.testzip():
            raise ValueError("Повреждён adapter.zip")
    dump(
        ROOT / "release.json",
        dict(
            dev_em=em,
            variant=winner,
            report_words=len(report.split()),
            valid_base=sum(v is not None for v in base.values()),
            valid_final=sum(v is not None for v in answers.values()),
            test_ids=len(answers),
            repeat_matches=matched,
            repeat_total=len(repeat),
            device=final["device"],
        ),
    )


def assessment():
    rows = results(ROOT)
    complete = all(k in rows for k in VARIANTS)
    release_file = ROOT / "release.json"
    tested = load(release_file) if release_file.exists() else None
    final = rows.get("final")
    completed = ", ".join(n for n in VARIANTS if n in rows) or "нет"
    full = "Ожидается полная оценка A–D."
    if complete:
        selected = choose(ROOT)
        full = f"Максимальный EM на dev у {selected}, {rows[selected]['dev_accuracy']:.2%}."
    fmt = "Файлы появятся после выбора финального адаптера."
    repeat = "Повторный инференс ещё не выполнен."
    if tested:
        fmt = (
            f"Обе выдачи имеют {tested['test_ids']} уникальных id. Разобрано у базы "
            f"{tested['valid_base']}, у финала {tested['valid_final']}."
        )
        repeat = f"На {tested['device']} совпало {tested['repeat_matches']}/{tested['repeat_total']}."
    final_text = "Ожидается финальное обучение."
    if final:
        final_text = (
            f"Выбран {final['variant']}, шаг {final['step']}, EM на dev {final['dev_accuracy']:.2%}."
        )
    errors = "Разбор ожидается." if not tested else "Проверено наличие пяти id реальных ошибок в отчёте."
    bases = " ".join(f"{n} — {rows[n]['dev_accuracy']:.2%}." for n in ("zero", "few") if n in rows)
    words = len(Path("report.md").read_text().split())
    code_status = (f"Финальное обучение и инференс выполнены на {tested['device']}. "
                   "Остаётся независимая проверка публичного адаптера." if tested else
                   "Выполнение на T4 проверяется после финального запуска.")
    report = f"""# Проверка требований ДЗ 3

Снимок по файлам экспериментов. Баллы в таблице — веса критериев. Итоговую оценку ставит преподаватель.

| Баллы | Критерий | Доказательства и оставшиеся проверки |
|---:|---|---|
| 5 | Формат | {fmt} Порог для итоговой модели 475 из 500. |
| 20 | Точность на тесте | Эталоны закрыты. 44% и 62,8% относятся к тесту. |
| 10 | Воспроизводимость | {repeat} На T4 требуется ≥90% совпадений. При меньшем результате под риском и баллы за тест. |
| 5 | Базовые замеры | {bases} Оценка на полном dev через score.py. |
| 20 | Сравнение | Завершены с оценкой dev — {completed}. Нужны минимум три сопоставимых варианта с ресурсами. |
| 10 | Влияние факторов | {full} Проверить A→B, B→C и C→D в report.md. |
| 5 | Код | Версии курса сохранены. {code_status} |
| 5 | Конфигурация и промпт | {final_text} Шаблон и маскирование описаны в отчёте. |
| 8 | Таблица и выводы | {len(rows)} строк измерений. Сверить experiments.csv, diagnostics.csv и текст. |
| 8 | Разбор ошибок | {errors} Вручную оценить объяснения и предлагаемые исправления. |
| 4 | Ресурсы и ИИ | В отчёте {words} слов из 1 500. Указаны метод измерения и участие Codex. |

Если точность на закрытом наборе ниже тестовой более чем на 10 п.п., применяется результат закрытого набора.
До сдачи заполните ФИО и группу, проверьте публичную ссылку на адаптер после разрешённой публикации, проверьте запуск по опубликованному id и последний коммит до дедлайна. Секреты, данные и базовые веса исключаются из репозитория.
"""
    save("GRADING.md", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["selection", "release", "status"])
    args = parser.parse_args()
    if args.stage != "status":
        best = selection()
        if args.stage == "release":
            release(best)
    assessment()
