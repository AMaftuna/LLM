"""Измерения на полном dev и отдельная сводка ресурсных пилотов."""

import csv
import json
from collections import Counter
from pathlib import Path

from run_experiments import load, results
from score import norm_value, score
from src.common import compact, read, save

ROOT = Path("runs")
HINT = {
    "Лишний вызов": "Проверить эффект более похожих отвлекающих инструментов при аугментации.",
    "Число вызовов": "Увеличить долю многошаговых запросов из train в батчах и проверить полноту.",
    "Функция": "Добавить в train контрастные пары с близкими описаниями функций.",
    "Тип": "Явно разделить тип и значение по умолчанию в описании параметра.",
    "Значение": "Проверить копирование значений из запроса и долю ошибок на длинных аргументах.",
    "Ключи": "Отдельно обозначать обязательные и необязательные поля в промпте.",
    "Формат": "Сохранить сырой вывод и проверить обрыв по лимиту генерации.",
}


def difference(a, b, path):
    if isinstance(a, dict) and isinstance(b, dict):
        if a.keys() != b.keys():
            return "Ключи", f"У {path} отличаются поля {sorted(a.keys() ^ b.keys())}."
        for k in a:
            if norm_value(a[k]) != norm_value(b[k]):
                return difference(a[k], b[k], f"{path}.{k}")
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return "Значение", f"В {path} ожидалось {len(a)} элементов, получено {len(b)}."
        for i, (x, y) in enumerate(zip(a, b)):
            if norm_value(x) != norm_value(y):
                return difference(x, y, f"{path}[{i}]")
    x, y = norm_value(a)[0], norm_value(b)[0]
    if x != y:
        return "Тип", f"В {path} ожидается {x}, получен {y}."
    return "Значение", f"В {path} отличается значение при совпадающем типе {x}."


def diagnose(e):
    gold, pred = e["expected"], e["got"]
    if pred is None:
        return "Формат", "Не получен разбираемый список вызовов."
    if not gold:
        return "Лишний вызов", f"Модель выбрала {pred[0]['name']}, хотя подходящего инструмента нет."
    if len(pred) != len(gold):
        return "Число вызовов", f"Ожидалось вызовов {len(gold)}, сформировано {len(pred)}."

    def names(calls):
        return Counter(c["name"] for c in calls)

    if names(gold) != names(pred):
        wrong = next(iter(names(pred) - names(gold)))
        missing = next(iter(names(gold) - names(pred)))
        return "Функция", f"Вместо {missing} выбрана {wrong}."
    left = list(pred)
    unmatched = []
    for c in gold:
        same = next(
            (
                p
                for p in left
                if p["name"] == c["name"]
                and norm_value(p.get("arguments", {})) == norm_value(c.get("arguments", {}))
            ),
            None,
        )
        if same is None:
            unmatched.append(c)
        else:
            left.remove(same)
    c = unmatched[0]
    p = next(p for p in left if p["name"] == c["name"])
    return difference(c.get("arguments", {}), p.get("arguments", {}), c["name"])


def error_section():
    path = ROOT / "final/errors.jsonl"
    if not path.exists():
        return "После оценки итогового адаптера здесь появятся запросы, ответы и разбор расхождений."
    errors = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not errors:
        return "В файле оценки нет ошибок."
    groups = {}
    for e in sorted(errors, key=lambda x: len(compact(x))):
        kind, reason = diagnose(e)
        groups.setdefault(kind, []).append((kind, reason, e))
    order = ["Функция", "Значение", "Тип", "Лишний вызов", "Число вызовов", "Ключи", "Формат"]
    selected = [groups[k].pop(0) for k in order if k in groups]
    selected.extend(v for group in groups.values() for v in group)
    paragraphs = []
    for kind, reason, e in selected[:5]:
        paragraphs.append(f"""**{e["id"]} · {kind}.** {e["query"]}

Инструменты — {", ".join(e["tools"])}.<br>
Эталон — `{compact(e["expected"])}`<br>
Модель — `{compact(e["got"])}`

{reason} {HINT[kind]}""")
    return "\n\n".join(paragraphs)


def compare(rows, a, b, text):
    if a not in rows or b not in rows:
        return f"{text} ({a} → {b}) — нужны оба запуска."

    def delta(key):
        return 100 * (rows[b][key] - rows[a][key])

    out = (
        f"{text} ({a} → {b}). Изменение exact match {delta('dev_accuracy'):+.2f} п.п., "
        f"на запросах с инструментом {delta('positive'):+.2f} п.п., без него {delta('negative'):+.2f} п.п."
    )
    if a in ("A", "B", "C") and b in ("B", "C", "D"):
        wrong = []
        for name in (a, b):
            file = ROOT / name / f"dev-{rows[name]['step']}" / "errors.jsonl"
            if file.exists():
                wrong.append({json.loads(line)["id"] for line in file.read_text().splitlines() if line})
            else:
                check = score(read(file.with_name("dev_answers.jsonl")), read("data/dev.jsonl"))
                wrong.append({r["id"] for r in check["details"] if not r["correct"]})
        out += (
            f" Исправлено {len(wrong[0] - wrong[1])} ошибок, появилось {len(wrong[1] - wrong[0])} новых."
        )
    if b == "D":
        out += (
            f" Разница пиков памяти {rows[b]['peak_memory_gb'] - rows[a]['peak_memory_gb']:+.2f} ГБ, "
            f"времени обучения {rows[b]['train_minutes'] - rows[a]['train_minutes']:+.1f} мин."
        )
        if all(rows[n].get("driver_peak_gb") for n in (a, b)):
            delta_driver = rows[b]["driver_peak_gb"] - rows[a]["driver_peak_gb"]
            out += f" Изменение пика драйвера с кэшем {delta_driver:+.2f} ГБ."
        if abs(delta("dev_accuracy")) < 0.34:
            out += " Разница укладывается в один ответ из 300, уверенно судить о пользе NF4 для точности нельзя."
    return out


def render():
    rows = results(ROOT)
    if any(r["n"] != 300 for r in rows.values()):
        raise ValueError("Для отчёта нужен полный dev")
    backend = next((r.get("device", "") for r in rows.values() if r.get("device")), "")
    pilot_note = ""
    if (not backend or backend.startswith("MPS")) and Path("pilot_results.csv").exists():
        with open("pilot_results.csv", encoding="utf8") as file:
            pilots = list(csv.DictReader(file))
        if len(pilots) == 4 and all(p["device"].startswith("MPS") for p in pilots):
            backend = backend or pilots[0]["device"]
            pilot_note = (
                f"На {pilots[0]['device']} выполнены пилоты по 40 примеров (32 исходных и 8 отрицательных). "
                "Время обучения и пик тензоров составили "
                + ", ".join(
                    f"{p['name']} — {float(p['train_minutes']):.2f} мин и "
                    f"{float(p['peak_memory_gb']):.2f} ГБ"
                    for p in pilots
                )
                + ". Эти замеры использованы для планирования ресурсов. Выбор варианта зависит от полного dev."
            )
    micro = "до четырёх записей и 2 048 позиций"
    memory = "На CUDA используется max_memory_allocated."
    if backend.startswith("MPS"):
        micro = "одна или две записи с целевым бюджетом 768 позиций. Более длинные записи идут по одной. На MPS применён пересчёт активаций"
        memory = (
            "На Apple M1 измерен максимальный наблюдаемый объём тензоров MPS. "
            "Счётчики опрашиваются каждые 50 мс, краткие пики могут быть пропущены. "
            "Отдельный пик драйвера с кэшем указан в diagnostics.csv. "
            "В A после неконечной нормы градиентов восстановлено состояние шага 30. "
            "Время отражает сохранённые шаги и исключает потерянные при сбое повторы."
        )
        fallback = []
        for name in rows:
            path = ROOT / name / "log.jsonl"
            if not path.exists():
                continue
            events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            by_step = {r["step"]: r for r in events}
            replay = [r for r in by_step.values() if r.get("backward_mode") == "cpu_fp32"]
            if replay:
                rss = max(r["rss_max_native"] for r in replay) / 1e9
                fallback.append(f"{name} — {len(replay)} из {len(by_step)}, пик RSS {rss:.2f} ГБ")
        if fallback:
            memory += (
                " Для устойчивости отдельные шаги пересчитаны в FP32 на CPU в том же порядке "
                "и с тем же размером батча (" + ", ".join(fallback) + "). Это влияет на время "
                "и численную траекторию. RSS и память Metal не суммируются."
            )
    elif backend.startswith("CPU"):
        micro = "одна запись"
        memory = "На CPU используется пиковая резидентная память процесса."
    final_cfg = ROOT / "final/train.json"
    if backend.startswith("MPS") and "final" in rows and final_cfg.exists():
        cfg = load(final_cfg)["config"]
        if cfg.get("backend") == "cuda":
            micro += (
                f". Для финала на {cfg['device']} использовано до {cfg['micro_max']} записей "
                f"и до {cfg['micro_tokens']} позиций на микробатч с FP16 autocast и GradScaler"
            )
            memory += (
                " Для final приведён пик выделенной памяти CUDA по max_memory_allocated. "
                "Финал обучался заново, без переноса оптимизатора с MPS. "
                "Время и память разных устройств напрямую несопоставимы."
            )
    table = [
        "|Опыт|Параметры|Мин|ГБ|EM|Имена|Есть|Нет|Формат|",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, r in rows.items():
        peak = "—" if r["peak_memory_gb"] is None else f"{r['peak_memory_gb']:.2f}"
        table.append(
            f"|{k}|{r['trainable_params']}|{r['train_minutes']:.1f}|{peak}|"
            + "|".join(
                f"{r[f]:.1%}"
                for f in ("dev_accuracy", "name_accuracy", "positive", "negative", "valid_share")
            )
            + "|"
        )
    summary = "Выбор отложен до завершения A–D и полного обучения."
    if set("ABCD").issubset(rows):
        from run_experiments import choose

        best = choose(ROOT)
        summary = f"По полному dev выбран {best} ({rows[best]['dev_accuracy']:.2%}). Итоговая оценка ожидается."
    conclusion = "После финального обучения нужно сравнить две контрольные точки на dev."
    if "final" in rows:
        f = rows["final"]
        check = score(read(ROOT / "final/dev_answers.jsonl"), read("data/dev.jsonl"))
        if check["accuracy"] != f["dev_accuracy"]:
            raise ValueError("Несогласованные результаты final")
        choices = load(ROOT / "final/checkpoints.json")
        summary = (
            f"После обучения на подвыборке вариант {f['variant']} получил "
            f"{rows[f['variant']]['dev_accuracy']:.2%} на dev, максимальный EM среди A–D. "
            "При равенстве учитываются число параметров и затем память. "
            "После нового запуска от исходной Qwen на полном train получены результаты по контрольным точкам — "
            + ", ".join(f"шаг {c['step']} — {c['dev_accuracy']:.2%}" for c in choices)
            + f". Сохранён шаг {f['step']}. Весь прогон занял {choices[-1]['train_minutes']:.1f} мин, "
            + f"пик {choices[-1]['peak_memory_gb']:.2f} ГБ на {f['device']}."
        )
        conclusion = (
            f"На dev итоговый EM равен {f['dev_accuracy']:.2%}. "
            f"Разрыв с точностью по именам составляет {100 * (f['name_accuracy'] - f['dev_accuracy']):.2f} п.п. "
            "Эти случаи имеют верный набор имён, но отличаются аргументы."
        )
        if "zero" in rows:
            conclusion += " " + compare(rows, "zero", "final", "Эффект дообучения")
    comparisons = [
        compare(rows, "zero", "few", "Три демонстрации"),
        compare(rows, "A", "B", "Удвоение ранга с постоянным α/r"),
        compare(rows, "B", "C", "Подключение MLP"),
        compare(rows, "C", "D", "Квантизация NF4"),
    ]
    if "C_plain" in rows:
        comparisons.append(
            compare(rows, "C_plain", "C", "Добавление отрицательных примеров при одной эпохе")
            + " При этом число шагов также выросло."
        )
    status = (
        ""
        if all(n in rows for n in ("zero", "few", "A", "B", "C", "D", "final"))
        else ("**Черновик. Полная серия замеров ещё не завершена.**\n")
    )
    return f"""# Вызов инструментов с Qwen3.5-0.8B

{status}
## Задача и данные

Модель должна вернуть список функций с типизированными аргументами или пустой массив. Официальный score.py сравнивает мультимножества вызовов. Порядок ключей не важен, порядок элементов внутри аргумента-списка важен. Числа 1 и 1.0 эквивалентны, строки и логические значения отличаются от чисел. Неразобранный ответ получает ноль.

В train 5 000 запросов. Один, два и три вызова нужны соответственно в 2 284, 2 253 и 463 случаях. В dev 300 запросов, из них 60 без подходящей функции. Дубликатов запросов и пересечений train с dev не обнаружено. Среди аргументов train есть 929 списков и 52 объекта. Простого извлечения строк недостаточно.

## Промпт и обучение

Системная инструкция на английском задаёт массив объектов `name` и `arguments`, допускает повторы и требует `[]`, если инструмент не подходит. Список функций с исходными параметрами передаётся как компактный JSON перед запросом. Обычная текстовая генерация сохраняет JSON-типы. Режим рассуждений выключен. Для few-shot выбраны tr_1753, tr_0001 без time_zone_api и tr_3523. Они показывают один вызов, отказ и два вызова.

Все положительные примеры сохранены. Из четверти запросов удалены все требуемые функции. Список восстановлен до исходной длины инструментами из той же обучающей выборки. Исключены совпадения имён и пересечения значимых слов с запросом или описаниями удалённых функций. Фильтр может пропустить синонимы. Получено 1 250 отрицательных примеров из 6 250. В исходном train таких ответов нет.

Медиана полной длины train равна 378 токенам, максимум 977. После добавления отрицательных примеров предел 1 024 позволяет сохранить ответы целиком. Loss считается по ответу и EOS. За шаг обрабатывается 16 примеров с накоплением градиента, микробатч — {micro}. Используются AdamW, пик LR 0,0002, разогрев 3%, косинусное снижение, ограничение нормы 1 и dropout 0,05.

## Сравнение на dev

В A и B адаптированы 114 проекций обоих механизмов внимания, включая in_proj_a и in_proj_b. Ранги 8 и 16, α равна 16 и 32 соответственно. В C дополнительно обучаются адаптеры 72 матриц MLP. D повторяет C с NF4 и двойной квантизацией. Базовые веса заморожены. Для A–D взяты одинаковые 1 000 записей train и 250 отрицательных, seed 42, одна эпоха, 79 шагов. Генерация жадная.

{chr(10).join(table) if rows else "Таблица будет построена по результатам полных запусков."}

Для базовых моделей указан пик инференса, для адаптеров — обучения до выбранного шага. Время в таблице относится к обучению. {memory} «Есть» и «Нет» показывают EM по наличию подходящей функции. «Формат» — доля ответов, принятых парсером метрики.

{(chr(10) * 2).join(comparisons)}

## Выбор модели и ресурсы

{pilot_note}

{summary}

## Ошибки на dev

{error_section()}

## Ограничения и выводы

{conclusion} Повторный выбор по dev может завышать оценку. Один seed не показывает разброс результатов. Эталоны test закрыты, сопоставлять dev с тестовыми числами преподавателей напрямую нельзя.

## Помощь ИИ

OpenAI Codex помог изучить условие и данные, разработать код, тесты, промпт и процедуру экспериментов, подготовить текст и автоматический разбор расхождений.
"""


if __name__ == "__main__":
    report = render()
    if len(report.split()) > 1500:
        raise ValueError("Нужно сократить отчёт до 1500 слов")
    save("report.md", report)
    print("Слов в отчёте", len(report.split()))
    from verify_series import assessment

    assessment()
