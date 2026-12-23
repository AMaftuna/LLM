"""Офлайн-сводка M1 и объединение с результатами Colab без смешения устройств."""
import json
from pathlib import Path
from statistics import mean

from mini_results import summarize_mini
from score import ANSWER_RE, compare, score
from verify import check, read


def offline():
    refs = read("data/dev.jsonl")
    csv = []
    summaries = {}
    jobs = [("equations", Path("pilots/equations.jsonl")), ("steps", Path("pilots/steps.jsonl"))]
    if Path("work/mps_dev.jsonl").exists():
        jobs.append(("mps", Path("work/mps_dev.jsonl")))
    elif Path("pilots/mps.jsonl").exists():
        jobs.append(("mps", Path("pilots/mps.jsonl")))
    if Path("pilots/limit80.jsonl").exists():
        jobs.append(("limit80", Path("pilots/limit80.jsonl")))
    for name, path in jobs:
        rows = read(path)
        share = check(rows, refs, prefix=True)
        n = len(rows)
        evals = score(rows, refs[:n])
        avg = mean(r["tokens"] for r in rows)
        correct = sum(evals["correct"].values())
        bare = [r["id"] for r in rows if (m := ANSWER_RE.search(r["text"])) and not r["text"][:m.start()].strip()]
        repeated = [r["id"] for r in rows if len(ANSWER_RE.findall(r["text"])) > 1]
        copies = [r["id"] for r in rows if "James pays 200 - 50 = 150" in r["text"]]
        summaries[name] = dict(n=n, correct=correct, mean_tokens=avg, format_share=share,
                               bare=bare, multiple=repeated, copies=copies,
                               bare_correct=sum(evals["correct"][k] for k in bare))
        csv.append(f"{name}_dev{n},base,0,0,{correct/n:.8f},{avg:.5f}")
        if name == "limit80":
            full = read("pilots/mps.jsonl")[:n]
            long_score = score(full, refs[:n])
            diff = compare(long_score, evals)
            summaries[name]["vs_long"] = diff
            summaries[name]["lost"] = [r["id"] for r in rows
                                       if evals["correct"][r["id"]] and not long_score["correct"][r["id"]]]
        if name == "mps":
            elapsed = 47.799044132232666 + sum(r["seconds"] for r in rows[16:]) if "seconds" not in rows[0] else sum(r["seconds"] for r in rows)
            peak = max(r.get("driver_bytes", 0) for r in rows)/2**30
            summaries[name].update(seconds=elapsed, max_sampled_driver_gib=peak)
            if path != Path("pilots/mps.jsonl"):
                Path("pilots/mps.jsonl").write_text("".join(
                    json.dumps(r, ensure_ascii=False)+"\n" for r in rows))
            if n == len(refs):
                Path("dev_answers_mps.jsonl").write_text("".join(
                    json.dumps({k:r[k] for k in ("id","text","answer")}, ensure_ascii=False)+"\n"
                    for r in rows))
    Path("pilots/metrics.json").write_text(json.dumps(summaries, indent=2)+"\n")
    return csv, summaries


def render():
    rows, summaries = offline()
    m = summaries.get("mps")
    extra = ""
    if m:
        extra = f"""## Базовая модель на Apple M1

На dev (обработано {m['n']} из 300) получено **{m['correct']}/{m['n']} ({m['correct']/m['n']:.2%})**, средняя длина {m['mean_tokens']:.2f} токена с EOS без padding. Доля распознаваемых ответов {m['format_share']:.2%}. Генерация заняла {m['seconds']/60:.2f} мин без загрузки модели. Наибольшее наблюдение памяти драйвера Metal после батча составило {m['max_sampled_driver_gib']:.2f} ГиБ. Кратковременный пик внутри батча мог быть выше.

Ответов без пояснения до первого числового маркера было {len(m['bare'])}, среди них верных {m['bare_correct']}. Ответов с несколькими числовыми маркерами — {len(m['multiple'])}. Число ответов с фразой «James pays 200 - 50 = 150» из примера — {len(m['copies'])}. В d_0020 модель воспроизвела её в задаче про кексы, за что получила ноль вместо единицы. Правильный ответ равен 28. Пример помогает показать формат, но может отвлекать от условия.
"""
    short = summaries.get("limit80")
    if short:
        diff = short["vs_long"]
        n = short["n"]
        extra += f"""
## Абляция лимита длины

На одних и тех же {n} задачах сравниваются лимиты 80 и 160. Жадное декодирование позволяет использовать префикс уже полученной последовательности. Для обрезанных ответов проверены обратимость токенизации и длина с учётом возможного EOS. Отдельного прогона модели для короткого лимита не было.

При 80 токенах распознано {short['format_share']:.2%} ответов, верно {short['correct']}/{n} ({short['correct']/n:.2%}), средняя длина {short['mean_tokens']:.2f}. Только при лимите 160 решено {diff['only_new']}, только при 80 — {diff['only_base']}. Разница {100*diff['delta']:+.2f} п.п., точный двусторонний тест Макнемара даёт p = {diff['p_value']:.3g}. Лимит 80 часто обрывает решение до итогового маркера. Увеличение лимита даёт модели возможность закончить ответ, но само по себе не гарантирует правильность арифметики. В d_0004 короткий префикс заканчивается на «#### 94» и получает единицу. При продолжении появляется «#### 9400» и награда падает до нуля. Наличие правильного числа в префиксе здесь случайно.
"""
    source = Path("work/colab")
    head = "name,method,generations,train_minutes,dev_accuracy,mean_answer_tokens"
    if (source/"experiments.csv").is_file():
        gpu = (source/"experiments.csv").read_text().strip().splitlines()
        assert gpu[0] == head
        rows += gpu[1:]
        report = (source/"report.md").read_text().split("## Дизайн эксперимента")[0]
    else:
        report = """# ДЗ 4. DPO и GRPO

На момент этой сводки доступны только результаты инференса базы на Apple M1. Измерений для обученных адаптеров и закрытого теста здесь нет. Настройки ниже описывают план запуска на T4. По результатам пилотов нельзя судить о преимуществе DPO или GRPO.

"""
    mini = summarize_mini(rows, (source/"metrics.json").is_file() and "grpo" in json.loads((source/"metrics.json").read_text()))
    if mini and not (source/"experiments.csv").is_file():
        report = "# ДЗ 4. DPO и GRPO\n\nВ таблице представлены локальные прогоны на Apple M1. Основной запуск на T4 и три полные тестовые выдачи пока не подтверждены.\n\n"
    extra += "\n"+mini
    Path("experiments.csv").write_text("\n".join([head]+rows)+"\n")
    Path("report.md").write_text(report + extra + "\n" + Path("analysis.md").read_text().replace("## Дизайн эксперимента","## Настройки основного эксперимента на T4"))


if __name__ == "__main__":
    render()
