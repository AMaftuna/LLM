"""Сводка по фактически сохранённым данным. Не дополняет пропуски нулями."""
import json
from pathlib import Path
from statistics import mean

from predict import read, save
from score import ANSWER_RE, compare, score


def load_json(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else {}


def curve():
    history = load_json("work/rewards.json")
    if not history:
        return []
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    xs = [h["step"] for h in history]
    ys = [mean(h["rewards"]) for h in history]
    save("reward_history.csv", "step,reward\n" + "".join(f"{x},{y}\n" for x,y in zip(xs,ys)))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.plot(xs, ys, "o-", color="#126c7a")
    ax.set(xlabel="Шаг GRPO", ylabel="Средняя награда", ylim=(-.04, 1.04), xticks=xs)
    ax.grid(alpha=.22)
    fig.tight_layout()
    fig.savefig("reward_curve.png", dpi=150)
    plt.close(fig)
    return ys


def summarize():
    refs = read("data/dev.jsonl")
    pairs = load_json("work/pairs.json")
    names = ["base", "dpo", "grpo", "dpo_beta"]
    out = {}
    csv = ["name,method,generations,train_minutes,dev_accuracy,mean_answer_tokens"]
    lines = ["# ДЗ 4. Сравнение DPO и GRPO", "", "## Измерения", "",
             "| Прогон | dev, n | Точность | Токены | Формат | Обучение, мин | Пик GPU, ГиБ |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    predictions = {}
    notes = []
    for name in names:
        meta = load_json(f"work/{name}.json")
        p = Path(f"work/dev_{name}.jsonl")
        if not p.exists() and not meta:
            continue
        rows = read(p) if p.exists() else []
        n = len(rows)
        minutes = (meta.get("seconds", 0) + (pairs.get("seconds", 0) if name == "dpo" else 0))/60
        stats = dict(meta, n=n, train_minutes=minutes)
        out[name] = stats
        method = name.split("_")[0]
        fields = [name if n == len(refs) else f"{name}_dev{n}", method,
                  str(meta.get("generations", 0)), f"{minutes:.5f}"]
        if not n:
            csv.append(",".join(fields + ["", ""]))
            notes.append(f"{name} обучен, оценка ожидается.")
            continue
        predictions[name] = rows
        sc = score(rows, refs[:n])
        assert not any(sc[k] for k in ("duplicates","missing","extra_ids","field_mismatch"))
        bare = [r for r in rows if (m := ANSWER_RE.search(r["text"])) and not r["text"][:m.start()].strip()]
        repeated = sum(len(ANSWER_RE.findall(r["text"])) > 1 for r in rows)
        avg = mean(r["tokens"] for r in rows)
        peak = max(meta.get("peak_gib",0), max(r["peak_gib"] for r in rows))
        stats.update(sc, mean_answer_tokens=avg, bare=len(bare), multiple=repeated,
                     inference_seconds=sum(r["seconds"] for r in rows), max_gib=peak)
        csv.append(",".join(fields + [f"{sc['accuracy']:.8f}", f"{avg:.5f}"]))
        lines.append(f"| {name} | {n} | {sc['accuracy']:.2%} | {avg:.2f} | {sc['answer_share']:.2%} | {minutes:.2f} | {peak:.2f} |")
        notes.append(f"{name} — без пояснения {len(bare)} из {n}, из них верны "
                     f"{sum(sc['correct'][r['id']] for r in bare)}, с несколькими маркерами {repeated}. "
                     f"Инференс dev занял {stats['inference_seconds']/60:.2f} мин.")
    lines.extend(["", "Показаны доступные префиксы dev из 300 задач. Длина включает EOS и исключает padding. "
                  "Память измерена через max_memory_allocated. Время DPO включает сбор пар, абляция использует их повторно.", ""])
    if pairs:
        lines.append(f"Собрано {pairs['pairs']} пар из {pairs['generations']} генераций за {pairs['seconds']/60:.2f} мин.")
    for a,b in [("dpo","base"),("grpo","base"),("grpo","dpo"),("dpo_beta","dpo")]:
        if a not in predictions or b not in predictions:
            continue
        n = min(len(predictions[a]), len(predictions[b]))
        diff = compare(*(score(predictions[k][:n], refs[:n]) for k in (a,b)))
        out[a]["vs_"+b] = dict(diff, n=n)
        verdict = "различие значимо на уровне 5%" if diff["p_value"] < .05 else "данных для вывода о различии недостаточно"
        lines += ["", f"{a} относительно {b} на первых {n} задачах — {100*diff['delta']:+.2f} п.п. "
                  f"Только {a} решил {diff['only_new']}, только {b} решил {diff['only_base']}. "
                  f"По точному тесту Макнемара p = {diff['p_value']:.4g}, {verdict}."]
    ys = curve()
    if ys:
        lines += ["", f"За {len(ys)} шагов GRPO средняя награда составила {mean(ys):.3f}. "
                  "Кривая отражает сэмплирование на train. Для оценки переноса используется dev.", "",
                  "![Средняя награда](reward_curve.png)"]
    lines += ["", *[v + "\n" for v in notes]]
    for name in names[:3]:
        path = Path(f"work/test_{name}.jsonl")
        if path.exists():
            rows = read(path)
            share = mean(r["answer"] is not None for r in rows)
            lines.append(f"Test {name} — {len(rows)}/1319, формат {share:.2%}. Точность закрыта.\n")
    for meta in out.values():
        if "hardware" in meta:
            lines.append(f"GPU — {meta['hardware']}, PyTorch {meta['torch']}.")
            break
    lines += ["", Path("analysis.md").read_text()]
    save("report.md", "\n".join(lines))
    save("experiments.csv", "\n".join(csv)+"\n")
    save("metrics.json", json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    summarize()
