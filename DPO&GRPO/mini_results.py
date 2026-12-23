"""Сверка коротких экспериментов MPS. Не смешивает результаты с основным запуском."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

from score import compare, score
from verify import read, check


def summarize_mini(csv, colab):
    source = Path("pilots")
    if not (source / "mini_pairs.json").exists():
        return ""
    outputs = [source / f"mini_{method}.jsonl" for method in ("dpo","grpo")]
    # Публикуем только общий префикс двух отдельно сохранённых выдач.
    progress = [Path("work/mini") / f"dev_{method}.jsonl" for method in ("dpo","grpo")]
    if all(path.exists() for path in progress):
        current = [read(path) for path in progress]
        shared = min(map(len,current))
        if shared >= 16:
            for target, data in zip(outputs,current):
                if target.exists() and len(read(target)) > shared:
                    continue
                check(data[:shared], read("data/dev.jsonl")[:shared])
                target.write_text("".join(json.dumps(r, ensure_ascii=False)+"\n" for r in data[:shared]))
    n = min(len(read(path)) if path.exists() else 16 for path in outputs)
    refs = read("data/dev.jsonl")[:n]
    base = read(source/"mps.jsonl")[:n]
    if len(base) != n:
        raise ValueError("Не хватает базовых ответов на сравниваемой выборке")
    samples = read(source/"mini_samples.jsonl")
    pairs = json.loads((source/"mini_pairs.json").read_text())
    assert len(samples) == 4 and all(len(s["texts"]) == 4 for s in samples)
    assert set(pairs["scores"]) == {s["id"] for s in samples}
    assert sum(len(set(v)) == 2 for v in pairs["scores"].values()) == pairs["pairs"]
    lines = ["## Короткое сравнение на M1", "",
             "Это отдельный опыт с тем же промптом. Из исходных 24 задач исключён пример tr_1906, затем выбраны четыре самых коротких условия. На каждое отведено четыре попытки длиной до 112 токенов. "
             f"Для оценки использованы первые {n} задач dev и общий лимит 160. "
             "Веса базы FP16, LoRA ранга 8 и α = 16 затрагивает q_proj и v_proj в блоках 15, 19, 23. "
             "Микробатч равен 1. В DPO β = 0,1 и lr = 0,0002, в GRPO β = 0 и lr = 0,0001. Накопление для GRPO равно 8.", "",
             f"Сбор 16 генераций занял {pairs['seconds']:.1f} с. Получено пар — {pairs['pairs']}. "
             f"Число верных в группах базы в порядке отбора — {', '.join(str(int(sum(v))) for v in pairs['scores'].values())}.", ""]
    predictions = {"base": score(base, refs)}
    base_format = check(base, refs)
    base_avg = mean(r["tokens"] for r in base)
    all_rows = {"base":base}
    if n > 16:
        csv.append(f"mini_base_dev{n},base,0,0,{predictions['base']['accuracy']:.8f},{base_avg:.5f}")
    table = ["| Модель | Генерации train | Минуты с генерацией | Dev, верно | Формат | Токены |",
             "|---|---:|---:|---:|---:|---:|",
             f"| База | 0 | 0 | {sum(predictions['base']['correct'].values())}/{n} | {base_format:.2%} | {base_avg:.2f} |"]
    for name in ["dpo","grpo"]:
        path = source / f"mini_{name}.json"
        if not path.exists():
            lines.append(f"Подтверждённых результатов {name.upper()} на M1 пока нет.\n")
            continue
        meta = json.loads(path.read_text())
        assert meta["generations"] == 16
        seconds = meta["seconds"] + (pairs["seconds"] if name == "dpo" else 0)
        lines.append(f"{name.upper()} — шагов {meta['steps']}, обучение {meta['seconds']:.1f} с, "
                     f"память драйвера в конце {meta['gib']:.2f} ГиБ, обучаемых параметров {meta['trainable']}. "
                     f"Ненулевых элементов в матрицах B после обучения — {meta['nonzero_B']}.")
        if name == "grpo":
            hist = meta["rewards"]
            assert Counter(i for h in hist for i in h["ids"]) == Counter({r["id"]:4 for r in samples})
            rewards = [mean(h["rewards"]) for h in hist]
            assert len(rewards) == 2
            lines.append(f"Средняя награда по шагам — {rewards[0]:.3f} и {rewards[1]:.3f}. "
                         "Две точки не позволяют установить тенденцию.")
            if not colab:
                Path("reward_history.csv").write_text("step,reward\n" + "".join(
                    f"{i},{v}\n" for i,v in enumerate(rewards, start=1)))
                lines.append("\n![Награда GRPO на M1](reward_curve.png)")
        predfile = path.with_suffix(".jsonl")
        fields = [f"mini_{name}_dev{n}", name, "16", f"{seconds/60:.5f}"]
        if predfile.exists():
            rows = read(predfile)[:n]
            all_rows[name] = rows
            share = check(rows, refs)
            sc = score(rows, refs)
            predictions[name] = sc
            avg = mean(r["tokens"] for r in rows)
            fields.extend([f"{sc['accuracy']:.8f}", f"{avg:.5f}"])
            table.append(f"| {name.upper()} | 16 | {seconds/60:.2f} | {sum(sc['correct'].values())}/{n} | {share:.2%} | {avg:.2f} |")
            bare = [r for r in rows if r["answer"] is not None and not r["text"].split("####")[0].strip()]
            lines.append(f"На dev ответов без решения перед маркером — {len(bare)} из {n}.")
        else:
            fields[0] = f"mini_{name}_pending"
            fields.extend(["",""])
            lines.append("Оценки на dev для этого адаптера пока нет.")
        csv.append(",".join(fields))
        lines.append("")
    if "grpo" in predictions and "dpo" in predictions:
        lines.extend(table + [""])
        delta = compare(predictions["grpo"], predictions["dpo"])
        mixed = sum(len(set(h["rewards"][i:i+4]))>1 for h in hist for i in (0,4))
        lines.append(f"При одинаковом числе генераций DPO получил {pairs['pairs']} пары, а GRPO — {mixed} группы с разными наградами. Однородные группы дали нулевое преимущество. Время DPO включает сбор пар.\n")
        for name in ["dpo","grpo"]:
            diff = compare(predictions[name], predictions["base"])
            lines.append(f"{name.upper()} относительно базы — {100*diff['delta']:+.2f} п.п., p = {diff['p_value']:.4g} по точному тесту Макнемара.")
        if n >= 48 and not predictions["base"]["correct"]["d_0048"] and predictions["dpo"]["correct"]["d_0048"]:
            lines.append("В d_0048 база учла только одну сторону одеяла и получила 12. DPO сложил 16 + 16 и вычислил 75% от 32, получив верное число 24. Преимущество на одной задаче само по себе не доказывает перенос на новые условия.\n")
        lines.append(f"При равном бюджете 16 генераций разница GRPO − DPO составляет {100*delta['delta']:+.2f} п.п. "
                     f"Только GRPO решил {delta['only_new']}, только DPO решил {delta['only_base']}, p = {delta['p_value']:.4g}. "
                     f"Одна задача меняет оценку на {100/n:.2f} п.п. Для обобщения на полный dev выборка слишком мала.")
        same = sum(a["text"] == b["text"] for a,b in zip(all_rows["dpo"],all_rows["grpo"]))
        lines.append(f"\nПри разных весах совпали тексты DPO и GRPO на {same} из {n} задач. Малые обновления весов могут изменить вероятности без смены наиболее вероятного токена.")
        if n>16:
            held = [sum(score(all_rows[k][16:],refs[16:])["correct"].values()) for k in ("base","dpo","grpo")]
            lines.append(f"На {n-16} задачах вне пробы промпта верных ответов у базы, DPO и GRPO соответственно {held[0]}, {held[1]} и {held[2]}.")
    return "\n".join(lines)+"\n\n"


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    hist = json.loads(Path("pilots/mini_grpo.json").read_text())["rewards"]
    xs = [h["step"] for h in hist]
    ys = [mean(h["rewards"]) for h in hist]
    fig, ax = plt.subplots(figsize=(6,3))
    ax.plot(xs,ys,"o-",color="#126c7a",lw=2)
    ax.set(xlabel="Шаг GRPO", ylabel="Средняя награда", ylim=(-.04,1.04), xticks=xs,
           title="Qwen3.5-0.8B · 8 решений на шаг · M1")
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig("pilots/mini_curve.png",dpi=150)
    plt.close(fig)
    if not Path("work/colab/metrics.json").exists():
        Path("reward_curve.png").write_bytes(Path("pilots/mini_curve.png").read_bytes())


if __name__ == "__main__":
    plot()
