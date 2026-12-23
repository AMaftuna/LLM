"""Отдельная сводка предварительных опытов на Apple M1."""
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
    # Локальные пробы не должны перезаписывать результаты основного эксперимента.
    rows, _ = offline()
    summarize_mini(rows, True)
    header = "name,method,generations,train_minutes,dev_accuracy,mean_answer_tokens"
    Path("pilots/experiments.csv").write_text("\n".join([header]+rows)+"\n")


if __name__ == "__main__":
    render()
