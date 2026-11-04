"""tfkp_15_qa.md + corpus.jsonl -> dev_questions.jsonl, dev_gold.jsonl.

python scripts/make_dev_set.py --qa docs/tfkp_15_qa.md --corpus data/corpus.jsonl --out data/

Эталонные источники в md заданы страницами и метками («Теорема 2.1; определение 2.2»,
«формула (5.2)»). Скрипт находит блоки корпуса на этих страницах (±1), где метка
ОПРЕДЕЛЯЕТСЯ или упоминается, и пишет их как допустимый набор ссылок.
Всё, что не нашлось автоматически, печатается как UNRESOLVED; исправления вносятся
не руками в jsonl, а в dev_gold_overrides.json (он применяется этим же скриптом),
чтобы данные оставались воспроизводимыми из кода.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import textnorm  # noqa: E402

CATEGORY = {
    "условия": "условия теорем",
    "сопоставление": "сопоставление и контрпримеры",
    "применение": "короткие вычисления и выводы",
    "недостаточность данных": "недостаточность источника",
}
KIND_WORDS = r"(теорем[а-яё]*|лемм[а-яё]*|следстви[а-яё]*|определени[а-яё]*|замечани[а-яё]*|" \
             r"пример[а-яё]*|утверждени[а-яё]*|формул[а-яё]*)"


def parse_md(md: str) -> list[dict]:
    parts = re.split(r"^## (\d+)\. (.+)$", md, flags=re.M)
    out = []
    for i in range(1, len(parts), 3):
        num, title, body = int(parts[i]), parts[i + 1].strip(), parts[i + 2]
        typ = re.search(r"\*\*Тип:\*\*\s*([^.]+)\.", body).group(1).strip()
        q = re.search(r"\*\*Вопрос\.\*\*\s*(.+?)\n\s*\n", body, re.S).group(1).strip()
        opts = [{"id": m.group(1), "text": m.group(2).strip()}
                for m in re.finditer(r"^- \*\*([A-F])\.\*\*\s*(.+)$", body, re.M)]
        ans_line = re.search(r"\*\*Ответ:\*\*\s*(.+)", body).group(1)
        abstain = "Отказ" in ans_line
        answers = [] if abstain else re.findall(r"\b([A-F])\b", ans_line)
        expl = body.split(ans_line, 1)[1].split("**Источник:**")[0].strip()
        src = re.search(r"\*\*Источник:\*\*\s*(.+)", body).group(1)
        pages = [int(p) for p in re.findall(r"\d+", re.search(r"с\.\s*([\d,\s]+)", src).group(1))]
        labels = []
        for kind, nums in re.findall(KIND_WORDS + r"\s*\(?((?:\d+\.\d+[),;\s]*(?:и\s*)?)+)", src, re.I):
            for n in re.findall(r"\d+\.\d+", nums):
                k = kind.lower()
                tok = (f"ref_eq_{n.replace('.', '_')}" if k.startswith("формул")
                       else textnorm.ref_tokens(f"{kind} {n}"))
                labels += [tok] if isinstance(tok, str) else tok
        out.append({"num": num, "title": title, "type": typ, "question": q, "options": opts,
                    "answers": answers, "abstain": abstain, "rationale": expl, "source": src,
                    "pages": pages, "labels": list(dict.fromkeys(labels))})
    return out


def resolve(item: dict, corpus: list[dict]) -> tuple[list[str], list[str]]:
    pages = set(item["pages"])
    near = [b for b in corpus if b["page"] in pages or b["page"] - 1 in pages]
    found, unresolved = [], []
    for lab in item["labels"]:
        hit = [b["block_id"] for b in near if lab in textnorm.definition_labels(b["text"])]
        if not hit:  # метка не в начале блока — ищем упоминание на тех же страницах
            hit = [b["block_id"] for b in near if b["page"] in pages
                   and lab in textnorm.ref_tokens(b["text"])][:1]
        if hit:
            found.append(hit[0])
        else:
            unresolved.append(lab)
    return list(dict.fromkeys(found)), unresolved


def resolve_anchor(ref: str, corpus: list[dict]) -> str:
    """«b_0123» — как есть; «p12:Наглядный способ» — блок страницы 12, начинающийся с этого текста.
    Якоря переживают пересборку корпуса (block_id при этом могут сдвинуться)."""
    m = re.match(r"p(\d+):(.+)$", ref)
    if not m:
        return ref
    page, prefix = int(m.group(1)), m.group(2).strip()
    hits = [b["block_id"] for b in corpus if b["page"] == page and b["text"].startswith(prefix)]
    if len(hits) != 1:
        sys.exit(f"override-якорь {ref!r}: найдено {len(hits)} блоков")
    return hits[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--overrides", default=str(Path(__file__).resolve().parent.parent
                                               / "dev_gold_overrides.json"))
    a = ap.parse_args()
    corpus = [json.loads(x) for x in open(a.corpus, encoding="utf-8") if x.strip()]
    items = parse_md(Path(a.qa).read_text(encoding="utf-8"))
    ov = json.loads(Path(a.overrides).read_text(encoding="utf-8")) if Path(a.overrides).exists() else {}
    qs, gold = [], []
    for it in items:
        qid = f"q_{it['num']:03d}"
        qs.append({"id": qid, "question": it["question"], "options": it["options"]})
        cits, unres = ([], []) if it["abstain"] else resolve(it, corpus)
        g = {"id": qid, "category": CATEGORY.get(it["type"], it["type"]),
             "answer_ids": it["answers"], "abstain": it["abstain"],
             "citation_sets": [cits] if cits else [], "pages": it["pages"],
             "source": it["source"], "rationale": it["rationale"]}
        if qid in ov:
            g.update({k: v for k, v in ov[qid].items() if not k.startswith("_")})
            g["citation_sets"] = [[resolve_anchor(x, corpus) for x in cs] for cs in g["citation_sets"]]
        gold.append(g)
        status = "OK" if not unres else f"UNRESOLVED {unres}"
        if not it["abstain"] and not g["citation_sets"]:
            status += " EMPTY: нужен override"
        if qid in ov:
            status += " (override)"
        print(f"{qid} p.{it['pages']} labels={it['labels']} -> {g['citation_sets']} {status}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, rows in (("dev_questions.jsonl", qs), ("dev_gold.jsonl", gold)):
        with open(out / name, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"записано {len(qs)} вопросов в {out}")


if __name__ == "__main__":
    main()
