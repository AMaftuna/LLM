"""Ответы на вопросы.

python predict.py --index ./index --questions q.jsonl --output answers.jsonl \
                  --trace trace.jsonl --config config.json [--preset NAME]

Режимы (cfg.llm.mode):
  no_context — модель без контекста (1 вызов);
  single     — один поиск + один вызов LLM;
  final      — итоговая система: поиск по вопросу и вариантам, rerank, ссылки,
               адаптивный повторный поиск по запросу модели (need_search).
Решения адаптивного цикла пишутся в <trace>.debug.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from common import TokenCounter, load_config, read_jsonl, write_jsonl

# во время ответов сеть разрешена только для LLM endpoint: веса берём из кэша индекса
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import prompts  # noqa: E402
from llm import BudgetExceeded, LLMClient, QuestionBudget  # noqa: E402


class Pipeline:
    def __init__(self, index_dir: str, cfg: dict):
        self.cfg = cfg
        self.mode = cfg["llm"]["mode"]
        self.counter = TokenCounter(index_dir)
        self.llm = LLMClient(cfg, self.counter)
        self.retriever = None
        if self.mode != "no_context":
            from retriever import Retriever
            self.retriever = Retriever(index_dir, cfg)

    # ------------------------------------------------------------------ #
    def build_fragments(self, chosen: list[int], q: dict, system: str, note: str,
                        out_reserve: int) -> tuple[list[str], list[str]]:
        """Добавляем блоки по приоритету, пока помещаемся в бюджет контекста."""
        c = self.cfg["context"]
        lim = self.cfg["limits"]
        base = self.counter.count_messages([
            {"role": "system", "content": system},
            {"role": "user", "content": prompts.user_message(q, [], note)}])
        budget = min(c["max_context_tokens"],
                     lim["max_request_total"] - out_reserve - base - self.cfg["llm"]["token_margin"])
        frags, ids, used = [], [], 0
        for i in chosen:
            b = self.retriever.blocks[i]
            text = b["text"][: c["max_block_chars"]]
            f = prompts.format_fragment(b, text)
            n = self.counter.count(f) + 2
            if used + n > budget:
                continue  # пробуем следующий (он может быть короче)
            frags.append((i, f))
            ids.append(b["block_id"])
            used += n
        # в промпте — в порядке книги: так модель видит теорему и её продолжение подряд
        frags.sort(key=lambda x: x[0])
        return [f for _, f in frags], ids

    def call(self, qid: str, system: str, user: str, budget: QuestionBudget, log: list) -> dict | None:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        try:
            r = self.llm.chat(qid, msgs, budget)
        except BudgetExceeded as e:
            log.append({"event": "skip_call_budget", "detail": str(e)})
            return None
        except Exception as e:  # noqa: BLE001
            log.append({"event": "llm_error", "detail": repr(e)[:300]})
            return None
        parsed = prompts.parse_answer(r["text"])
        log.append({"event": "llm_call", "in": r["in"], "out": r["out"], "finish": r["finish"],
                    "parsed": parsed is not None, "raw": r["text"][-1500:]})
        return parsed

    # ------------------------------------------------------------------ #
    def answer(self, q: dict) -> tuple[dict, dict, dict]:
        t0 = time.time()
        qid = q["id"]
        budget = QuestionBudget(self.cfg["limits"])
        log: list[dict] = []
        shown: list[str] = []
        parsed = None
        out_reserve = self.cfg["llm"]["max_tokens_per_call"]

        if self.mode == "no_context":
            parsed = self.call(qid, prompts.SYSTEM_NO_CONTEXT, prompts.user_message(q, None),
                               budget, log)
        else:
            r = self.cfg["retrieval"]
            ranked, dbg = self.retriever.search(q["question"], q["options"])
            log.append({"event": "search", "round": 1, **dbg})
            chosen = self.retriever.expand(ranked, r["ctx_blocks"])
            final_only = self.mode == "single" or not self.cfg["llm"].get("second_pass", False)
            note = prompts.FINAL_NOTE if final_only else ""
            system = prompts.SYSTEM_BASELINE if self.mode == "single" else prompts.SYSTEM_RAG
            frags, ids = self.build_fragments(chosen, q, system, note, out_reserve)
            shown += ids
            user = prompts.user_message(q, frags, note)
            parsed = self.call(qid, system, user, budget, log)

            if self.mode == "final":
                # решение 1: ответ не разобран -> одна повторная попытка с тем же контекстом
                if parsed is None and self.cfg["llm"].get("repair_on_parse_fail") and budget.can_call():
                    log.append({"event": "decision", "action": "repair",
                                "reason": "ответ модели не разобран как JSON"})
                    parsed = self.call(qid, prompts.SYSTEM_RAG,
                                       prompts.user_message(q, frags, prompts.REPAIR_NOTE + prompts.FINAL_NOTE),
                                       budget, log)
                # решение 2: модель сообщила, что во фрагментах нет нужной теоремы -> повторный поиск
                need = (parsed or {}).get("need_search", "") if parsed else ""
                if parsed and isinstance(need, str) and need.strip() \
                        and self.cfg["llm"].get("second_pass") and budget.can_call():
                    log.append({"event": "decision", "action": "re_search", "query": need,
                                "reason": "модель запросила недостающий фрагмент"})
                    excl = {self.retriever.id2idx[b] for b in ids}
                    ranked2, dbg2 = self.retriever.search(q["question"], q["options"],
                                                          extra_query=need, exclude=excl)
                    log.append({"event": "search", "round": 2, **dbg2})
                    keep = [self.retriever.id2idx[b] for b in ids][: r["keep_after_research"]]
                    # приоритет: лучшие старые, затем новые
                    old_rank = [i for i in chosen if i in set(keep)]
                    chosen2 = old_rank + ranked2[: r["new_after_research"]]
                    frags2, ids2 = self.build_fragments(chosen2, q, prompts.SYSTEM_RAG,
                                                        prompts.FINAL_NOTE, out_reserve)
                    p2 = self.call(qid, prompts.SYSTEM_RAG,
                                   prompts.user_message(q, frags2, prompts.FINAL_NOTE), budget, log)
                    shown += [x for x in ids2 if x not in shown]
                    if p2 is not None:
                        parsed = p2
                        ids = ids2
                    else:
                        log.append({"event": "decision", "action": "keep_first_answer",
                                    "reason": "второй ответ не получен"})
                elif parsed is not None:
                    log.append({"event": "decision", "action": "stop",
                                "reason": "need_search пуст — фрагментов достаточно"})

        rec = self.postprocess(q, parsed, shown)
        trace = {"id": qid, "llm_calls": budget.calls, "input_tokens": budget.inp,
                 "output_tokens": budget.out, "elapsed_ms": int((time.time() - t0) * 1000),
                 "retrieved_block_ids": shown}
        return rec, trace, {"id": qid, "log": log}

    # ------------------------------------------------------------------ #
    def postprocess(self, q: dict, p: dict | None, shown: list[str]) -> dict:
        valid = [o["id"] for o in q["options"]]
        max_cit = self.cfg["context"]["max_citations"]
        if p is None:
            return {"id": q["id"], "answer_ids": [], "abstain": True,
                    "rationale": "Не удалось получить обоснованный ответ по найденным фрагментам.",
                    "citations": []}
        ans = []
        raw_ans = p.get("answer_ids") or []
        if isinstance(raw_ans, str):
            raw_ans = [raw_ans]
        for a in raw_ans:
            a = str(a).strip().strip(".")
            if a not in valid and a.upper() in valid:
                a = a.upper()
            if a in valid and a not in ans:
                ans.append(a)
        abstain = bool(p.get("abstain")) or not ans
        rationale = str(p.get("rationale") or "").strip()
        if self.mode == "no_context":
            return {"id": q["id"], "answer_ids": [] if abstain else ans, "abstain": abstain,
                    "rationale": (rationale or "—")[:1200], "citations": []}
        if abstain:
            if not rationale:
                rationale = "Данных вопроса недостаточно для однозначного ответа."
            return {"id": q["id"], "answer_ids": [], "abstain": True,
                    "rationale": rationale[:1200], "citations": []}
        cits = []
        for c in p.get("citations") or []:
            c = str(c).strip().strip("[]")
            if c in shown and c not in cits:
                cits.append(c)
        cits = cits[:max_cit]
        if not cits and shown:
            cits = [shown[0]]  # лучший по рангу блок
        if not rationale:
            rationale = "Ответ следует из процитированных фрагментов."
        return {"id": q["id"], "answer_ids": ans, "abstain": False,
                "rationale": rationale[:1200], "citations": cits}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--questions", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--trace", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--preset", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.preset)
    pipe = Pipeline(args.index, cfg)
    questions = read_jsonl(args.questions)
    answers, traces, debug = [], [], []
    for n, q in enumerate(questions, 1):
        try:
            rec, tr, dbg = pipe.answer(q)
        except Exception as e:  # noqa: BLE001 — запись должна быть для каждого id
            rec = {"id": q["id"], "answer_ids": [], "abstain": True,
                   "rationale": "Внутренняя ошибка обработки вопроса.", "citations": []}
            tr = {"id": q["id"], "llm_calls": 0, "input_tokens": 0, "output_tokens": 0,
                  "elapsed_ms": 0, "retrieved_block_ids": []}
            dbg = {"id": q["id"], "log": [{"event": "exception", "detail": repr(e)[:500]}]}
        answers.append(rec)
        traces.append(tr)
        debug.append(dbg)
        print(f"[{n}/{len(questions)}] {q['id']}: {rec['answer_ids'] or 'ABSTAIN'} "
              f"calls={tr['llm_calls']} in={tr['input_tokens']} out={tr['output_tokens']}",
              file=sys.stderr)
    n_err = sum(any(e["event"] in ("llm_error", "exception") for e in d["log"]) for d in debug)
    if n_err:
        print(f"WARNING: у {n_err}/{len(debug)} вопросов были ошибки LLM/обработки — "
              f"см. {Path(args.trace).stem}.debug.jsonl (endpoint доступен?)", file=sys.stderr)
    write_jsonl(args.output, answers)
    write_jsonl(args.trace, traces)
    tp = Path(args.trace)
    write_jsonl(tp.with_name(tp.stem + ".debug.jsonl"), debug)


if __name__ == "__main__":
    main()
