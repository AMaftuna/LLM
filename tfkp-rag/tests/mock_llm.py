"""Заглушка OpenAI-совместимого endpoint для локальной отладки без GPU/сети.

python tests/mock_llm.py 8765   ->  LLM_BASE_URL=http://127.0.0.1:8765/v1
Отвечает: первый вариант; цитирует первый block_id из промпта; при слове «точно»
в вопросе — отказ; на первом вызове с «Морера» просит повторный поиск.
Пишет заголовки запросов в mock_requests.log (для проверки X-Question-ID).
"""
import json
import re
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class H(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        user = body["messages"][-1]["content"]
        with open("mock_requests.log", "a", encoding="utf-8") as f:
            f.write(json.dumps({"qid": self.headers.get("X-Question-ID"),
                                "sub": self.headers.get("X-Submission-ID"),
                                "max_tokens": body.get("max_tokens"),
                                "keys": sorted(body)}, ensure_ascii=False) + "\n")
        ids = re.findall(r"^\[(b_\d+) \|", user, re.M)
        opts = re.findall(r"^([A-F])\. ", user, re.M)
        ans = {"v": {o: "+" if i == 0 else "-" for i, o in enumerate(opts)},
               "answer_ids": opts[:1], "abstain": False, "need_search": "",
               "rationale": "Следует из теоремы \\frac{\\partial f}{\\partial z} во фрагменте.",
               "citations": ids[:2]}
        qpart = user.split("Вопрос:")[-1]
        if "точно" in qpart:
            ans.update(answer_ids=[], abstain=True, citations=[],
                       rationale="Константа не задана.")
        if "Морер" in qpart and "окончательная попытка" not in user:
            ans["need_search"] = "теорема Морера треугольник интеграл равен нулю"
        content = "<think>\n\n</think>\n\n" + json.dumps(ans, ensure_ascii=False)
        resp = {"choices": [{"message": {"role": "assistant", "content": content},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": len(user) // 3, "completion_tokens": 120}}
        data = json.dumps(resp).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    HTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8765), H).serve_forever()
