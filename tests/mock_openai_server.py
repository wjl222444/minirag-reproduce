"""Tiny OpenAI-compatible mock server for offline MiniRAG pipeline checks.

It is not an accurate LLM. It only returns structurally valid extraction
records, keyword JSON and mock answers so the full indexing/query pipeline can
be exercised without spending API credits.

Run:
    python tests/mock_openai_server.py --port 8765
"""

from __future__ import annotations

import argparse
import json
import re
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


EXTRACTION = "\n".join(
    [
        '("entity"<|>"Alice"<|>"person"<|>"Alice is a person who plans Project X.")##',
        '("entity"<|>"Project X"<|>"event"<|>"Project X is an event that starts in January 2026.")##',
        '("entity"<|>"Bob"<|>"person"<|>"Bob attends the Project X kickoff meeting.")##',
        '("relationship"<|>"Alice"<|>"Project X"<|>"Alice plans Project X."<|>"planning, leadership"<|>8)##',
        '("relationship"<|>"Bob"<|>"Project X"<|>"Bob attends the Project X kickoff meeting."<|>"attendance, kickoff"<|>6)<|COMPLETE|>',
    ]
)


def make_content(messages: list[dict]) -> str:
    full = "\n".join(str(m.get("content", "")) for m in messages)
    if "Given a text document that is potentially relevant" in full:
        return EXTRACTION
    if "MANY entities were missed in the last extraction" in full:
        return ""
    if "Answer YES | NO if there are still entities" in full:
        return "NO"
    if "responsible for generating a comprehensive summary" in full:
        return "Alice is a person involved in Project X; Bob attends the kickoff meeting."
    if "identifying both answer-type and low-level keywords" in full:
        return json.dumps(
            {
                "answer_type_keywords": ["person", "event"],
                "entities_from_query": ["Alice", "Project X", "Bob"],
            }
        )
    if "identifying both high-level and low-level keywords" in full:
        return json.dumps(
            {
                "high_level_keywords": ["project planning", "kickoff meeting"],
                "low_level_keywords": ["Alice", "Project X", "Bob", "water bottle"],
            }
        )
    if "provided by different students" in full:
        # Judge-mode fallback for exercising the judge parser.
        if re.search(r"three answers", full):
            return json.dumps({"Score1": 1, "Score2": 0, "Score3": -1})
        return json.dumps({"Score1": 1})
    if "responding to questions about" in full:
        return "Alice plans Project X. (mock answer)"
    return "OK"


class Handler(BaseHTTPRequestHandler):
    server_version = "MiniRAGMock/0.1"

    def log_message(self, fmt, *args):  # noqa: N802 - http.server API
        return

    def do_POST(self):  # noqa: N802 - http.server API
        if not self.path.endswith("/chat/completions"):
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        try:
            payload = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            self.send_error(400)
            return
        messages = payload.get("messages", [])
        content = make_content(messages)
        prompt_text = "\n".join(str(m.get("content", "")) for m in messages)
        usage = {
            "prompt_tokens": max(1, len(prompt_text) // 4),
            "completion_tokens": max(1, len(content) // 4),
            "total_tokens": max(1, len(prompt_text) // 4) + max(1, len(content) // 4),
        }
        body = {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": payload.get("model", "mock-model"),
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage,
        }
        raw = json.dumps(body).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"Mock OpenAI-compatible server on http://{args.host}:{args.port}/v1", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
