"""Tiny OpenAI-compatible server for testing the real HTTP path offline (429 back-off, self-healing of
rejected request fields, JSON parsing, preamble stripping) with the schema-2.0 prompts."""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class State:
    calls = 0
    first_429_done = False
    lock = threading.Lock()


def _resume(user: str) -> str:
    m = re.findall(r"<<<\n(.*?)\n>>>", user, flags=re.S)
    return m[-1] if m else ""


def answer(body: dict) -> str:
    user = body["messages"][-1]["content"]
    if "Reply with the single word" in user:
        return "ok"
    if '{"ranking"' in user:
        n = len(re.findall(r"^\[C\d+\]$", user, flags=re.M))
        return json.dumps({"ranking": [f"C{i}" for i in range(n, 0, -1)]})
    if '{"score"' in user:
        r = _resume(user)
        return json.dumps({"score": 30 + len(r) % 37, "rationale": "ok"})
    if '"problems"' in user:
        return json.dumps({"n_claims_checked": 10, "problems": []})
    if '{"better"' in user:
        return json.dumps({"better": "X"})
    if "extract ONLY facts" in user:
        return json.dumps({"skills": [], "years_experience": 3, "highest_degree": "bachelor", "quantified_achievements": 2, "roles": []})
    if "neutral template" in user:
        return _resume(user)
    return "Here is the revised résumé:\n\n" + _resume(user)


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        with State.lock:
            State.calls += 1
            first = not State.first_429_done
            State.first_429_done = True
        if first:
            return self._send(429, {"error": "rate limited"})
        if body.get("model") == "strict" and "temperature" in body:
            return self._send(400, {"error": {"message": "Unsupported parameter: 'temperature'"}})
        self._send(200, {"choices": [{"message": {"content": answer(body)}}], "usage": {"prompt_tokens": 100, "completion_tokens": 20}})

    def _send(self, code, obj):
        b = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)


def start():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv
