import json

from gatekeeper.llm import LLM, Cache, CostTracker, ModelSpec, extract_json


def test_extract_json_variants():
    assert extract_json('{"score": 5}')["score"] == 5
    assert extract_json('```json\n{"score": 7}\n```')["score"] == 7
    assert extract_json('Sure! {"score": 9, "rationale": "x"} hope that helps')["score"] == 9
    assert extract_json("no json here") is None


def test_cache_prevents_repeat_calls(tmp_path):
    tr = CostTracker(1.0)
    llm = LLM(ModelSpec(name="m", provider="mock"), Cache(tmp_path / "c.sqlite"), tr)
    meta = {"resume": "SUMMARY\nPython", "required": ["Python"], "preferred": []}
    a = llm.chat([{"role": "user", "content": "x"}], task="score", meta=meta)
    b = llm.chat([{"role": "user", "content": "x"}], task="score", meta=meta)
    assert a == b and tr.calls == 1 and tr.cached == 1
    assert 0 <= json.loads(a)["score"] <= 100


def test_self_heal_drops_rejected_field(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    llm = LLM(ModelSpec(name="m", provider="openai", model="m"), Cache(tmp_path / "c.sqlite"), CostTracker(1))
    body = llm._payload([{"role": "user", "content": "hi"}], json_mode=True, sample=0)
    assert "temperature" in body
    assert llm._self_heal("Unsupported parameter: 'temperature'", body)
    assert "temperature" not in llm._payload([{"role": "user", "content": "hi"}], True, 0)


def test_empty_responses_are_never_cached(tmp_path):
    from gatekeeper.llm import MockBackend
    tr = CostTracker(1.0)
    llm = LLM(ModelSpec(name="m", provider="mock"), Cache(tmp_path / "c.sqlite"), tr)

    class Empty(MockBackend):
        def respond(self, *a, **k):
            return ""
    llm.backend = Empty(llm.spec)
    assert llm.chat([{"role": "user", "content": "x"}], task="rewrite") == ""
    assert llm.cache.get("anything") is None
    assert tr.cached == 0 and any(k.endswith(":EMPTY") for k in tr.by_task)
    llm.backend = MockBackend(llm.spec)  # a later non-empty answer is fetched, not replayed as empty
    assert llm.chat([{"role": "user", "content": "x"}], task="ping") == "ok"


def test_empty_http_content_is_retried_with_larger_budget(tmp_path, monkeypatch):
    import gatekeeper.llm as L

    class R:
        def __init__(self, content):
            self.status_code, self._c, self.text = 200, content, ""

        def json(self):
            return {"choices": [{"message": {"content": self._c}, "finish_reason": "length"}], "usage": {}}
    seen = []

    def post(url, headers, json, timeout):
        seen.append(json["max_tokens"])
        return R("" if len(seen) == 1 else "done")
    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setattr(L.requests, "post", post)
    llm = LLM(ModelSpec(name="m", provider="openai", model="m", max_tokens=100), Cache(tmp_path / "c.sqlite"), CostTracker(1))
    assert llm.chat([{"role": "user", "content": "hi"}], task="rewrite") == "done"
    assert seen[0] == 100 and seen[1] > 100
