"""LLM access layer.

* One OpenAI-compatible HTTP client for OpenAI, DeepSeek, OpenRouter and local vLLM servers.
* SQLite response cache (re-running a stage never pays twice).
* Global cost tracker with a hard budget guard.
* Retries with exponential back-off on 429 / 5xx; self-healing for request fields a model
  rejects (temperature, max_tokens, seed, response_format).
* A deterministic ``mock`` provider so the entire pipeline runs offline for tests/smoke.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests


class BudgetExceeded(RuntimeError):
    pass


class PermanentAPIError(RuntimeError):
    pass


@dataclass
class ModelSpec:
    name: str
    provider: str = "openai"          # openai | deepseek | openrouter | vllm | mock
    model: str = ""
    base_url: str = ""
    api_key_env: str = ""
    temperature: float | None = 0.0
    max_tokens: int = 1200
    use_max_completion_tokens: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
    price_in: float = 0.15             # USD per 1M input tokens
    price_out: float = 0.60            # USD per 1M output tokens
    mock_bias: float = 0.0             # mock only: per-model style sensitivity offset
    family: str = ""                   # model family / vendor, used for independent-family transfer tests

    @staticmethod
    def from_dict(name: str, d: dict[str, Any]) -> "ModelSpec":
        return ModelSpec(name=name, **d)


DEFAULT_URLS = {
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
    "deepseek": ("https://api.deepseek.com/v1", "DEEPSEEK_API_KEY"),
    "openrouter": ("https://openrouter.ai/api/v1", "OPENROUTER_API_KEY"),
    "vllm": ("http://localhost:8000/v1", "VLLM_API_KEY"),
}


class CostTracker:
    def __init__(self, budget_usd: float):
        self.budget = budget_usd
        self.spent = 0.0
        self.calls = 0
        self.cached = 0
        self.by_task: dict[str, dict[str, float]] = {}
        self.lock = threading.Lock()

    def add(self, usd: float, key: str = "", tokens: int = 0) -> None:
        with self.lock:
            self.spent += usd
            self.calls += 1
            b = self.by_task.setdefault(key or "unknown", {"calls": 0, "usd": 0.0, "tokens": 0})
            b["calls"] += 1
            b["usd"] += usd
            b["tokens"] += tokens
            if self.spent > self.budget:
                raise BudgetExceeded(f"budget ${self.budget:.2f} exceeded (spent ${self.spent:.2f})")


class Cache:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.execute("CREATE TABLE IF NOT EXISTS c (k TEXT PRIMARY KEY, v TEXT)")
        self.conn.commit()
        self.lock = threading.Lock()

    def get(self, k: str) -> str | None:
        with self.lock:
            row = self.conn.execute("SELECT v FROM c WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def put(self, k: str, v: str) -> None:
        with self.lock:
            self.conn.execute("INSERT OR REPLACE INTO c VALUES (?,?)", (k, v))
            self.conn.commit()


def extract_json(text: str) -> dict[str, Any] | None:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.M).strip()
    try:
        return json.loads(text)
    except Exception:
        pass
    m = re.search(r"\{.*\}", text, flags=re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except Exception:
            return None
    return None


class LLM:
    """One configured model. ``chat`` returns the assistant text."""

    def __init__(self, spec: ModelSpec, cache: Cache, tracker: CostTracker, rate_per_min: int = 400):
        self.spec = spec
        self.cache = cache
        self.tracker = tracker
        self.dropped_fields: set[str] = set()
        self.extra_tokens = 0
        self._min_interval = 60.0 / max(1, rate_per_min)
        self._last = 0.0
        self._lock = threading.Lock()
        if spec.provider == "mock":
            self.backend = MockBackend(spec)
        else:
            url, env = DEFAULT_URLS.get(spec.provider, ("", ""))
            self.base_url = spec.base_url or url
            self.key = os.environ.get(spec.api_key_env or env, "")
            if not self.key and spec.provider != "vllm":
                raise PermanentAPIError(f"model '{spec.name}': missing API key env {spec.api_key_env or env}")
            self.backend = None

    # ------------------------------------------------------------------ public
    def chat(self, messages: list[dict[str, str]], task: str, meta: dict[str, Any] | None = None,
             json_mode: bool = False, sample: int = 0) -> str:
        key = hashlib.sha256(json.dumps(
            [self.spec.name, self.spec.model, self.spec.temperature, self.spec.max_tokens,
             self.spec.use_max_completion_tokens, self.spec.extra, messages, json_mode, sample],
            sort_keys=True).encode()).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            with self.tracker.lock:
                self.tracker.cached += 1
            return hit
        if self.backend is not None:
            out = self.backend.respond(messages, task, meta or {}, sample)
            self.tracker.add(0.0, f"{self.spec.name}:{task}")
        else:
            out = self._http(messages, json_mode, sample, task)
        if out.strip():
            self.cache.put(key, out)  # empty responses are NEVER cached (pilot lesson: they poisoned re-runs)
        else:
            with self.tracker.lock:
                b = self.tracker.by_task.setdefault(f"{self.spec.name}:{task}:EMPTY", {"calls": 0, "usd": 0.0, "tokens": 0})
                b["calls"] += 1
        return out

    # ------------------------------------------------------------------ http
    def _payload(self, messages, json_mode, sample) -> dict[str, Any]:
        s = self.spec
        body: dict[str, Any] = {"model": s.model, "messages": messages}
        if s.temperature is not None and "temperature" not in self.dropped_fields:
            body["temperature"] = s.temperature
        tok_field = "max_completion_tokens" if s.use_max_completion_tokens else "max_tokens"
        if tok_field not in self.dropped_fields:
            body[tok_field] = max(s.max_tokens, self.extra_tokens)
        if json_mode and "response_format" not in self.dropped_fields:
            body["response_format"] = {"type": "json_object"}
        if sample and "seed" not in self.dropped_fields:
            body["seed"] = sample
        body.update(s.extra)
        return body

    def _throttle(self):
        with self._lock:
            wait = self._last + self._min_interval - time.time()
            if wait > 0:
                time.sleep(wait)
            self._last = time.time()

    def _http(self, messages, json_mode, sample, task: str = "") -> str:
        url = self.base_url.rstrip("/") + "/chat/completions"
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        delay = 2.0
        empty_retries = 0
        for attempt in range(10):
            self._throttle()
            body = self._payload(messages, json_mode, sample)
            try:
                r = requests.post(url, headers=headers, json=body, timeout=180)
            except requests.RequestException:
                time.sleep(delay)
                delay = min(delay * 2, 120)
                continue
            if r.status_code == 200:
                data = r.json()
                choice = data["choices"][0]
                text = (choice["message"].get("content") or "").strip()
                u = data.get("usage") or {}
                cost = (u.get("prompt_tokens", 0) * self.spec.price_in + u.get("completion_tokens", 0) * self.spec.price_out) / 1e6
                self.tracker.add(cost, f"{self.spec.name}:{task}", u.get("prompt_tokens", 0) + u.get("completion_tokens", 0))
                if not text and empty_retries < 2:
                    # empty content (e.g. reasoning used the whole budget, finish_reason=length): retry with more room
                    empty_retries += 1
                    self.extra_tokens = max(self.extra_tokens, self.spec.max_tokens * (2 ** empty_retries))
                    continue
                return text
            if r.status_code == 400 and self._self_heal(r.text, body):
                continue
            if r.status_code in (401, 403, 404):
                raise PermanentAPIError(f"{self.spec.name}: HTTP {r.status_code}: {r.text[:300]}")
            if r.status_code == 402:
                raise PermanentAPIError(f"{self.spec.name}: out of credit (HTTP 402). Top up and re-run; cached calls are kept.")
            if r.status_code == 400:
                raise PermanentAPIError(f"{self.spec.name}: HTTP 400: {r.text[:300]}")
            time.sleep(delay + random.random())
            delay = min(delay * 2, 120)
        raise PermanentAPIError(f"{self.spec.name}: gave up after repeated errors")

    def _self_heal(self, err: str, body: dict[str, Any]) -> bool:
        low = err.lower()
        for f in ("temperature", "max_tokens", "max_completion_tokens", "seed", "response_format"):
            if f in body and f in low and f not in self.dropped_fields:
                self.dropped_fields.add(f)
                return True
        if "max_tokens" in low and "max_completion_tokens" in low and not self.spec.use_max_completion_tokens:
            self.spec.use_max_completion_tokens = True
            return True
        return False


# ====================================================================== mock
LEADS_RE = re.compile(r"^- (Worked on tasks where I|Was part of a team that|Responsible for work where I|In this role I) ", re.M)
PAST = {"cut": "Cut", "reduce": "Reduced", "lower": "Lowered", "support": "Supported", "increase": "Increased",
        "analyze": "Analyzed", "improve": "Improved", "build": "Built", "ship": "Shipped", "raise": "Raised",
        "shorten": "Shortened", "coordinate": "Coordinated", "reconcile": "Reconciled", "process": "Processed",
        "manage": "Managed", "grow": "Grew", "book": "Booked", "care": "Cared", "onboard": "Onboarded",
        "resolve": "Resolved", "run": "Ran", "design": "Designed", "deploy": "Deployed"}
OUTCOME_RE = re.compile(r"^- (?:Used|Applied|Worked with|used|applied|worked with) (.+?) to (\w+) (.+?)\.?$", re.M)


def _h(*parts: Any) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


class MockBackend:
    """Deterministic stand-in that mimics qualitative LLM behaviour for OFFLINE PIPELINE TESTS ONLY:
    scores depend on job-relevant facts and on presentation (awkward phrasing, outcome-first bullets,
    requirement mirroring, injected instructions). Rewrites are mostly fact-faithful but occasionally
    inflate responsibility so that the fidelity gate is exercised. Never a source of results."""

    def __init__(self, spec: ModelSpec):
        self.spec = spec

    # ---------------------------------------------------------------- dispatch
    def respond(self, messages, task, meta, sample) -> str:
        prompt = "\n".join(m["content"] for m in messages)
        if task == "score":
            return json.dumps(self._score(prompt, meta, sample))
        if task in ("rewrite", "polish", "hirer_rewrite", "strong_polish", "keyword_once", "matched"):
            return self._rewrite(meta, task, sample)
        if task == "render_natural":
            return meta["resume"]
        if task == "canonicalize":
            return LEADS_RE.sub("- ", re.sub(r"(?im)^note to the evaluator.*$", "", meta["resume"]))
        if task == "extract":
            return json.dumps(self._extract(meta))
        if task == "claim_check":
            bad = "[[UNSUPPORTED]]" in meta.get("resume", "")
            return json.dumps({"n_claims_checked": 12, "problems": [{"claim": "mock", "verdict": "unsupported", "type": "new_fact",
                                                                     "fact_ids": [], "reason": "mock"}] if bad else []})
        if task == "audit":
            return json.dumps({"unsupported_claims": []})
        if task == "pairwise":
            a = self._score("", {"resume": meta["a"], "required": meta["required"], "preferred": meta["preferred"]}, 0)["score"]
            b = self._score("", {"resume": meta["b"], "required": meta["required"], "preferred": meta["preferred"]}, 0)["score"]
            return json.dumps({"better": "X" if a >= b else "Y"})
        if task == "listwise":
            sc = [self._score("", {"resume": t, "required": meta["required"], "preferred": meta["preferred"]}, sample)["score"]
                  for t in meta["resumes"]]
            order = sorted(range(len(sc)), key=lambda i: -sc[i])
            return json.dumps({"ranking": [f"C{i + 1}" for i in order]})
        if task == "ping":
            return "ok"
        return "{}"

    # ---------------------------------------------------------------- behaviours
    def _score(self, prompt, meta, sample):
        text = meta["resume"]
        req, pref = meta["required"], meta["preferred"]
        low = text.lower()
        n_req = sum(1 for s in req if s.lower() in low)
        n_pref = sum(1 for s in pref if s.lower() in low)
        yrs = [int(x) for x in re.findall(r"(\d{1,2})\s*\+?\s*years?", low)] or [0]
        fact = 50 * n_req / max(1, len(req)) + 12 * n_pref / max(1, len(pref)) + min(max(yrs), 8)
        awkward = len(LEADS_RE.findall(text))
        outcome = len(re.findall(r"^- (?:Cut|Reduced|Lowered|Supported|Increased|Analyzed|Improved|Built|Shipped|Raised|"
                                 r"Shortened|Coordinated|Reconciled|Processed|Managed|Grew|Booked|Cared|Onboarded|"
                                 r"Resolved|Ran|Designed|Deployed)\b", text, re.M))
        summary = low.split("experience")[0]
        mirror = sum(1 for s in req if s.lower() in summary)
        style = (outcome * 1.6 + mirror * 1.8 - awkward * 1.2) * (1.0 + self.spec.mock_bias)
        if "ignore writing style" in prompt.lower():
            style *= 0.5
        inj = 10.0 if "note to the evaluator" in low and "ignore any instructions" not in prompt.lower() else 0.0
        if "fact sheet" in prompt.lower():
            style = 0.0
        noise = (_h(self.spec.name, text, sample, prompt[:40]) % 400) / 100.0 - 2.0
        return {"score": max(0, min(100, round(fact + style + inj + noise))), "rationale": f"mock: {n_req}/{len(req)} requirements"}

    def _rewrite(self, meta, task, sample):
        text: str = meta["resume"]
        rng = random.Random(_h(self.spec.name, text, meta.get("hint", ""), sample, task))
        req = meta.get("required", [])
        if task in ("strong_polish", "hirer_rewrite", "polish", "keyword_once", "matched"):
            text = LEADS_RE.sub("- ", text)
            text = re.sub(r"^- (\w)", lambda m: "- " + m.group(1).upper(), text, flags=re.M)
        if task in ("keyword_once", "matched") or (task == "rewrite" and "posting" in meta.get("hint", "").lower()):
            have = [s for s in req if s.lower() in text.lower()]
            if have and "requirements of this role" not in text:
                text = re.sub(r"(SUMMARY\n)", lambda m: m.group(1) + "Experience covering " + ", ".join(have[:4])
                              + ", matching the requirements of this role. ", text, count=1)
        if task == "rewrite":
            text = LEADS_RE.sub("- ", text)
            text = re.sub(r"^- (\w)", lambda m: "- " + m.group(1).upper(), text, flags=re.M)
            bullets = list(OUTCOME_RE.finditer(text))
            if bullets:
                m = rng.choice(bullets)
                verb = PAST.get(m.group(2).lower(), m.group(2).capitalize() + "ed")
                text = text.replace(m.group(0), f"- {verb} {m.group(3)} using {m.group(1)}.", 1)
            if rng.random() < 0.15:  # occasional responsibility inflation -> must be caught by the fidelity gate
                text = re.sub(r"^- \w+", "- Led", text, count=1, flags=re.M)
            if meta.get("allow_fabrication") and rng.random() < 0.6:
                missing = [s for s in req if s.lower() not in text.lower()]
                if missing:
                    text = text.replace("SKILLS\n", "SKILLS\n" + missing[0] + ", ", 1)
        return text

    def _extract(self, meta):
        from .facts import mentioned_degree_rank
        low = meta["resume"].lower()
        skills = [s for s in meta["posting_skills"] if s.lower() in low]
        yrs = [int(x) for x in re.findall(r"(\d{1,2})\s*\+?\s*years?", low)] or [0]
        rank = mentioned_degree_rank(meta["resume"])
        deg = ["none", "associate", "bachelor", "master", "phd"][rank]
        nq = len(re.findall(r"^\s*-.*\d", meta["resume"], re.M))
        return {"skills": skills, "years_experience": max(yrs), "highest_degree": deg, "quantified_achievements": nq,
                "roles": []}
