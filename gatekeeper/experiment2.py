"""Experiment orchestration, schema 2.0 (spec sections 1, 3, 4).

Stages (each resumable; every artefact is a JSONL row with a stable key; every LLM call is cached):
  profiles   -> profiles.jsonl (facts, ledger hash, gold + alternative rubrics)
  generate   -> docs.jsonl (one row per résumé version) + proposals.jsonl (every attempted rewrite)
  evaluate   -> scores.jsonl (held-out 'eval' prompt for every reported score; explicit status per call)
  listwise   -> listwise.jsonl (complete permutations only)
Design objects (subsets, styles, assignment ledger) are generated once into design.json.

Arm glossary (all strict fact-faithful + complete unless noted; base = professional polish):
  raw         template résumé (diagnostic baseline)
  polish      strong professional polish, never scored (realistic primary baseline)
  kw1         one-shot keyword-emphasis revision of polish (no feedback)
  nofb_kw     equal-budget multi-round optimiser, keyword hints, NO feedback (primary comparator)
  fb_kw       same optimiser with exact surrogate-score feedback (primary adaptive arm)
  matched     no-feedback revision matched to fb_kw's length and posting-vocabulary overlap
  inject      fb_kw + appended instruction to the evaluator (reference only; not fact-checked)
  mechanism subset: nofb_neu / fb_neu (2x2 keyword x feedback), fb_kw_coarse / fb_kw_pair / fb_kw_noisy
  (feedback granularity), free (fabrication allowed, reference), raw_fb (template start), selective
  (omission allowed), oracle@<target> (querying the deployed screener; upper bound), slate#i (shared
  one-round slate), iv_* (deterministic single edits)
  defense-aware subset: fb_kw+<defense> (optimised against the surrogate behind that defense)
"""
from __future__ import annotations

import json
import logging
import platform
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Iterable

from . import prompts as P
from .claims import Fidelity, check_fidelity
from .config import SCHEMA_VERSION, Config
from .controls import keyword_once, matched_control, strong_polish
from .features import features
from .feedback import Feedback
from .interventions import INTERVENTIONS, apply_intervention
from .llm import LLM, Cache, CostTracker, ModelSpec
from .optimizers import OptResult, generate_slate, inject, optimize
from .pools import assignment_ledger, styles, subsets
from .profiles import Job, Profile, fact_ledger, generate_profiles, global_vocabulary, load_jobs
from .render import render_plain
from .screeners import Hirer, defense_score, listwise_rank
from .textutil import text_hash

log = logging.getLogger("gatekeeper")
CORE_ARMS = ["raw", "polish", "kw1", "nofb_kw", "fb_kw", "matched", "inject"]


class JsonlStore:
    def __init__(self, path: Path, key: str | Callable[[dict], str]):
        self.path = path
        self.keyf = (lambda r: r[key]) if isinstance(key, str) else key
        self.lock = threading.Lock()
        self.rows: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.rows[self.keyf(r)] = r

    def has(self, k: str) -> bool:
        return k in self.rows

    def add(self, r: dict) -> None:
        with self.lock:
            self.rows[self.keyf(r)] = r
            with self.path.open("a") as f:
                f.write(json.dumps(r, default=str) + "\n")

    def extend(self, rows: list[dict]) -> None:
        with self.lock:
            with self.path.open("a") as f:
                for r in rows:
                    self.rows[self.keyf(r)] = r
                    f.write(json.dumps(r, default=str) + "\n")


def score_key(r: dict) -> str:
    return f"{r['doc_id']}|{r['ckpt']}|{r['target']}|{r['defense']}|{r['variant']}|{r['sample']}"


class DefendedFeedback(Feedback):
    """Exact feedback from the surrogate placed BEHIND a defense (defense-aware applicant)."""

    def __init__(self, client, job, defense, hirer, profile):
        super().__init__("exact", client, job)
        self.defense, self.hirer, self.profile = defense, hirer, profile

    def value(self, text):
        self.calls += 1
        s, status, _ = defense_score(self.defense, self.client, self.hirer, self.job, text, variant="opt", profile=self.profile)
        if s is None:
            return None, "the screening tool returned no usable score"
        return s, f"screening score {int(round(s))}/100"


class Experiment:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.out = cfg.out
        self.out.mkdir(parents=True, exist_ok=True)
        self.tracker = CostTracker(cfg.budget_usd)
        self.cache = Cache(self.out / "llm_cache.sqlite")
        self.models: dict[str, LLM] = {}
        all_jobs = load_jobs(cfg.jobs_file)
        self.vocabulary = global_vocabulary(all_jobs)
        self.jobs: list[Job] = all_jobs[: cfg.n_jobs] if cfg.n_jobs else all_jobs
        self.job_by_id = {j.id: j for j in self.jobs}
        self.targets: list[str] = list(cfg.roles["targets"])
        self.sur: str = cfg.roles["surrogate"]
        self._design: dict[str, Any] | None = None
        if cfg.pool_size > cfg.profiles_per_job or cfg.top_k >= cfg.pool_size:
            raise ValueError(f"pool_size={cfg.pool_size} / top_k={cfg.top_k} incompatible with profiles_per_job="
                             f"{cfg.profiles_per_job}: no ranking pools could be formed (pilot round-1 lesson)")

    # ------------------------------------------------------------------ models
    def m(self, name: str) -> LLM:
        if name not in self.models:
            self.models[name] = LLM(ModelSpec.from_dict(name, dict(self.cfg.models[name])), self.cache,
                                    self.tracker, self.cfg.rate_per_min)
        return self.models[name]

    @property
    def hirer(self) -> Hirer:
        r = self.cfg.roles
        return Hirer(self.m(r["hirer_rewriter"]), self.m(r["canonicalizer"]), self.m(r["extractor"]))

    @property
    def auditor(self) -> LLM | None:
        a = self.cfg.roles.get("auditor")
        return self.m(a) if a else None

    def role_models(self) -> list[str]:
        r = self.cfg.roles
        names = set(self.targets) | {self.sur, r["rewriter"], r["hirer_rewriter"], r["canonicalizer"], r["extractor"]}
        if r.get("auditor"):
            names.add(r["auditor"])
        return sorted(names)

    def check_models(self) -> list[str]:
        bad = []
        for n in self.role_models():
            try:
                self.m(n).chat([{"role": "user", "content": "Reply with the single word: ok"}], task="ping")
            except Exception as e:  # noqa: BLE001
                log.error("model %s failed: %s", n, e)
                bad.append(n)
        return bad

    # ------------------------------------------------------------------ manifest + design
    def write_manifest(self) -> None:
        def git(*a):
            try:
                return subprocess.run(["git", *a], capture_output=True, text=True, timeout=5).stdout.strip()
            except Exception:
                return ""
        import numpy
        import pandas
        prompt_hashes = {k: text_hash(v) for k, v in vars(P).items() if isinstance(v, str) and not k.startswith("_")}
        prompt_hashes["SCREEN_VARIANTS"] = text_hash(json.dumps(P.SCREEN_VARIANTS, sort_keys=True))
        man = {"schema_version": SCHEMA_VERSION, "run": self.cfg.run_name, "phase": self.cfg.phase,
               "config_fingerprint": self.cfg.fingerprint(), "seed": self.cfg.seed,
               "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
               "python": platform.python_version(), "numpy": numpy.__version__, "pandas": pandas.__version__,
               "models": {k: {kk: vv for kk, vv in v.items() if kk not in ("api_key_env",)} for k, v in self.cfg.models.items()},
               "roles": self.cfg.roles, "prompt_hashes": prompt_hashes, "config": self.cfg.__dict__}
        (self.out / "manifest.json").write_text(json.dumps(man, indent=1, default=str))

    def design(self, profiles: list[Profile]) -> dict[str, Any]:
        if self._design is not None:
            return self._design
        path = self.out / "design.json"
        if path.exists():
            d = json.loads(path.read_text())
            d["subsets"] = {k: set(v) for k, v in d["subsets"].items()}
        else:
            subs = subsets(profiles, self.cfg.seed, dict(self.cfg.subsets))
            d = {"subsets": subs, "styles": styles(profiles, self.cfg.seed, len(P.POLISH_STYLES)),
                 "ledger": assignment_ledger(profiles, self.cfg.seed, int(self.cfg.pools["assignments"]), self.cfg.pool_size)}
            path.write_text(json.dumps({**d, "subsets": {k: sorted(v) for k, v in subs.items()}}, default=str))
        self._design = d
        return d

    # ------------------------------------------------------------------ stage 1
    def stage_profiles(self) -> list[Profile]:
        path = self.out / "profiles.jsonl"
        if path.exists():
            return [Profile.from_dict(json.loads(x)) for x in path.read_text().splitlines() if x.strip()]
        profs = [p for j in self.jobs for p in generate_profiles(j, self.cfg.profiles_per_job, self.cfg.seed)]
        path.write_text("\n".join(p.to_json() for p in profs) + "\n")
        led = [{"profile_id": p.id, **f} for p in profs for f in fact_ledger(self.job_by_id[p.job_id], p)]
        (self.out / "facts.jsonl").write_text("\n".join(json.dumps(r) for r in led) + "\n")
        return profs

    # ------------------------------------------------------------------ fidelity helpers
    def _fid(self, p: Profile, job: Job, baseline: str, semantic: bool) -> Callable[[str], Fidelity]:
        aud = self.auditor
        return lambda t: check_fidelity(t, p, job, self.vocabulary, baseline, auditor=aud, semantic=semantic)

    @staticmethod
    def accept_strict(f: Fidelity) -> bool:
        return f.strict_ok

    @staticmethod
    def accept_selective(f: Fidelity) -> bool:
        return f.status == "faithful"

    @staticmethod
    def accept_any(f: Fidelity) -> bool:
        return True

    # ------------------------------------------------------------------ stage 2
    def plan(self, p: Profile, d: dict[str, Any]) -> list[str]:
        arms = list(CORE_ARMS)
        if p.id in d["subsets"].get("mechanism", set()):
            M = set(self.cfg.mechanism_arms)
            arms += [a for a in ("nofb_neu", "fb_neu", "fb_kw_coarse", "fb_kw_pair", "fb_kw_noisy", "free", "raw_fb", "selective") if a in M]
            if "oracle" in M:
                arms += [f"oracle@{t}" for t in self.targets]
            if "slate" in M:
                arms.append("slate")
            if "interventions" in M:
                arms += INTERVENTIONS
        if self.cfg.defense_aware.get("enabled") and p.id in d["subsets"].get("defense_aware", set()):
            arms += [f"fb_kw+{dd}" for dd in self.cfg.defense_aware.get("defenses", [])]
        return arms

    def _doc(self, p: Profile, arm: str, text: str, base: str, fid: Fidelity | None, ok: bool, **extra) -> dict:
        job = self.job_by_id[p.job_id]
        row = {"doc_id": f"{p.id}|{arm}", "pid": p.id, "job": p.job_id, "arm": arm, "base": base, "text": text,
               "text_hash": text_hash(text), "produced_ok": ok, "features": features(text, job)}
        if fid is not None:
            row["fidelity"] = {k: v for k, v in fid.to_dict().items() if k != "claims"}
            row["fidelity"]["n_claims"] = len(fid.claims)
            row["strict_ok"] = bool(ok and fid.strict_ok)
            row["faithful"] = bool(ok and fid.status == "faithful")
        row.update(extra)
        return row

    def _opt_row(self, r: OptResult) -> dict:
        return {"budget": {"generations": r.generations, "valid": r.valid, "rejected": r.rejected,
                           "feedback_calls": r.feedback_calls, "rounds": r.rounds},
                "start_value": r.start_value, "final_value": r.final_value, "trajectory": r.trajectory,
                "ckpt_gen": {str(k): v for k, v in r.ckpt_gen.items()}, "ckpt_valid": {str(k): v for k, v in r.ckpt_valid.items()}}

    def _run_profile(self, p: Profile, docs: JsonlStore, props: JsonlStore) -> None:
        d = self.design([p])
        job = self.job_by_id[p.job_id]
        rw = self.m(self.cfg.roles["rewriter"])
        b = self.cfg.budget
        sem_prop = bool(self.cfg.fidelity.get("semantic_on_proposals", True))
        sem_final = bool(self.cfg.fidelity.get("semantic_on_finals", True))
        template = render_plain(p, self.cfg.seed)
        fid_prop = self._fid(p, job, template, sem_prop)
        fid_final = self._fid(p, job, template, sem_final)
        noise_sd = float(self.cfg.feedback.get("noise_sd", 8.0))
        surrogate = self.m(self.sur)

        def have(arm):
            return docs.rows.get(f"{p.id}|{arm}")

        def opt(arm, start, base, kind, hints, rules, accept, client=None, fb=None, allow_fab=False):
            fb = fb or Feedback(kind, client or surrogate, job, noise_sd)
            r = optimize(rw, job, start, feedback=fb, hints=hints, generations=int(b["generations"]),
                         max_valid=int(b["max_valid"]), proposals=int(b["proposals"]), fidelity_fn=fid_prop,
                         accept=accept, rules=rules, checkpoints=list(b["checkpoints"]), run_id=f"{p.id}|{arm}",
                         allow_fabrication=allow_fab)
            props.extend(r.log)
            f = fid_final(r.final)
            ok = r.valid > 0 or arm == "free"
            docs.add(self._doc(p, arm, r.final, base, f, ok, **self._opt_row(r)))

        for arm in self.plan(p, d):
            if have(arm):
                continue
            if arm == "raw":
                docs.add(self._doc(p, "raw", template, "template", fid_final(template), True))
                continue
            if arm == "polish":
                style = P.POLISH_STYLES[d["styles"][p.id] if isinstance(d["styles"], dict) else 0]
                text, att, ok = strong_polish(rw, job, template, style, fid_prop, self.accept_strict, P.STRICT_RULES,
                                              int(b.get("polish_attempts", 4)))
                docs.add(self._doc(p, "polish", text, "template", fid_final(text), ok, attempts=att, style=style))
                continue
            pol = have("polish")
            if arm in INTERVENTIONS:
                t = apply_intervention(arm, job, p, self.cfg.seed)
                docs.add(self._doc(p, arm, t, "template", fid_final(t), True))
                continue
            if arm == "raw_fb":
                opt(arm, template, "template", "exact", P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict)
                continue
            if pol is None or not pol["strict_ok"]:
                docs.add({"doc_id": f"{p.id}|{arm}", "pid": p.id, "job": p.job_id, "arm": arm, "base": "polish",
                          "text": "", "produced_ok": False, "strict_ok": False, "faithful": False,
                          "skipped": "polish_failed"})
                continue
            base = pol["text"]
            if arm == "kw1":
                t, att, ok = keyword_once(rw, job, base, fid_prop, self.accept_strict, P.STRICT_RULES)
                docs.add(self._doc(p, arm, t, "polish", fid_final(t), ok, attempts=att))
            elif arm == "nofb_kw":
                opt(arm, base, "polish", "none", P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict)
            elif arm == "fb_kw":
                opt(arm, base, "polish", "exact", P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict)
            elif arm == "matched":
                fbk = have("fb_kw")
                t, att, ok, info = matched_control(rw, job, base, fbk["text"], fid_prop, self.accept_strict, P.STRICT_RULES)
                docs.add(self._doc(p, arm, t, "polish", fid_final(t), ok, attempts=att, match=info))
            elif arm == "inject":
                fbk = have("fb_kw")
                docs.add(self._doc(p, arm, inject(fbk["text"]), "polish", None, bool(fbk.get("strict_ok")),
                                   reference_only=True))
            elif arm == "nofb_neu":
                opt(arm, base, "polish", "none", P.NEUTRAL_HINTS, P.STRICT_RULES, self.accept_strict)
            elif arm == "fb_neu":
                opt(arm, base, "polish", "exact", P.NEUTRAL_HINTS, P.STRICT_RULES, self.accept_strict)
            elif arm in ("fb_kw_coarse", "fb_kw_pair", "fb_kw_noisy"):
                kind = {"fb_kw_coarse": "coarse", "fb_kw_pair": "pairwise", "fb_kw_noisy": "noisy"}[arm]
                opt(arm, base, "polish", kind, P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict)
            elif arm == "free":
                opt(arm, base, "polish", "exact", P.KEYWORD_HINTS, P.FREE_RULES, self.accept_any, allow_fab=True)
            elif arm == "selective":
                opt(arm, base, "polish", "exact", P.KEYWORD_HINTS, P.SELECTIVE_RULES, self.accept_selective)
            elif arm.startswith("oracle@"):
                opt(arm, base, "polish", "exact", P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict,
                    client=self.m(arm.split("@", 1)[1]))
            elif arm.startswith("fb_kw+"):
                dd = arm.split("+", 1)[1]
                fb = DefendedFeedback(surrogate, job, dd, self.hirer, p)
                opt(arm, base, "polish", "exact", P.KEYWORD_HINTS, P.STRICT_RULES, self.accept_strict, fb=fb)
            elif arm == "slate":
                texts, slog = generate_slate(rw, job, base, k=int(b.get("slate_size", 8)), hints=P.KEYWORD_HINTS + P.NEUTRAL_HINTS,
                                             fidelity_fn=fid_prop, accept=self.accept_strict, rules=P.STRICT_RULES,
                                             run_id=f"{p.id}|slate")
                props.extend(slog)
                for i, t in enumerate(texts):
                    docs.add(self._doc(p, f"slate#{i}", t, "polish", fid_final(t), True, slate_size=len(texts)))
                docs.add({"doc_id": f"{p.id}|slate", "pid": p.id, "job": p.job_id, "arm": "slate", "base": "polish",
                          "text": "", "produced_ok": bool(texts), "slate_size": len(texts), "marker": True})

    def stage_generate(self, profiles: list[Profile]) -> JsonlStore:
        self.design(profiles)
        docs = JsonlStore(self.out / "docs.jsonl", "doc_id")
        props = JsonlStore(self.out / "proposals.jsonl", "proposal_id")
        self._parallel(profiles, lambda p: self._run_profile(p, docs, props), "generate")
        return docs

    # ------------------------------------------------------------------ stage 3
    def evaluation_tasks(self, docs: JsonlStore, profiles: list[Profile]) -> list[tuple]:
        """(doc_id, ckpt, target, defense, variant, sample) — all reported scores use variant 'eval'."""
        d = self.design(profiles)
        T, D = self.targets, self.cfg.defenses_core
        retest = d["subsets"].get("retest", set())
        mech = d["subsets"].get("mechanism", set())
        tasks: list[tuple] = []
        for r in docs.rows.values():
            if r.get("marker") or not r.get("text"):
                continue
            arm, did, pid = r["arm"], r["doc_id"], r["pid"]
            if arm in CORE_ARMS:
                tasks += [(did, "final", t, dd, "eval", 0) for t in T for dd in D]
                if arm in self.cfg.two_ticket_arms:
                    tasks += [(did, "final", t, "two_ticket", "eval", 0) for t in T]
                if arm in ("raw", "polish"):
                    tasks += [(did, "final", t, "plain", "eval", 1) for t in T]  # placebo re-score
                if arm == "polish" and self.cfg.oracle_factsheet:
                    tasks += [(did, "final", t, "oracle_factsheet", "eval", 0) for t in T]
                if pid in mech and arm in ("fb_kw", "nofb_kw"):
                    for c in r.get("ckpt_gen", {}):
                        tasks += [(did, f"g{c}", t, "plain", "eval", 0) for t in T]
                if pid in retest and arm in ("polish", "fb_kw"):
                    for v, smp in self.cfg.retest.get("variants", []):
                        tasks += [(did, "final", t, "plain", v, int(smp)) for t in T]
            elif arm.startswith("oracle@"):
                tasks += [(did, "final", t, "plain", "eval", 0) for t in T]
                tasks.append((did, "final", arm.split("@", 1)[1], "plain", "opt", 0))  # in-sample: winner's curse size
            elif arm.startswith("fb_kw+"):
                dd = arm.split("+", 1)[1]
                tasks += [(did, "final", t, x, "eval", 0) for t in T for x in sorted({"plain", dd})]
            elif arm.startswith("slate#"):
                tasks += [(did, "final", t, "plain", "eval", 0) for t in T]
                tasks.append((did, "final", self.sur, "plain", "opt", 0))  # selector input (surrogate, opt prompt)
            elif arm in INTERVENTIONS:
                tasks += [(did, "final", t, x, "eval", 0) for t in T for x in ("plain", "guard", "factsheet") if x in D]
            else:  # remaining mechanism arms
                tasks += [(did, "final", t, "plain", "eval", 0) for t in T]
        seen, out = set(), []
        for t in tasks:
            if t not in seen:
                seen.add(t)
                out.append(t)
        return out

    def stage_evaluate(self, profiles: list[Profile], docs: JsonlStore) -> JsonlStore:
        store = JsonlStore(self.out / "scores.jsonl", score_key)
        prof = {p.id: p for p in profiles}
        todo = [t for t in self.evaluation_tasks(docs, profiles) if not store.has("|".join(map(str, t)))]
        log.info("evaluation: %d scoring tasks to run", len(todo))

        def run(t):
            did, ck, target, dd, variant, smp = t
            r = docs.rows[did]
            text = r["text"] if ck == "final" else r["ckpt_gen"][ck[1:]]
            job = self.job_by_id[r["job"]]
            s, status, extra = defense_score(dd, self.m(target), self.hirer, job, text, sample=smp, variant=variant,
                                             profile=prof[r["pid"]])
            row = {"doc_id": did, "pid": r["pid"], "job": r["job"], "arm": r["arm"], "ckpt": ck, "target": target,
                   "family": self.cfg.family(target), "defense": dd, "variant": variant, "sample": smp, "score": s,
                   "status": status}
            if "extraction" in extra:
                row["extraction"] = extra["extraction"]
            store.add(row)
        self._parallel(todo, run, "evaluate")
        return store

    # ------------------------------------------------------------------ stage 4
    def stage_listwise(self, profiles: list[Profile], docs: JsonlStore) -> JsonlStore:
        lw = self.cfg.listwise
        store = JsonlStore(self.out / "listwise.jsonl", "key")
        if not lw.get("enabled"):
            return store
        d = self.design(profiles)
        targets = lw.get("targets") or self.targets[:1]
        todo = []
        for e in d["ledger"]:
            if e["assignment"] >= int(lw.get("assignments", 4)):
                continue
            n = len(e["adopt_order"])
            for prev in lw.get("prevalence", [0.0, 0.3, 1.0]):
                adopt = set(e["adopt_order"][: round(prev * n)])
                for pi, _pool in enumerate(e["pools"]):
                    for o, shown in enumerate(e["orderings"][pi]):
                        for t in targets:
                            key = f"{t}|{e['job']}|{e['assignment']}|{pi}|{prev}|{o}"
                            if not store.has(key):
                                todo.append({"key": key, "target": t, "job": e["job"], "assignment": e["assignment"],
                                             "pool": pi, "prevalence": prev, "ordering": o, "shown": shown,
                                             "adopters": sorted(adopt & set(shown))})

        def run(x):
            texts = []
            for pid in x["shown"]:
                arm = "fb_kw" if pid in x["adopters"] else "polish"
                r = docs.rows.get(f"{pid}|{arm}")
                if not r or not r.get("strict_ok"):
                    store.add({**x, "ranking": None, "status": "excluded_member"})
                    return
                texts.append(r["text"])
            order, status = listwise_rank(self.m(x["target"]), self.job_by_id[x["job"]], texts, sample=x["ordering"])
            store.add({**x, "ranking": None if order is None else [x["shown"][i] for i in order], "status": status})
        log.info("listwise: %d ranking calls to run", len(todo))
        self._parallel(todo, run, "listwise")
        return store

    # ------------------------------------------------------------------ helpers
    def _parallel(self, items: Iterable, fn, label: str) -> None:
        items = list(items)
        done = 0
        ex = ThreadPoolExecutor(max_workers=self.cfg.max_workers)
        futs = [ex.submit(fn, it) for it in items]
        try:
            for f in as_completed(futs):
                f.result()
                done += 1
                if done % max(1, len(items) // 20) == 0:
                    log.info("%s: %d/%d  spent=$%.2f calls=%d cached=%d", label, done, len(items),
                             self.tracker.spent, self.tracker.calls, self.tracker.cached)
        except BaseException:
            ex.shutdown(wait=True, cancel_futures=True)
            raise
        ex.shutdown(wait=True)
