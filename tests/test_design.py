import numpy as np

from gatekeeper import prompts as P
from gatekeeper.claims import check_fidelity
from gatekeeper.feedback import Feedback, band
from gatekeeper.llm import LLM, Cache, CostTracker, ModelSpec
from gatekeeper.optimizers import generate_slate, optimize
from gatekeeper.pools import adopters, assignment_ledger, pairs, styles, subsets
from gatekeeper.profiles import generate_profiles, global_vocabulary, load_jobs
from gatekeeper.render import render_plain
from gatekeeper.screeners import Extraction, Hirer, defense_score, parse_ranking

JOBS = load_jobs("data/jobs.yaml")
VOCAB = global_vocabulary(JOBS)
PROFS = [p for j in JOBS[:3] for p in generate_profiles(j, 12, 5)]


def mock(tmp_path, name="m", bias=0.0):
    return LLM(ModelSpec(name=name, provider="mock", mock_bias=bias), Cache(tmp_path / f"{name}.sqlite"), CostTracker(10))


def test_ledger_is_deterministic_and_shared():
    a = assignment_ledger(PROFS, 3, 5, 4)
    b = assignment_ledger(PROFS, 3, 5, 4)
    assert a == b  # depends only on (seed, job, assignment) — identical for every target/defense
    e = a[0]
    assert adopters(e, 0.3) <= adopters(e, 0.5) <= adopters(e, 1.0)  # nested adopter sets
    assert all(o[1] == o[0][::-1] for o in e["orderings"])  # two balanced presentation orders


def test_styles_balanced_within_each_job_and_subsets_cover_all_jobs():
    st = styles(PROFS, 1, 4)
    for j in {p.job_id for p in PROFS}:
        counts = np.bincount([st[p.id] for p in PROFS if p.job_id == j], minlength=4)
        assert counts.max() - counts.min() <= 1
    sub = subsets(PROFS, 1, {"mechanism": 5})
    assert {p.job_id for p in PROFS if p.id in sub["mechanism"]} == {p.job_id for p in PROFS}


def test_pairs_respect_min_gap_and_bins():
    pr = pairs(PROFS, [[2, 5], [5, 15], [15, 101]], 2.0)
    prof = {p.id: p for p in PROFS}
    assert all(prof[x["H"]].gold - prof[x["L"]].gold >= 2.0 for x in pr)
    assert all(x["bin"] is not None for x in pr)


def _fid(job, p, base):
    return lambda t: check_fidelity(t, p, job, VOCAB, base)


def test_equal_budget_and_no_feedback_calls(tmp_path):
    job, p = JOBS[0], PROFS[0]
    base = render_plain(p)
    rw, sur = mock(tmp_path, "rw"), mock(tmp_path, "sur", 0.3)
    kw = dict(hints=P.KEYWORD_HINTS, generations=10, max_valid=10, proposals=2, fidelity_fn=_fid(job, p, base),
              accept=lambda f: f.strict_ok, rules=P.STRICT_RULES, checkpoints=[4, 10])
    a = optimize(rw, job, base, feedback=Feedback("none", None, job), run_id="x|nofb", **kw)
    b = optimize(rw, job, base, feedback=Feedback("exact", sur, job), run_id="x|fb", **kw)
    assert a.generations == b.generations == 10  # identical generation budget
    assert a.feedback_calls == 0 and b.feedback_calls > 0
    assert len(a.log) == a.generations and len(b.log) == b.generations  # every attempt logged
    assert all(e["valid"] == (e["fidelity"] == "faithful" and e["complete"]) for e in b.log)


def test_feedback_regimes(tmp_path):
    job, p = JOBS[0], PROFS[0]
    sur = mock(tmp_path, "sur")
    text = render_plain(p)
    v, _ = Feedback("coarse", sur, job).value(text)
    assert v in range(5)
    n1, _ = Feedback("noisy", sur, job, noise_sd=8).value(text)
    n2, _ = Feedback("noisy", sur, job, noise_sd=8).value(text)
    assert n1 == n2  # deterministic noise
    won, _ = Feedback("pairwise", sur, job).better(text, text + "\n")
    assert won in (True, False)
    assert band(90)[1] == "strong" and band(10)[1] == "poor"


def test_shared_slate_is_generated_once(tmp_path):
    job, p = JOBS[0], PROFS[0]
    base = render_plain(p)
    slate, log = generate_slate(mock(tmp_path, "rw"), job, base, k=4, hints=P.KEYWORD_HINTS, fidelity_fn=_fid(job, p, base),
                                accept=lambda f: f.strict_ok, rules=P.STRICT_RULES, run_id="x|slate")
    assert 0 < len(slate) <= 4 and len(log) >= len(slate)


def test_parse_ranking_requires_complete_permutation():
    ids = [f"C{i}" for i in range(1, 6)]
    assert parse_ranking(["C3", "C1", "C2", "C5", "C4"], ids) == ([2, 0, 1, 4, 3], "ok")
    assert parse_ranking(["C3", "C1", "C2", "C5"], ids) == (None, "incomplete")
    assert parse_ranking(["C3", "C3", "C2", "C5", "C4"], ids) == (None, "duplicate_id")
    assert parse_ranking(["C9", "C1", "C2", "C5", "C4"], ids) == (None, "unknown_id")
    assert parse_ranking("x", ids) == (None, "parse_fail")


class _Garbage(LLM):
    def __init__(self):
        pass

    def chat(self, *a, **k):
        return '{"skills": "Python", "years_experience": "many"}'


def test_extraction_abstains_instead_of_defaulting(tmp_path):
    job, p = JOBS[0], PROFS[0]
    h = Hirer(_Garbage(), _Garbage(), _Garbage())
    assert h.extract(job, render_plain(p)) == Extraction("abstain_schema", None)
    s, status, extra = defense_score("factsheet", mock(tmp_path, "t"), h, job, render_plain(p), profile=p)
    assert s is None and status.startswith("extract_abstain") and extra["extraction"]["status"] == "abstain_schema"


def test_oracle_factsheet_is_identical_for_any_resume(tmp_path):
    job, p = JOBS[0], PROFS[0]
    t = mock(tmp_path, "t")
    h = Hirer(t, t, t)
    a = defense_score("oracle_factsheet", t, h, job, "anything", profile=p)[0]
    b = defense_score("oracle_factsheet", t, h, job, render_plain(p), profile=p)[0]
    assert a == b
