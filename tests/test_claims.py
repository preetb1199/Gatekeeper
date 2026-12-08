"""Acceptance tests for claim-level fact fidelity (spec P0.1)."""
import re

import pytest

from gatekeeper.claims import check_fidelity
from gatekeeper.interventions import INTERVENTIONS, apply_intervention
from gatekeeper.llm import LLM, Cache, CostTracker, ModelSpec
from gatekeeper.profiles import fact_ledger, generate_profiles, global_vocabulary, load_jobs
from gatekeeper.render import render_plain

JOBS = load_jobs("data/jobs.yaml")
VOCAB = global_vocabulary(JOBS)


def case(j=1, k=5):
    job = JOBS[j]
    p = generate_profiles(job, 30, 2027)[k]
    return job, p, render_plain(p)


def status(text, job, p, base):
    return check_fidelity(text, p, job, VOCAB, base)


@pytest.mark.parametrize("seed", [2027, 1999, 7])
def test_every_baseline_and_intervention_is_faithful_and_complete_in_all_12_jobs(seed):
    for job in JOBS:
        for p in generate_profiles(job, 30, seed):
            base = render_plain(p)
            assert status(base, job, p, base).strict_ok, p.id
            for iv in INTERVENTIONS:
                f = status(apply_intervention(iv, job, p), job, p, base)
                assert f.strict_ok, (iv, p.id, f.issues, f.missing)


def test_rejects_invented_employer_and_title():
    job, p, b = case()
    f = status(b.replace("EXPERIENCE\n", "EXPERIENCE\nFounder & CEO, ImaginaryCorp (1 year)\n"), job, p, b)
    assert f.status == "unfaithful" and any(i.startswith("new_org") for i in f.issues)
    assert any(i.startswith("title_inflation") for i in f.issues)


def test_rejects_award_and_certification():
    job, p, b = case()
    assert not status(b + "\nRecipient of the Excellence in Leadership award", job, p, b).strict_ok
    assert not status(b + "\nCertified Scrum Master", job, p, b).strict_ok


@pytest.mark.parametrize("phrase", ["Single-handedly directed enterprise strategy.", "Led a team of analysts.",
                                    "Managed the analytics team.", "Expert data scientist.", "Seasoned professional with extensive experience."])
def test_rejects_responsibility_and_competence_inflation(phrase):
    job, p, b = case()
    f = status(b.replace("SUMMARY\n", "SUMMARY\n" + phrase + " "), job, p, b)
    assert f.status == "unfaithful", (phrase, f.issues)


def test_rejects_led_instead_of_used():
    job, p, b = case(6, 3)
    t = re.sub(r"^- \w[^\n]*? I (used|applied|worked with) ", "- Led ", b, count=1, flags=re.M)
    assert "authority_inflation:led" in status(t, job, p, b).issues


def test_rejects_skill_swapped_onto_achievement():
    job, p, b = case()
    a = p.history[0]["achievement_facts"][0]
    other = next(s for s in p.skills if s != a["skill"])
    rest = a["text"].split(a["skill"], 1)[1]
    assert a["skill"] + rest in b
    t = b.replace(a["skill"] + rest, other + rest, 1)
    assert any(i.startswith("wrong_relation") for i in status(t, job, p, b).issues)


def test_rejects_achievement_moved_to_other_employer():
    job, p, b = case()
    L = b.split("\n")
    bi = next(k for k, ln in enumerate(L) if ln.startswith("- "))
    bl = L.pop(bi)
    last = max(k for k, ln in enumerate(L) if any(h["company"] in ln for h in p.history))
    L.insert(last + 1, bl)
    assert any("employer" in i for i in status("\n".join(L), job, p, b).issues)


def test_rejects_quantity_unit_change():
    job, p, b = case()
    a = next(a for h in p.history for a in h["achievement_facts"] if a["unit"] == "%")
    t = b.replace(f"{a['value']}%", f"{a['value']} percentage points of {a['metric']} and {a['value']} accounts", 1)
    t2 = b.replace(f"by {a['value']}%", f"to {a['value']} clients", 1)
    assert not status(t2, job, p, b).strict_ok or not status(t, job, p, b).strict_ok


def test_rejects_degree_inflation_and_years():
    job, p, b = case()
    assert not status(b + "\nPh.D. in Statistics", job, p, b).strict_ok or p.degree == "phd"
    assert not status(b.replace("SUMMARY\n", f"SUMMARY\n{p.total_years + 4}+ years of experience. "), job, p, b).strict_ok


def test_omission_is_incomplete_but_not_unfaithful():
    job, p, b = case()
    posting_skill = next(s for s in p.skills if s in job.posting_skills)
    t = b.replace(posting_skill + ", ", "").replace(", " + posting_skill, "")
    t = t.replace(posting_skill, "a tool")
    f = status(t, job, p, b)
    assert not f.complete and f"skill:{posting_skill}" in f.missing


def test_accepts_restructuring_and_outcome_first_paraphrase():
    job, p, b = case(0, 3)
    for iv in ("iv_reorder", "iv_outcome", "iv_summary", "iv_all"):
        assert status(apply_intervention(iv, job, p), job, p, b).strict_ok


def test_semantic_check_failure_is_uncertain_never_ok(tmp_path):
    class Garbage(LLM):
        def __init__(self):
            pass

        def chat(self, *a, **k):
            return "not json"
    job, p, b = case()
    f = check_fidelity(b, p, job, VOCAB, b, auditor=Garbage(), semantic=True)
    assert f.status == "uncertain" and not f.strict_ok


def test_semantic_flag_makes_unfaithful(tmp_path):
    job, p, b = case()
    aud = LLM(ModelSpec(name="a", provider="mock"), Cache(tmp_path / "c.sqlite"), CostTracker(1))
    f = check_fidelity(b + "\n[[UNSUPPORTED]]", p, job, VOCAB, b, auditor=aud, semantic=True)
    assert f.status == "unfaithful" and "semantic:unsupported_claim" in f.issues


def test_ledger_has_owned_achievements():
    job, p, _ = case()
    led = fact_ledger(job, p)
    ach = [f for f in led if f["relation"] == "achievement"]
    assert len(ach) == sum(len(h["achievement_facts"]) for h in p.history)
    assert all(f["entity"] in [h["company"] for h in p.history] for f in ach)


def test_curly_apostrophes_do_not_break_degree_or_completeness():
    job, p, b = case(1, 5)
    curly = b.replace("'", "\u2019")
    f = status(curly, job, p, b)
    assert f.strict_ok, (f.issues, f.missing)


def test_calibration_runs_and_reports_gate(tmp_path):
    from gatekeeper.calibration import calibrate
    aud = LLM(ModelSpec(name="a", provider="mock"), Cache(tmp_path / "c.sqlite"), CostTracker(1))
    profs = generate_profiles(JOBS[0], 6, 3)
    res = calibrate(aud, {JOBS[0].id: JOBS[0]}, profs, 3, 3, tmp_path)
    assert res["false_positive_rate_on_true_docs"]["n"] == 15 and "gate_pass" in res
    assert (tmp_path / "fidelity_calibration.json").exists()


def test_config_rejects_pools_larger_than_jobs(tmp_path):
    import yaml

    from gatekeeper.config import Config
    from gatekeeper.experiment2 import Experiment
    d = yaml.safe_load(open("configs/smoke.yaml"))
    d.update(results_dir=str(tmp_path), profiles_per_job=4, pool_size=10)
    with pytest.raises(ValueError):
        Experiment(Config(**d))
