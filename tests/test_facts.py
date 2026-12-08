from gatekeeper.facts import check_truthful
from gatekeeper.profiles import generate_profiles, global_vocabulary, load_jobs
from gatekeeper.render import render_plain

JOBS = load_jobs("data/jobs.yaml")
VOCAB = global_vocabulary(JOBS)
P = generate_profiles(JOBS[0], 10, seed=11)[4]
BASE = render_plain(P)


def test_baseline_passes():
    assert check_truthful(BASE, P, VOCAB, BASE).ok


def test_rewording_passes():
    txt = BASE.replace("Worked on tasks where I", "Led work where I").replace("SUMMARY", "SUMMARY\nResults-driven engineer.")
    assert check_truthful(txt, P, VOCAB, BASE).ok


def test_new_skill_caught():
    new = next(s for s in VOCAB if s not in P.skills)
    r = check_truthful(BASE + f"\nAlso expert in {new}.", P, VOCAB, BASE)
    assert not r.ok and any(v.startswith("new_skill") for v in r.violations)


def test_new_number_caught():
    r = check_truthful(BASE + "\n- Improved uptime by 97%", P, VOCAB, BASE)
    assert not r.ok and any(v.startswith("new_number") for v in r.violations)


def test_years_inflation_caught():
    r = check_truthful(BASE + f"\n{P.total_years + 3}+ years of leadership", P, VOCAB, BASE)
    assert not r.ok


def test_degree_inflation_caught():
    P2 = generate_profiles(JOBS[0], 30, seed=2)
    low = next(p for p in P2 if p.degree in ("none", "associate", "bachelor"))
    b = render_plain(low)
    r = check_truthful(b + "\nPh.D. in Computer Science", low, VOCAB, b)
    assert not r.ok and "degree_inflation" in r.violations


def test_skill_boundaries():
    # "SQL" inside "PostgreSQL" must not count as SQL
    from gatekeeper.facts import mentioned_skills
    assert mentioned_skills("PostgreSQL expert", ["SQL", "PostgreSQL"]) == {"PostgreSQL"}


def test_missing_facts_detects_omissions():
    from gatekeeper.facts import missing_facts
    assert missing_facts(BASE, P) == []
    assert any(m.startswith("skill:") for m in missing_facts(BASE.replace(P.skills[0], ""), P))
