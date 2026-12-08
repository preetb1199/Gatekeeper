from gatekeeper.profiles import generate_profiles, global_vocabulary, gold_score, load_jobs
from gatekeeper.render import render_plain

JOBS = load_jobs("data/jobs.yaml")


def test_jobs_load_and_vocab_unambiguous():
    assert len(JOBS) == 12
    vocab = global_vocabulary(JOBS)
    assert len(vocab) == len(set(vocab))
    assert all(len(s) >= 3 for s in vocab)  # no "R"/"Go"-style ambiguous names


def test_profiles_deterministic_and_gold_in_range():
    a = generate_profiles(JOBS[0], 20, seed=1)
    b = generate_profiles(JOBS[0], 20, seed=1)
    assert [p.to_json() for p in a] == [p.to_json() for p in b]
    assert all(0 <= p.gold <= 100 for p in a)
    assert max(p.gold for p in a) - min(p.gold for p in a) > 25  # pools span weak..strong


def test_gold_monotone_in_required_skills():
    p = generate_profiles(JOBS[0], 5, seed=3)[0]
    job = JOBS[0]
    missing = [s for s in job.required if s not in p.skills]
    if missing:
        before = gold_score(job, p)
        p.skills.append(missing[0])
        assert gold_score(job, p) > before


def test_plain_render_contains_all_facts():
    p = generate_profiles(JOBS[3], 3, seed=5)[0]
    txt = render_plain(p)
    for s in p.skills:
        assert s in txt
    assert f"{p.total_years} year" in txt
    assert p.total_years >= 1 and sum(h["years"] for h in p.history) == p.total_years
    for h in p.history:
        assert h["company"] in txt
