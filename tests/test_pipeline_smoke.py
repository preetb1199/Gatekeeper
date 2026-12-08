import csv
import json

from gatekeeper.cli import main

VALID = {"PASS", "FAIL", "INCONCLUSIVE", "NOT_ESTIMABLE"}


def _cfg(tmp_path):
    cfg = tmp_path / "smoke.yaml"
    cfg.write_text(open("configs/smoke.yaml").read().replace("run_name: smoke", "run_name: smoke_test")
                   + f"\nresults_dir: {tmp_path / 'results'}\n")
    return cfg, tmp_path / "results" / "smoke_test"


def test_smoke_end_to_end_resumable_and_guarded(tmp_path):
    cfg, out = _cfg(tmp_path)
    assert main(["run", str(cfg)]) == 0
    f = json.loads((out / "findings.json").read_text())
    C = f["confirmatory"]
    assert set(C) == {"C1", "C2", "C3", "C4"} and all(c["verdict"] in VALID for c in C.values())
    # verdicts are consistent with Holm-adjusted p
    for c in C.values():
        if c["verdict"] == "PASS":
            assert c["p_holm"] < 0.05
    S = f["secondary"]
    for k in ("contrasts", "gap_bins", "selection", "theory", "slate", "factorial", "granularity", "oracle_transfer",
              "defense_aware", "defense_frontier", "rubric_robustness", "noise", "listwise", "fidelity", "missingness"):
        assert k in S, k
    assert S["listwise"]["complete_permutation_rate"] == 1.0
    assert S["fidelity"]["free"]["unfaithful"] > 0          # the unconstrained arm is caught
    assert S["fidelity"]["fb_kw"]["strict_ok"] == S["fidelity"]["fb_kw"]["n"]
    assert "MOCK" in (out / "FINAL_REPORT.md").read_text()
    assert (out / "macros.tex").exists()                    # mock macros never written into paper/
    # every reported score uses the held-out prompt except the explicitly in-sample/selector rows
    rows = [json.loads(x) for x in (out / "scores.jsonl").read_text().splitlines()]
    opt_rows = [r for r in rows if r["variant"] == "opt"]
    assert opt_rows and all(r["arm"].startswith(("oracle@", "slate#")) for r in opt_rows)
    # resumability: second run makes zero new model calls and reproduces the estimates
    assert main(["run", str(cfg)]) == 0
    f2 = json.loads((out / "findings.json").read_text())
    assert f2["cost"]["api_calls"] == 0
    assert f2["confirmatory"]["C1"]["est"] == C["C1"]["est"]


def test_missing_arm_is_not_estimable(tmp_path):
    cfg, out = _cfg(tmp_path)
    assert main(["run", str(cfg)]) == 0
    docs = [json.loads(x) for x in (out / "docs.jsonl").read_text().splitlines()]
    (out / "docs.jsonl").write_text("\n".join(json.dumps(d) for d in docs if d["arm"] != "nofb_kw") + "\n")
    assert main(["analyse", str(cfg)]) == 0
    f = json.loads((out / "findings.json").read_text())
    assert f["confirmatory"]["C1"]["verdict"] == "NOT_ESTIMABLE"
    assert f["confirmatory"]["C2"]["verdict"] == "NOT_ESTIMABLE"


def test_human_package_and_analysis_round_trip(tmp_path):
    cfg, out = _cfg(tmp_path)
    assert main(["run", str(cfg)]) == 0
    assert main(["human-package", str(cfg)]) == 0
    hd = out / "human_eval"
    for n in ("same", "between", "audit"):
        assert (hd / f"annotate_{n}.html").exists() and (hd / f"{n}_KEY_do_not_share.csv").exists()
        assert (hd / f"annotate_{n}.html").read_text().count("</script>") == 1
    for r in ("R1", "R2"):
        for name, qs in (("same", ["clarity", "professional", "rubric", "equivalent"]), ("between", ["shortlist"]),
                         ("audit", ["unsupported", "inflated", "relation", "omitted"])):
            key = list(csv.DictReader(open(hd / f"{name}_KEY_do_not_share.csv")))
            with open(hd / "annotations" / f"{name}_{r}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["rater", "item_id", "display_order", *qs, "comment"])
                for i, k in enumerate(key):
                    if name == "same":
                        ans = [k["optimised_side"], k["optimised_side"], "Tie", "Same facts"]
                    elif name == "between":
                        ans = [k["weaker_side"] if k["condition"] == "treatment" else ("A" if k["weaker_side"] == "B" else "B")]
                    else:
                        ans = ["No", "No", "No", "No"]
                    w.writerow([r, k["item_id"], i + 1, *ans, ""])
    assert main(["human-analyse", str(cfg)]) == 0
    h = json.loads((hd / "human_findings.json").read_text())
    assert h["same_candidate"]["by_pair_type"]["polish_vs_fb_kw"]["clarity"]["est"] == 1.0
    assert h["between"]["overall"]["human_effect"] == 1.0
    assert h["audit"]["population_weighted_unfaithful_rate_accepted_finals"] == 0.0
