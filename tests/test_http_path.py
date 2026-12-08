import json

import yaml

from gatekeeper import llm as llm_mod
from gatekeeper.cli import main

from .fake_openai import State, start


def test_real_http_path_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod.time, "sleep", lambda s: None)
    srv = start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
    cfg = yaml.safe_load(open("configs/smoke.yaml"))
    for name in cfg["models"]:
        cfg["models"][name] = {"provider": "vllm", "base_url": url, "model": "strict" if name == "mock_t2" else "m",
                               "temperature": 0.0, "price_in": 1.0, "price_out": 1.0, "family": name}
    cfg.update({"run_name": "http", "results_dir": str(tmp_path), "budget_usd": 50, "n_jobs": 2, "profiles_per_job": 5, "pool_size": 5,
                "budget": {"generations": 3, "max_valid": 3, "proposals": 2, "checkpoints": [3], "slate_size": 2, "polish_attempts": 2},
                "subsets": {"mechanism": 2, "defense_aware": 1, "retest": 1},
                "pools": {"assignments": 3, "prevalence": [0.0, 0.4], "gap_bins": [[2, 15], [15, 101]], "min_gap": 2.0},
                "listwise": {"enabled": True, "targets": None, "assignments": 1, "prevalence": [0.0]}})
    p = tmp_path / "http.yaml"
    p.write_text(yaml.safe_dump(cfg))
    assert main(["run", str(p)]) == 0
    out = tmp_path / "http"
    f = json.loads((out / "findings.json").read_text())
    assert f["secondary"]["missingness"]["overall_failure_rate"] == 0.0
    assert f["cost"]["spent_usd"] > 0 and State.calls > 50
    docs = [json.loads(x) for x in (out / "docs.jsonl").read_text().splitlines()]
    assert all(not d["text"].lower().startswith("here is") for d in docs if d.get("text"))
    assert (out / "manifest.json").exists()
    srv.shutdown()
