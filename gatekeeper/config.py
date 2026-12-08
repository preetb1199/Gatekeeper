"""Study configuration (schema 2.0). Every knob that changes the design lives here and is hashed into the
run fingerprint and the manifest."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SCHEMA_VERSION = "2.0"


@dataclass
class Config:
    run_name: str
    seed: int
    jobs_file: str
    models: dict[str, dict[str, Any]]
    roles: dict[str, Any]
    n_jobs: int | None = None
    profiles_per_job: int = 30
    pool_size: int = 10
    top_k: int = 3
    budget_usd: float = 400.0
    max_workers: int = 8
    rate_per_min: int = 300
    results_dir: str = "results"
    phase: str = "confirmatory"          # pilot | confirmatory | smoke
    budget: dict[str, Any] = field(default_factory=lambda: {
        "generations": 24, "max_valid": 24, "proposals": 4, "checkpoints": [4, 8, 16, 24],
        "slate_size": 8, "polish_attempts": 4})
    fidelity: dict[str, Any] = field(default_factory=lambda: {
        "semantic_on_proposals": True, "semantic_on_finals": True})
    subsets: dict[str, int] = field(default_factory=lambda: {"mechanism": 15, "defense_aware": 10, "retest": 8})
    mechanism_arms: list[str] = field(default_factory=lambda: [
        "nofb_neu", "fb_neu", "fb_kw_coarse", "fb_kw_pair", "fb_kw_noisy", "free", "raw_fb", "selective",
        "oracle", "slate", "interventions"])
    defenses_core: list[str] = field(default_factory=lambda: ["plain", "guard", "canonical", "factsheet"])
    two_ticket_arms: list[str] = field(default_factory=lambda: ["polish", "nofb_kw", "fb_kw"])
    oracle_factsheet: bool = True
    defense_aware: dict[str, Any] = field(default_factory=lambda: {"enabled": True, "defenses": ["factsheet", "canonical"]})
    feedback: dict[str, Any] = field(default_factory=lambda: {"noise_sd": 8.0})
    pools: dict[str, Any] = field(default_factory=lambda: {
        "assignments": 200, "prevalence": [0.0, 0.1, 0.3, 0.5, 1.0], "gap_bins": [[2, 5], [5, 15], [15, 101]],
        "min_gap": 2.0})
    listwise: dict[str, Any] = field(default_factory=lambda: {
        "enabled": True, "targets": None, "assignments": 4, "prevalence": [0.0, 0.3, 1.0]})
    retest: dict[str, Any] = field(default_factory=lambda: {"variants": [["eval", 2], ["para1", 0], ["para2", 0]]})
    stats: dict[str, Any] = field(default_factory=lambda: {
        "alpha": 0.05, "bootstrap": 4000, "noninferiority_margin_tau": 0.05, "partial_conjunction_u": 2,
        "confirmatory_families": None})
    human: dict[str, Any] = field(default_factory=lambda: {"n_same": 96, "n_between": 96, "n_audit": 150})

    @staticmethod
    def load(path: str | Path) -> "Config":
        with open(path) as f:
            raw = yaml.safe_load(f)
        return Config(**raw)

    @property
    def out(self) -> Path:
        return Path(self.results_dir) / self.run_name

    def fingerprint(self) -> str:
        d = {k: v for k, v in self.__dict__.items() if k not in ("budget_usd", "max_workers", "rate_per_min", "results_dir")}
        return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:12]

    def family(self, model: str) -> str:
        return str(self.models[model].get("family") or model)

    @property
    def confirmatory_families(self) -> list[str]:
        fams = self.stats.get("confirmatory_families")
        if fams:
            return list(fams)
        seen: dict[str, None] = {}
        for t in self.roles["targets"]:
            seen.setdefault(self.family(t), None)
        return list(seen)

    @property
    def confirmatory_targets(self) -> list[str]:
        """Confirmatory target models: explicit list if configured, else the first target per confirmatory family.

        Prevents silently double-weighting a vendor family (e.g. OpenAI when both gpt4o_mini and secondary
        gpt54_nano are present in roles.targets).
        """
        explicit = self.stats.get("confirmatory_targets")
        if explicit:
            return list(explicit)
        fams = set(self.confirmatory_families)
        chosen: list[str] = []
        seen_fams: set[str] = set()
        for t in self.roles["targets"]:
            fam = self.family(t)
            if fam in fams and fam not in seen_fams:
                chosen.append(t)
                seen_fams.add(fam)
        return chosen
