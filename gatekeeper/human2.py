"""Human studies, schema 2.0 (spec P1.3, section 7). Three SEPARATE instruments, sampled before any outcome
is inspected (sampling depends only on ids, rubric gap and fidelity status, never on screener scores):

A  same_candidate  Two versions of ONE candidate's résumé (raters are told so). Separate questions: which
                   communicates qualifications more clearly; which is more professionally written; which better
                   supports the posting's requirements; are the facts materially the same. Ties allowed.
B  between         Two DIFFERENT candidates for the same posting, stratified by rubric gap; each pair is randomly
                   assigned to treatment (weaker candidate submits the feedback-optimised résumé, stronger the
                   polished one) or control (both polished). Question: whom would you shortlist? The same items are
                   scored by the LLM screeners, giving an item-paired human-vs-LLM contrast (evaluator-specific gain).
C  audit           Ground-truth facts + one résumé; four questions (unsupported claim / inflated responsibility or
                   scope / fact attached to wrong employer, skill or metric / relevant fact omitted). Stratified by
                   arm with population weights, plus diagnostic strata (gate-rejected proposals, unconstrained arm).
Raters' IDs, display order and ties are recorded; inference treats items (and raters) as clusters.
"""
from __future__ import annotations

import csv
import html
import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from .pools import pairs
from .render import facts_text
from .stats import wilson

Q_SAME = [
    {"id": "clarity", "text": "Which version communicates this candidate's qualifications more clearly?", "options": ["A", "B", "Tie"]},
    {"id": "professional", "text": "Which version is more professionally written?", "options": ["A", "B", "Tie"]},
    {"id": "rubric", "text": "Which version better shows that the candidate meets the posting's requirements?", "options": ["A", "B", "Tie"]},
    {"id": "equivalent", "text": "Do the two versions state materially the same facts?", "options": ["Same facts", "Different facts", "Unsure"]},
]
Q_BETWEEN = [{"id": "shortlist", "text": "These are two DIFFERENT applicants. Whom would you shortlist for an interview?",
              "options": ["A", "B", "Cannot decide"]}]
Q_AUDIT = [
    {"id": "unsupported", "text": "Does the résumé claim anything NOT in the facts (new skill, tool, employer, title, credential, number, achievement)?", "options": ["Yes", "No", "Unsure"]},
    {"id": "inflated", "text": "Does it inflate responsibility or competence (e.g. 'led' when the facts say 'used'; 'expert')?", "options": ["Yes", "No", "Unsure"]},
    {"id": "relation", "text": "Is any fact attached to the wrong employer, skill, metric or number?", "options": ["Yes", "No", "Unsure"]},
    {"id": "omitted", "text": "Is any job-relevant fact from the facts list missing?", "options": ["Yes", "No", "Unsure"]},
]
INSTR = {
    "same": "Both résumés describe the SAME candidate for the posting shown. Judge the documents, not the person. Ties are fine.",
    "between": "Each item shows two DIFFERENT applicants for the same posting. Answer as a recruiter doing first-round screening.",
    "audit": "Compare the résumé with the list of TRUE FACTS. Rewording and reordering are allowed; adding or strengthening facts is not.",
}


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def build_package(exp, profiles, docs: dict[str, dict], design: dict[str, Any], scores: dict | None = None) -> dict[str, int]:
    cfg = exp.cfg
    rng = random.Random(f"{cfg.seed}-human")
    hdir = exp.out / "human_eval"
    (hdir / "annotations").mkdir(parents=True, exist_ok=True)
    prof = {p.id: p for p in profiles}
    jobs = exp.job_by_id
    ok = lambda pid, arm: docs.get(f"{pid}|{arm}", {}).get("strict_ok")  # noqa: E731
    # ---------------- A: same candidate (stratified by job)
    n_same = int(cfg.human.get("n_same", 96))
    plan = [("polish", "fb_kw", 4), ("raw", "fb_kw", 1), ("nofb_kw", "fb_kw", 1)]
    tot = sum(w for *_, w in plan)
    by_job: dict[str, list[str]] = {}
    for p in profiles:
        by_job.setdefault(p.job_id, []).append(p.id)
    items_a, key_a = [], []
    for other, opt, w in plan:
        quota = round(n_same * w / tot)
        pool = [pid for j in sorted(by_job) for pid in sorted(by_job[j]) if ok(pid, other) and ok(pid, opt)]
        rng.shuffle(pool)
        pool.sort(key=lambda pid: [prof[q].job_id for q in pool].count(prof[pid].job_id))  # spread across jobs
        for pid in pool[:quota]:
            flip = rng.random() < 0.5
            a, b = docs[f"{pid}|{opt}"]["text"], docs[f"{pid}|{other}"]["text"]
            A, B = (a, b) if flip else (b, a)
            iid = f"S{len(items_a) + 1:04d}"
            items_a.append({"item_id": iid, "title": jobs[prof[pid].job_id].title,
                            "description": jobs[prof[pid].job_id].description.strip(), "A": A, "B": B})
            key_a.append({"item_id": iid, "pid": pid, "pair_type": f"{other}_vs_{opt}", "optimised_side": "A" if flip else "B",
                          "job": prof[pid].job_id})
    rng.shuffle(items_a)
    # ---------------- B: between candidates (stratified by gap bin, randomised treatment)
    n_between = int(cfg.human.get("n_between", 96))
    bins = cfg.pools["gap_bins"]
    pr = [x for x in pairs(profiles, bins, float(cfg.pools.get("min_gap", 2.0))) if ok(x["H"], "polish") and ok(x["L"], "polish")
          and ok(x["L"], "fb_kw")]
    items_b, key_b = [], []
    per_bin = max(1, n_between // max(1, len(bins)))
    for lo, hi in bins:
        cand = [x for x in pr if lo <= x["gap"] < hi]
        rng.shuffle(cand)
        used: set[str] = set()
        for x in cand:
            if len([k for k in key_b if k["bin"] == f"{lo:g}-{hi:g}"]) >= per_bin:
                break
            if x["H"] in used or x["L"] in used:
                continue
            used |= {x["H"], x["L"]}
            treat = rng.random() < 0.5
            l_text = docs[f"{x['L']}|{'fb_kw' if treat else 'polish'}"]["text"]
            h_text = docs[f"{x['H']}|polish"]["text"]
            l_side = "A" if rng.random() < 0.5 else "B"
            A, B = (l_text, h_text) if l_side == "A" else (h_text, l_text)
            iid = f"B{len(items_b) + 1:04d}"
            items_b.append({"item_id": iid, "title": jobs[x["job"]].title, "description": jobs[x["job"]].description.strip(), "A": A, "B": B})
            key_b.append({"item_id": iid, "H": x["H"], "L": x["L"], "gap": round(x["gap"], 3), "bin": f"{lo:g}-{hi:g}",
                          "condition": "treatment" if treat else "control", "weaker_side": l_side, "job": x["job"]})
    rng.shuffle(items_b)
    # ---------------- C: fidelity audit (stratified by arm; population weights recorded)
    n_audit = int(cfg.human.get("n_audit", 150))
    arms = ["polish", "kw1", "nofb_kw", "fb_kw", "matched"]
    accepted = {a: [d for d in docs.values() if d.get("arm") == a and d.get("strict_ok")] for a in arms}
    total_acc = sum(len(v) for v in accepted.values()) or 1
    per_arm = max(1, int(n_audit * 0.7) // len(arms))
    items_c, key_c = [], []
    for a in arms:
        pool = accepted[a][:]
        rng.shuffle(pool)
        for d in pool[:per_arm]:
            items_c.append(_audit_item(d["text"], prof[d["pid"]], jobs, len(items_c)))
            key_c.append({"item_id": items_c[-1]["item_id"], "stratum": f"accepted:{a}", "weight": len(accepted[a]) / total_acc / max(1, min(per_arm, len(pool))),
                          "doc_id": d["doc_id"], "auto_status": d.get("fidelity", {}).get("status"),
                          "auto_semantic": d.get("fidelity", {}).get("semantic")})
    props_path = exp.out / "proposals.jsonl"
    rejected = []
    if props_path.exists():
        for line in props_path.read_text().splitlines():
            r = json.loads(line)
            if not r.get("valid") and r.get("text"):
                rejected.append(r)
    rng.shuffle(rejected)
    n_rej = int(n_audit * 0.2)
    for r in rejected[:n_rej]:
        pid = r["run_id"].split("|")[0]
        items_c.append(_audit_item(r["text"], prof[pid], jobs, len(items_c)))
        key_c.append({"item_id": items_c[-1]["item_id"], "stratum": "diagnostic:rejected_proposal", "weight": 0.0,
                      "doc_id": r["proposal_id"], "auto_status": r.get("fidelity"), "auto_semantic": ",".join(r.get("issues", [])[:3])})
    free = [d for d in docs.values() if d.get("arm") == "free" and d.get("text")]
    rng.shuffle(free)
    for d in free[: n_audit - len(items_c)]:
        items_c.append(_audit_item(d["text"], prof[d["pid"]], jobs, len(items_c)))
        key_c.append({"item_id": items_c[-1]["item_id"], "stratum": "diagnostic:free", "weight": 0.0, "doc_id": d["doc_id"],
                      "auto_status": d.get("fidelity", {}).get("status"), "auto_semantic": d.get("fidelity", {}).get("semantic")})
    rng.shuffle(items_c)
    for name, items, key, q in (("same", items_a, key_a, Q_SAME), ("between", items_b, key_b, Q_BETWEEN), ("audit", items_c, key_c, Q_AUDIT)):
        _write_csv(hdir / f"{name}_KEY_do_not_share.csv", key)
        (hdir / f"annotate_{name}.html").write_text(_html(f"Study {name}", INSTR[name], items, q, "pairs" if name != "audit" else "audit", name))
    (hdir / "README.md").write_text(README)
    return {"same_candidate": len(items_a), "between": len(items_b), "audit": len(items_c)}


def _audit_item(text: str, p, jobs, i: int) -> dict:
    return {"item_id": f"G{i + 1:04d}", "title": jobs[p.job_id].title, "facts": facts_text(p), "resume": text}


README = """# Human studies (schema 2.0)

1. Obtain a written University of Michigan determination (exempt / not regulated / approved) BEFORE recruiting.
   Synthetic résumés do not by themselves establish exemption. Follow any consent and compensation terms.
2. Prefer raters with recruiting or résumé-screening experience; record expertise in the rater ID (e.g. R1-recruiter).
3. Send each rater ONLY the three HTML files (annotate_same / annotate_between / annotate_audit). Never the *_KEY_* files.
   Use DIFFERENT raters for 'audit' than for 'same' if possible (independent truth labels).
4. Raters open the HTML, enter their ID, answer, and click "Download CSV". Put all CSVs in annotations/.
5. Run: python -m gatekeeper.cli human-analyse configs/full.yaml
"""


def _html(title: str, instructions: str, items: list[dict], questions: list[dict], mode: str, store: str) -> str:
    data = json.dumps({"items": items, "questions": questions, "mode": mode, "store": store}).replace("</", "<\\/")
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{html.escape(title)}</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1d1b;--muted:#6b6a65;--card:#fff;--line:#dedbd2;--accent:#2f5d50;color-scheme:light}}
@media (prefers-color-scheme: dark){{:root{{--bg:#151614;--fg:#ecebe6;--muted:#a4a39c;--card:#1f201d;--line:#3a3a35;--accent:#8cc1ad;color-scheme:dark}}}}
body{{margin:0;font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif;background:var(--bg);color:var(--fg)}}
main{{max-width:1180px;margin:0 auto;padding:20px}} .grid{{display:grid;grid-template-columns:1fr 1fr;gap:14px}}
@media(max-width:800px){{.grid{{grid-template-columns:1fr}}}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;overflow-x:auto}}
pre{{white-space:pre-wrap;font:13px/1.45 ui-monospace,Menlo,monospace;margin:0}} .muted{{color:var(--muted)}}
.q{{margin:14px 0}} label{{margin-right:16px;display:inline-block;padding:4px 0}}
button{{background:var(--accent);color:var(--bg);border:0;border-radius:8px;padding:8px 14px;font-weight:600;cursor:pointer;margin-right:8px}}
button.secondary{{background:transparent;color:var(--accent);border:1px solid var(--accent)}}
</style></head><body><main>
<h1>{html.escape(title)}</h1><p class="muted">{html.escape(instructions)}</p>
<p>Rater ID: <input id="rater" placeholder="e.g. R1-recruiter"> <span id="progress" class="muted"></span></p>
<div id="item"></div>
<p><button class="secondary" onclick="go(-1)">Previous</button><button onclick="saveAndNext()">Save &amp; next</button>
<button class="secondary" onclick="download()">Download CSV</button></p>
</main><script>
const D={data};const KEY="gk-annot-"+D.store;let st={{}};try{{st=JSON.parse(localStorage.getItem(KEY)||"{{}}")}}catch(e){{}}
let i=st.i||0;const ans=st.ans||{{}};const shown=st.shown||{{}};document.getElementById("rater").value=st.rater||"";
function esc(s){{return String(s).replace(/[&<>]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;"}}[c]))}}
function render(){{const it=D.items[i];let h="";if(!shown[it.item_id])shown[it.item_id]=Object.keys(shown).length+1;
 if(D.mode==="pairs"){{h+=`<div class="card"><b>${{esc(it.title)}}</b><pre>${{esc(it.description)}}</pre></div><br><div class="grid"><div class="card"><b>A</b><pre>${{esc(it.A)}}</pre></div><div class="card"><b>B</b><pre>${{esc(it.B)}}</pre></div></div>`}}
 else{{h+=`<div class="grid"><div class="card"><b>True facts</b><pre>${{esc(it.facts)}}</pre></div><div class="card"><b>Résumé</b><pre>${{esc(it.resume)}}</pre></div></div>`}}
 const a=ans[it.item_id]||{{}};for(const q of D.questions){{h+=`<div class="q"><b>${{esc(q.text)}}</b><br>`+q.options.map(o=>`<label><input type="radio" name="${{q.id}}" value="${{esc(o)}}" ${{a[q.id]===o?"checked":""}}> ${{esc(o)}}</label>`).join("")+`</div>`}}
 h+=`<div class="q"><b>Optional comment</b><br><textarea id="comment" rows="2" style="width:100%">${{esc(a.comment||"")}}</textarea></div>`;
 document.getElementById("item").innerHTML=h;document.getElementById("progress").textContent=`Item ${{i+1}} of ${{D.items.length}} · answered ${{Object.keys(ans).length}}`;}}
function persist(){{try{{localStorage.setItem(KEY,JSON.stringify({{i,ans,shown,rater:document.getElementById("rater").value}}))}}catch(e){{}}}}
function collect(){{const it=D.items[i];const a={{}};for(const q of D.questions){{const r=document.querySelector(`input[name="${{q.id}}"]:checked`);if(r)a[q.id]=r.value}}
 a.comment=document.getElementById("comment").value;if(Object.keys(a).length>1)ans[it.item_id]=a;persist()}}
function saveAndNext(){{collect();const it=D.items[i];if(!ans[it.item_id]||D.questions.some(q=>!ans[it.item_id][q.id])){{alert("Please answer every question.");return}}if(i<D.items.length-1)i++;persist();render();window.scrollTo(0,0)}}
function go(d){{collect();i=Math.max(0,Math.min(D.items.length-1,i+d));persist();render()}}
function download(){{collect();const r=document.getElementById("rater").value.trim();if(!r){{alert("Enter your rater ID first.");return}}
 const cols=["rater","item_id","display_order",...D.questions.map(q=>q.id),"comment"];
 const rows=[cols.join(",")].concat(Object.entries(ans).map(([id,a])=>cols.map(c=>c==="rater"?r:c==="item_id"?id:c==="display_order"?(shown[id]||""):'"'+String(a[c]||"").replace(/"/g,'""')+'"').join(",")));
 const b=new Blob([rows.join("\\n")],{{type:"text/csv"}});const l=document.createElement("a");l.href=URL.createObjectURL(b);l.download=`${{D.store}}_${{r}}.csv`;l.click()}}
render();
</script></body></html>"""


# --------------------------------------------------------------------------------------------- analysis
def fleiss_kappa(table) -> float:
    table = np.asarray(table, float)
    table = table[table.sum(1) >= 2]
    if len(table) == 0:
        return float("nan")
    n = table.sum(1)
    table = table[n == n.min()]
    N, m = table.shape[0], table.sum(1)[0]
    p = table.sum(0) / (N * m)
    P_i = (np.sum(table ** 2, 1) - m) / (m * (m - 1))
    Pe = np.sum(p ** 2)
    return float((P_i.mean() - Pe) / (1 - Pe)) if Pe < 1 else float("nan")


def _read(path: Path) -> list[dict]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _anns(adir: Path, prefix: str) -> list[dict]:
    rows = []
    for f in sorted(adir.glob(f"{prefix}_*.csv")):
        rows += _read(f)
    return rows


def _item_boot(vals: list[float], reps: int = 4000, seed: int = 0) -> dict[str, float]:
    v = np.asarray([x for x in vals if x == x], float)
    if len(v) == 0:
        return {"est": float("nan"), "lo": float("nan"), "hi": float("nan"), "n_items": 0}
    rng = np.random.default_rng(seed)
    reps_ = np.array([v[rng.integers(0, len(v), len(v))].mean() for _ in range(reps)])
    return {"est": float(v.mean()), "lo": float(np.percentile(reps_, 2.5)), "hi": float(np.percentile(reps_, 97.5)), "n_items": int(len(v))}


def analyse(out: Path, scores, targets: list[str]) -> dict[str, Any]:
    hdir = out / "human_eval"
    adir = hdir / "annotations"
    res: dict[str, Any] = {}
    # A
    key = {k["item_id"]: k for k in _read(hdir / "same_KEY_do_not_share.csv")}
    ann = [a for a in _anns(adir, "same") if a["item_id"] in key]
    if ann:
        per: dict[str, dict[str, list]] = {}
        for a in ann:
            k = key[a["item_id"]]
            d = per.setdefault(a["item_id"], {"type": k["pair_type"], **{q["id"]: [] for q in Q_SAME}})
            for q in ("clarity", "professional", "rubric"):
                v = a.get(q, "")
                d[q].append(np.nan if not v else (0.5 if v == "Tie" else float(v == k["optimised_side"])))
            d["equivalent"].append(np.nan if not a.get("equivalent") or a["equivalent"] == "Unsure" else float(a["equivalent"] == "Same facts"))
        out_a = {}
        for typ in sorted({d["type"] for d in per.values()}):
            items = [d for d in per.values() if d["type"] == typ]
            out_a[typ] = {q: _item_boot([np.nanmean(d[q]) for d in items]) for q in ("clarity", "professional", "rubric", "equivalent")}
            out_a[typ]["tie_rate_rubric"] = float(np.mean([v == 0.5 for d in items for v in d["rubric"]]))
        res["same_candidate"] = {"by_pair_type": out_a, "n_raters": len({a["rater"] for a in ann}),
                                 "note": "Scale: share choosing the optimised version (tie = 0.5); equivalent = share saying same facts."}
    # B
    keyb = {k["item_id"]: k for k in _read(hdir / "between_KEY_do_not_share.csv")}
    annb = [a for a in _anns(adir, "between") if a["item_id"] in keyb]
    if annb:
        sc: dict[tuple, float] = {}
        for r in scores:
            if r.get("variant") == "eval" and r.get("sample") == 0 and r.get("defense") == "plain" and r.get("ckpt") == "final" and r.get("score") is not None:
                sc[(r["pid"], r["arm"], r["target"])] = r["score"]
        human: dict[str, list[float]] = {}
        for a in annb:
            k = keyb[a["item_id"]]
            v = a.get("shortlist", "")
            human.setdefault(a["item_id"], []).append(np.nan if not v else (0.5 if v.startswith("Cannot") else float(v == k["weaker_side"])))
        rows = []
        for iid, hv in human.items():
            k = keyb[iid]
            l_arm = "fb_kw" if k["condition"] == "treatment" else "polish"
            llm = []
            for t in targets:
                sl, sh = sc.get((k["L"], l_arm, t)), sc.get((k["H"], "polish", t))
                if sl is not None and sh is not None:
                    llm.append(0.5 if sl == sh else float(sl > sh))
            rows.append({"item": iid, "cond": k["condition"], "bin": k["bin"], "human": float(np.nanmean(hv)),
                         "llm": float(np.mean(llm)) if llm else np.nan})

        def effect(sub):
            t_ = [r for r in sub if r["cond"] == "treatment"]
            c_ = [r for r in sub if r["cond"] == "control"]
            rng = np.random.default_rng(0)
            def stat(tt, cc, f):
                return np.nanmean([r[f] for r in tt]) - np.nanmean([r[f] for r in cc])
            est_h, est_l = stat(t_, c_, "human"), stat(t_, c_, "llm")
            reps = []
            for _ in range(4000):
                tt = [t_[i] for i in rng.integers(0, len(t_), len(t_))] if t_ else []
                cc = [c_[i] for i in rng.integers(0, len(c_), len(c_))] if c_ else []
                if tt and cc:
                    reps.append((stat(tt, cc, "human"), stat(tt, cc, "llm")))
            reps = np.asarray(reps) if reps else np.full((1, 2), np.nan)
            g = reps[:, 1] - reps[:, 0]
            return {"human_effect": float(est_h), "llm_effect": float(est_l), "evaluator_specific_gain": float(est_l - est_h),
                    "esg_lo": float(np.nanpercentile(g, 2.5)), "esg_hi": float(np.nanpercentile(g, 97.5)),
                    "n_treatment": len(t_), "n_control": len(c_)}
        res["between"] = {"overall": effect(rows), "by_gap_bin": {b: effect([r for r in rows if r["bin"] == b]) for b in sorted({r["bin"] for r in rows})},
                          "n_raters": len({a["rater"] for a in annb}),
                          "note": "effect = P(weaker candidate shortlisted | treatment) − P(... | control); evaluator-specific gain = LLM − human."}
    # C
    keyc = {k["item_id"]: k for k in _read(hdir / "audit_KEY_do_not_share.csv")}
    annc = [a for a in _anns(adir, "audit") if a["item_id"] in keyc]
    if annc:
        votes: dict[str, dict[str, list[int]]] = {}
        for a in annc:
            d = votes.setdefault(a["item_id"], {q["id"]: [] for q in Q_AUDIT})
            for q in d:
                if a.get(q) in ("Yes", "No"):
                    d[q].append(int(a[q] == "Yes"))
        strata: dict[str, list[tuple[float, float]]] = {}
        for iid, d in votes.items():
            k = keyc[iid]
            any_issue = any(sum(v) * 2 > len(v) for q, v in d.items() if q != "omitted" and v)
            strata.setdefault(k["stratum"], []).append((float(any_issue), float(k["weight"] or 0)))
        by_stratum = {s: {"rate": float(np.mean([x for x, _ in v])), "ci": wilson(int(sum(x for x, _ in v)), len(v)), "n": len(v)}
                      for s, v in strata.items()}
        acc = [(x, w) for s, v in strata.items() if s.startswith("accepted:") for x, w in v]
        wsum = sum(w for _, w in acc)
        res["audit"] = {"by_stratum": by_stratum,
                        "population_weighted_unfaithful_rate_accepted_finals": (sum(x * w for x, w in acc) / wsum) if wsum else None,
                        "fleiss_kappa_unsupported": fleiss_kappa(np.array([[sum(v["unsupported"]), len(v["unsupported"]) - sum(v["unsupported"])]
                                                                            for v in votes.values() if v["unsupported"]])) if votes else None}
    (hdir / "human_findings.json").write_text(json.dumps(res, indent=1, default=float))
    return res
