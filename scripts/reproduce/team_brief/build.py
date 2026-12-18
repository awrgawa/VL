"""Build the single, portable Team Sitamo briefing from local, completed results.

From VL run 'python -B scripts/reproduce/team_brief/build.py' for a snapshot.
Use --watch to refresh on completion of the full evaluation and its follow-ups.
This CPU-only process does not acquire the GPU jobs' locks, launch experiments,
read partial summaries or append to the output. It validates frozen populations,
checks the tables and replaces the Markdown atomically. It stops if someone
edits the published file while it is watching.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
import traceback

import discovery
import early
import report
import reproduction

ROOT = Path(__file__).resolve().parents[3]
FULL = ROOT / "results/false_premise_final_9175"
SHORT = ROOT / "results/false_premise_hour_9175"
OUTPUT = ROOT / "TeamSitamo_Final_Brief.md"
REPORTS = [FULL / n for n in ("final_report.json", "checks.json", "controls/report.json")]
ANCHORS = ["reproduction", "midterm", "initial", "discovery", "main", "coverage", "controls"]
SOURCES = """## Sources

- Team Sitamo, *When Instructions Mislead*, CSED603 proposal, pp. 1–2. Original prompt comparison and fixed-answer design.
- Team Sitamo, midterm presentation, slides 8–17 and 21–27, and interim report, pp. 4–6. Reproduction results, first prompt study and follow-up plan.
- Lai et al., *Instruction Lens Score*, arXiv 2605.12258v1, Tables 1, 2 and 9. Published benchmark and component scores.
- Team runs 9173, 9174 and 9175. Reproduction and first three-model study, larger study and confidence swaps, then the final evaluation and controls.

[Return to the main finding](#opening)"""


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(value, msg):
    if not value:
        raise ValueError(msg)


def check_scores(r, full_hash, limited_hash=None):
    """Reject partial and mismatched reports even if a filename suggests completion."""
    require(r["seed"] == 9175 and r["bootstrap"] == 2000 and not r["partial"] and not r["pending"],
            "Not a completed 9175 report")
    require(r["manifest_sha256"] == (limited_hash or full_hash), "Different sampling manifest")
    require(r["prompts"] == report.LEVELS[:6] and r["methods"] == report.METHODS, "Unknown scoring design")
    if limited_hash:
        require(r["fixed_manifest_sha256"] == full_hash and r["natural_manifest_sha256"] == limited_hash,
                "Short run does not preserve fixed scores")
    for g in ("fresh", "old"):
        for mode in report.MODES:
            limited = limited_hash and mode == "natural"
            sizes = ({"mscoco": 256 if limited else 1000} if g == "fresh" else
                     {"pope": 200, "objects365": 242, "mscoco": 248} if limited else
                     {"pope": 348, "objects365": 1242, "mscoco": 1248})
            cells = r["groups"][g][mode]["cells"]
            require({m + "/" + ds: v for m in report.MODELS for ds, v in sizes.items()}
                    == {k: d["images"] for k, d in cells.items()}, "Unexpected sample sizes")
            for d in cells.values():
                for count in d["coverage"].values():
                    require(0 < count["present"] <= d["images"] and 0 < count["absent"] <= d["images"],
                            "Missing class or impossible count")
                    if mode == "fixed":
                        require(count["pairs"] == 2*d["images"], "Some fixed targets missing")


def followups(r, checks, controls, sha):
    """Verify membership, split sizes and score alignment in the later reports."""
    if checks:
        require(checks["manifest_sha256"] == sha and checks["bootstrap"] == 2000 and
                set(checks["groups"]) == {"fresh","old","first","later"}, "Unverified coverage analysis")
        for g, entry in checks["groups"].items():
            group = "old" if g == "old" else "fresh"
            ref = r["groups"][group]
            require(entry["cells"].keys() == ref["fixed"]["cells"].keys(), "Incomplete coverage cells")
            for k, cell in entry["cells"].items():
                n = {"first":256, "later":744}.get(g, ref["fixed"]["cells"][k]["images"])
                require(cell["coverage"]["eligible_pairs"] == 2*n, "Incorrect check population")
            if g in ("old","fresh"):
                for mode in report.MODES:
                    for t in report.LEVELS:
                        for method in report.METHODS:
                            require(math.isclose(entry["macro"]["available"][mode][t]["AUROC"][method],
                                                 ref[mode]["macro"][t]["AUROC"][method], abs_tol=1e-7),
                                    "Coverage check does not reproduce the main result")
    if controls:
        require(controls["manifest_sha256"] == sha and controls["images"] == 1000
                and controls["permutations"] == 32, "Controls have a different design")
        for mode in report.MODES:
            for k in report.MODELS:
                scores = controls["modes"][mode]["models"][k]
                expected = r["groups"]["fresh"][mode]["cells"][k + "/mscoco"]["summary"]
                for t in report.LEVELS:
                    for m in report.MAIN:
                        require(math.isclose(scores[t]["AUROC"][m], expected[t]["AUROC"][m], abs_tol=1e-6),
                                f"Unmatched control scores {mode} {k} {t} {m}")


def status_text(full, checks, controls, states):
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    if full and checks and controls:
        return "Team Sitamo · CSED603 · Final results"
    msg = ("Both answer modes cover all 3,838 images." if full else
           "Fixed answers cover 3,838 images. The completed natural subset covers 946, including 256 new images.")
    missing = []
    if not full:
        missing.append("full natural results")
    if not checks:
        missing.append("expanded coverage check")
    if not controls:
        missing.append("generic prompt controls and timing")
    label = "Incomplete" if set(states) & {"failed", "deadline"} else "Interim"
    outstanding = ", ".join(missing[:-1]) + ", and " + missing[-1] if len(missing) > 1 else missing[0]
    return f"Team Sitamo · CSED603\n\n> **{label}** · {now}\n>\n> {msg} Results still pending include the {outstanding}."


def history():
    return "\n\n".join(module.render(ROOT).strip() for module in (reproduction, early, discovery))


def assemble(historical, p, audit, short, common, current, checks, controls, states):
    """Keep the 946-image snapshot visible only as history once full results exist."""
    r = current or short
    status = status_text(bool(current), bool(checks), bool(controls), states)
    sections = [report.front(r, checks, controls, common, status), historical,
                report.ledger(r, p), report.coverage_audit(checks), report.control_appendix(controls),
                report.internal_records(short, common, bool(current), audit, controls), SOURCES]
    text = '<a id="opening"></a>' + "\n\n" + "\n\n".join(x.strip() for x in sections) + "\n"
    for letter, anchor in zip("ABCDEFG", ANCHORS, strict=True):
        name = "## " + letter + ". "
        require(text.count("\n" + name) == 1, "Missing or duplicate section " + letter)
        text = text.replace("\n" + name, f'\n<a id="{anchor}"></a>\n\n' + name)
    # Keep the portable file small in Markdown viewers. Leave narrative tables spaced.
    def compact(match):
        return "\n".join(re.sub(r" *\| *", "|", line) if line.startswith("|") else line
                         for line in match[0].splitlines())
    text = re.sub(r"<details>.*?</details>", compact, text, flags=re.S)
    text = "\n".join(line.rstrip() for line in text.splitlines()) + "\n"
    validate(text)
    return text


def validate(text):
    """Avoid missing tables, dangling links, invalid metrics or untranslated rows."""
    require(not re.search(r"[가-힣]|\b(?:NaN|nan|None|TODO)\b|/home/", text), "Nonportable content")
    require(text.count("<details>") == text.count("</details>"), "Unbalanced details")
    for target in re.findall(r"\]\(#([^)]+)\)", text):
        require(text.count(f'id="{target}"') == 1, f"Invalid anchor {target}")
    width = 0
    for i, line in enumerate(text.splitlines(), 1):
        if not line.startswith("|"):
            width = 0
            continue
        fields = len(re.findall(r"(?<!\\)\|", line))
        require(line.endswith("|") and (not width or width == fields), f"Table mismatch on line {i}")
        width = fields


def snapshot(states):
    p = load(FULL / "protocol.json")
    sha = digest(FULL / "manifest.json")
    require(p["manifest_sha256"] == sha, "Frozen protocol changed")
    short = load(SHORT / "final_report.json")
    check_scores(short, sha, digest(SHORT / "manifest.json"))
    common = load(SHORT / "common_pairs_check.json")
    current, checks, controls = [load(f) if f.exists() else None for f in REPORTS]
    if current:
        check_scores(current, sha)
        for g in ("fresh", "old"):
            require(current["groups"][g]["fixed"] == short["groups"][g]["fixed"], "Fixed scores changed")
        followups(current, checks, controls, sha)
    else:
        checks = controls = None
    return (assemble(history(), p, load(FULL / "qwen_generic_audit.json"), short, common,
                     current, checks, controls, states), bool(current and checks and controls))


def publish(text, previous):
    """Interrupt refresh if a teammate has manually edited the previous copy."""
    with tempfile.NamedTemporaryFile(dir=ROOT, prefix=".brief-", mode="w", encoding="utf-8", delete=False) as f:
        f.write(text)
    path = Path(f.name)
    try:
        path.chmod(0o644)
        if previous and (not OUTPUT.exists() or digest(OUTPUT) != previous):
            raise SystemExit("The briefing was edited during refresh. Preserving the edited file.")
        path.replace(OUTPUT)
    finally:
        path.unlink(missing_ok=True)
    print(datetime.now(timezone.utc).isoformat(), "Saved", OUTPUT, len(text), "characters", flush=True)
    return digest(OUTPUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true", help="Refresh when overnight reports arrive.")
    args = parser.parse_args()
    signature = previous = None
    with (FULL / ".brief.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        print(f"Brief builder PID {os.getpid()} watch={args.watch}", flush=True)
        while True:
            try:
                states = [load(FULL / p)["state"] for p in ("status.json", "controls/status.json")]
                stopped = tuple(s if s in ("deadline","failed","complete") else "" for s in states)
                inputs = (tuple(f.stat().st_mtime_ns if f.exists() else 0 for f in REPORTS), stopped)
                if signature != inputs:
                    text, ready = snapshot(states)
                    previous = publish(text, previous)
                    signature = inputs
                    print("Ready to share" if ready else "Interim", states, flush=True)
                    if ready or (all(stopped) and states[1] in ("deadline", "failed")):
                        return
                if not args.watch:
                    return
            except Exception:
                if not args.watch or previous is None:
                    raise
                traceback.print_exc()
            time.sleep(30)


if __name__ == "__main__":
    main()

