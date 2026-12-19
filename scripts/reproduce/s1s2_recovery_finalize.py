"""Validate the three Qwen recovery journals and finish the 9175 comparison on CPU.

Run from VL with the VL Python environment after all three shards are complete.
The original Qwen prefix and supervisor records are saved once in recovery/premerge.
The candidate replay and full bootstrap reports are checked in recovery/verified
before replacing any original journal or marker. Reruns always use the saved prefix.
The PDF and Overleaf build only runs after every model and the report are complete.
"""
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
from zipfile import ZipFile

VL = Path(__file__).resolve().parents[2]
ROOT = VL / "results/s1s2_wide_9175"
PAPER = VL / "results/report_v3"
MODEL = "QwenVL3"
OTHERS = ("llava-1.5-7b-hf", "llava-one-version1.5")
PREFIX, EXPECTED = 32952, 92112


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def put(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def copy(source, destination):
    tmp = destination.with_suffix(".copying")
    shutil.copyfile(source, tmp)
    tmp.replace(destination)


def sha(path):
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(*args):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable, "-B", "-u", *args], cwd=VL, env=env, check=True)


def assemble(recovery, candidate):
    """Keep all original rows, reject a partial image or a duplicate across shards."""
    prefix = recovery / "premerge"
    plan = read(recovery / "plan.json")
    if plan["model"] != MODEL or sha(prefix / "scores.jsonl") != plan["original_sha256"]:
        raise ValueError("Recovery plan and saved Qwen journal do not match.")
    images, keys, shards = set(), set(), []
    scored = scored_new = 0
    max_error = 0.0
    counts = Counter()
    with candidate.open("wb") as out:
        for index in (-1, 0, 1, 2):
            folder = prefix if index < 0 else recovery / f"shard{index}"
            expected = PREFIX
            if index >= 0:
                meta = read(folder / "complete.json")
                expected = meta["rows"]
                if (meta["model"] != MODEL or meta["success"] is not True or
                        meta["device_index"] != index or meta["images_processed"] * 24 != expected
                        or expected <= 0):
                    raise ValueError(f"Inconsistent completion record in {folder}")
                shards.append(meta)
            per_image = Counter()
            with (folder / "scores.jsonl").open("rb") as stream:
                for line in stream:
                    r = json.loads(line)
                    key = r["pair_id"], r["mode"], r["condition"]
                    if not line.endswith(b"\n") or key in keys or r["image"] in images:
                        raise ValueError(f"Duplicate or incomplete entry in {folder} at {key}")
                    keys.add(key)
                    per_image[r["image"]] += 1
                    counts[r["cohort"]] += 1
                    if r["scores"] is not None:
                        err = r["generic_rel_error"]
                        if not 0 <= err <= 1e-5:
                            raise ValueError(f"Generic confidence mismatch at {key}")
                        max_error = max(max_error, err)
                        scored += 1
                        scored_new += int(index >= 0)
                    out.write(line)
            if sum(per_image.values()) != expected or set(per_image.values()) != {24}:
                raise ValueError(f"Incomplete journal in {folder}")
            if index >= 0 and set(per_image) != set(plan["shards"][index]):
                raise ValueError(f"Images disagree with the recovery plan for {folder}")
            images.update(per_image)
    if len(keys) != EXPECTED or len(images) != EXPECTED // 24:
        raise ValueError(f"Unexpected Qwen total {len(keys)} records on {len(images)} images")
    return dict(model=MODEL, success=True, probe=False, probe_paths=[], updated_utc=now(),
                rows=len(keys), expected_rows=EXPECTED, resumed_rows=PREFIX,
                recovered_rows=EXPECTED-PREFIX, images_processed=len(images), scored_total=scored,
                scored_new=scored_new, unscored_total=len(keys)-scored, cohort_rows=dict(counts),
                max_generic_relative_error=max_error, shards=shards,
                peak_reserved_gib=max(s["peak_reserved_gib"] for s in shards),
                scores_sha256=sha(candidate))


def publish():
    """Skip already verified outputs. Never replace an existing complete manuscript."""
    stem = VL / "etc/TeamSitamo_Final_Report_v3_complete"
    pdf, archive = stem.with_suffix(".pdf"), stem.with_name(stem.name+"_Overleaf.zip")
    state = read(PAPER / "publication.json") if (PAPER / "publication.json").exists() else {}
    if pdf.exists() or archive.exists():
        if (state.get("state") == "complete" and pdf.is_file() and archive.is_file()
                and sha(pdf) == state.get("sha256")):
            with ZipFile(archive) as z:
                if z.testzip() is None and z.read("wide_values.tex") == (ROOT / "recovery/verified/wide_values.tex").read_bytes():
                    print("Verified existing complete v3 PDF and ZIP.")
                    return
        raise FileExistsError("Review existing complete outputs before rebuilding v3.")
    run(PAPER / "build.py", "--complete")


def finalize(root):
    """Stage the strict 2,000-draw report using only the completed Qwen candidate."""
    root = Path(root).resolve()
    if root != ROOT:
        raise ValueError("The v3 builder is tied to the 9175 replay directory.")
    recovery, qwen = root / "recovery", root / "scores" / MODEL
    saved, stage = recovery / "premerge", recovery / "verified"
    with (recovery / ".finalize.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = read(root / "status.json")
        if status["state"] == "complete":
            if sha(qwen / "scores.jsonl") != read(qwen / "complete.json")["scores_sha256"]:
                raise ValueError("The completed Qwen journal changed.")
            publish()
            return
        for model in OTHERS:
            if (status["jobs"]["replay/"+model]["state"] != "complete" or
                    read(root / "scores" / model / "complete.json")["rows"] != EXPECTED):
                raise ValueError(f"Incomplete model {model}")
        saved.mkdir(exist_ok=True)
        for path in (root/"status.json", qwen/"scores.jsonl", qwen/"progress.json"):
            if not (saved/path.name).exists():
                copy(path, saved/path.name)
        candidate = stage / "scores" / MODEL / "scores.jsonl"
        candidate.parent.mkdir(parents=True, exist_ok=True)
        for model in OTHERS:
            path = stage / "scores" / model
            original = root / "scores" / model
            if not path.exists():
                path.symlink_to(original, target_is_directory=True)
            if path.resolve() != original:
                raise ValueError(f"Unexpected staged model directory {path}")
        print(now(), "Checking the interrupted prefix and all three recovery journals", flush=True)
        marker = assemble(recovery, candidate)
        job = dict(state="running", started_utc=now(), bootstrap=2000)
        print(now(), "Validating all archived targets, masks and scores and computing paired intervals", flush=True)
        run(Path(__file__).with_name("s1s2_report.py").resolve(), "--root", stage, "--bootstrap", "2000")
        run(PAPER / "source/scripts/update_results.py", "--report", stage/"final_report.json",
            "--out", stage/"wide_values.tex")
        if sha(qwen/"scores.jsonl") not in (sha(saved/"scores.jsonl"), marker["scores_sha256"]):
            raise ValueError("Live Qwen journal changed since backup.")
        job.update(state="complete", finished_utc=now(), returncode=0, exit_code=0)
        copy(candidate, qwen/"scores.jsonl")
        for file in ("final_report.md", "final_report.json"):
            copy(stage/file, root/file)
        for file in ("progress.json", "complete.json"):
            put(qwen/file, marker)
        status["jobs"]["replay/"+MODEL] = dict(state="complete", progress=marker,
            original_attempt=read(saved/"status.json")["jobs"]["replay/"+MODEL],
            recovery_devices=[0,1,2], returncode=0, exit_code=0, finished_utc=marker["updated_utc"])
        status["jobs"]["final_report"] = job
        status.update(state="complete", active=None, updated_utc=now(), finished_utc=now(),
                      recovery="recovery/status.json", original_status="recovery/premerge/status.json")
        put(root/"status.json", status)
        print(now(), "All 276,336 slots verified. Building the v3 manuscript.", flush=True)
        publish()


if __name__ == "__main__":
    finalize(ROOT)
