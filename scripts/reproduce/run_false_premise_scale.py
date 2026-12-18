"""Supervise the nine sequential GPU 3 expansion jobs and CPU reports.

Run with the VL Python environment from VL. This command is resumable, uses
one process per backbone and phase, and can adopt a separately started first
teacher job through its exclusive output lock. It never starts another phase
while that job holds the lock. The old 9173 output stays read-only.

The new manifest holds 186 POPE and 1,000 each MSCOCO / Objects365 images.
Teacher runs the original five conditions. Natural scores the four specified
prompts, using matched archived LLaVA answers where available. Extra teacher
replays Find and wording controls, reusing verified fixed-response references.
Each log under logs/ has a matching entry in status.json. Checkpoints survive
interruptions. Independent jobs continue after a failed retry. After all jobs
the report includes paired bootstrap intervals and a separate combined view.
Use --preflight-only for CPU checks without launching GPU inference.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from false_premise_common import TEACHER_CONDITIONS, _dataset_sha256
from false_premise_extra_teacher import CONDITIONS as EXTRA, make_tasks
from false_premise_natural import GPU3_UUID
from false_premise_scale_manifest import COUNTS, PREVIOUS, PROMPTS, ROOT, prepare
from false_premise_teacher import indexed_tasks
from sweep_caption import PROJECT_ROOT, MODELS, default_model_path
from sweep_pope import write_report

PHASES = ("teacher", "natural", "extra_teacher")
ORDER = (MODELS[1], MODELS[0], MODELS[2])
PAIRS = 2 * sum(COUNTS.values())
EXPECTED = {"teacher": PAIRS * len(TEACHER_CONDITIONS),
            "natural": PAIRS * len(PROMPTS), "extra_teacher": PAIRS * len(EXTRA)}
SCRIPTS = Path("scripts/reproduce")
STATUS = ROOT / "status.json"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path):
    return str(path.relative_to(PROJECT_ROOT))


def environment():
    return dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPU3_UUID,
                HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                HF_MODULES_CACHE="/tmp/inslen-onevision-reviewed-modules",
                PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
                OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3")


def cmd(phase, model, manifest):
    command = [sys.executable, "-u", str(SCRIPTS / f"false_premise_{phase}.py"),
               "--lvlm", model, "--manifest", rel(manifest),
               "--output-dir", rel(ROOT / phase / model), "--dataset", ",".join(COUNTS)]
    if phase == "natural":
        return command + ["--split", "test", "--test-pairs", "0", "--no-generic",
                          "--batch-size", "12", "--replay-batch-size", "4",
                          "--max-tokens", "96", "--temperature", "0.1", "--seed", "0"]
    if phase == "extra_teacher":
        command += ["--base-dir", rel(ROOT / "teacher" / model)]
    return command + ["--image-prefix-cache"]


def preflight(path):
    data = json.loads(path.read_text())
    for model in MODELS:
        if not (default_model_path(model) / "config.json").is_file():
            raise FileNotFoundError(default_model_path(model))
    for split in ("validation", "test"):
        indexed_tasks(data, COUNTS, split, TEACHER_CONDITIONS)
    if len(make_tasks(data, COUNTS)) != EXPECTED["extra_teacher"]:
        raise ValueError("Missing control prompts")
    print(f"Ready: {COUNTS}, test rows per backbone {EXPECTED}", flush=True)


def lines(path):
    if not path.is_file():
        return 0
    with path.open("rb") as handle:
        return sum(block.count(b"\n") for block in iter(lambda: handle.read(1024*1024), b""))


def counts(phase, out):
    if phase == "natural":
        return {ds: {k: lines(out / ds / "test" / f"{k}.jsonl")
                     for k in ("generated_tokens", "responses")} for ds in COUNTS}
    files = ("test_scores", "validation_scores" if phase == "teacher" else "replay_scores")
    return {k: lines(out / f"{k}.jsonl") for k in files}


def complete(phase, model, digest):
    out = ROOT / phase / model
    cfg = out / "config.json"
    if not cfg.is_file():
        return False
    config = json.loads(cfg.read_text())
    if config["manifest_sha256"] != digest:
        raise ValueError(f"Manifest changed under {out}")
    if phase == "natural":
        path = out / "summary.json"
        if not path.is_file():
            return False
        results = json.loads(path.read_text())
        for ds, n in COUNTS.items():
            coverage = results.get(ds, {}).get("test", {}).get("coverage", {})
            if set(coverage) != set(PROMPTS) or lines(out / ds / "test/responses.jsonl") != 2*n*len(PROMPTS):
                return False
            for group in coverage.values():
                if any(group["by_label"][label]["responses"] != n for label in ("0", "1")):
                    return False
        return True
    path = out / "metrics.json"
    if not path.is_file():
        return False
    meta = json.loads(path.read_text())
    return (meta["state"] == "complete" and meta["model"] == model and set(meta["datasets"]) == set(COUNTS)
            and meta["rows"]["test"] == lines(out / "test_scores.jsonl") == EXPECTED[phase])


def worker_active(out):
    lock_path = out / ".run.lock"
    if not lock_path.is_file():
        return False
    with lock_path.open("r") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def save(status):
    status["updated_utc"] = now()
    write_report(STATUS, status)


def stage(phase, model, status):
    name = f"{phase}/{model}"
    row = status["stages"][name]
    out = ROOT / name
    log = PROJECT_ROOT / row["log"]
    row.update(state="running", started_utc=now())
    print(now(), name, flush=True)

    def heartbeat():
        row["progress"] = counts(phase, out)
        save(status)

    # A manually launched first worker may be mid-checkpoint. Wait for its
    # lock, not a PID that can disappear or later be reused.
    while worker_active(out):
        row["worker"] = "existing"
        heartbeat()
        time.sleep(20)
    command = row["command"].copy()
    if phase == "extra_teacher" and not complete("teacher", model, status["manifest_sha256"]):
        # The extension can also replay the two reference prompts itself.
        del command[command.index("--base-dir"):command.index("--base-dir")+2]
    for attempt in range(2):
        if complete(phase, model, status["manifest_sha256"]):
            break
        if attempt:
            time.sleep(15)
            if phase == "natural":
                command[command.index("--replay-batch-size")+1] = "1"
        row.update(attempt=attempt+1, command=command)
        with log.open("a") as stream:
            print(now(), *command, file=stream, flush=True)
            with subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment(),
                                  stdout=stream, stderr=subprocess.STDOUT) as child:
                row["worker"] = child.pid
                while child.poll() is None:
                    heartbeat()
                    try:
                        child.wait(timeout=40)
                    except subprocess.TimeoutExpired:
                        pass
                row["returncode"] = child.returncode
    row["state"] = "complete" if complete(phase, model, status["manifest_sha256"]) else "failed"
    row["finished_utc"] = now()
    heartbeat()
    print(now(), name, row["state"], flush=True)


def report(status, bootstrap):
    # Interim snapshots do not spend GPU time or require any device visibility.
    command = [sys.executable, "-u", str(SCRIPTS / "false_premise_scale_report.py"),
               "--root", rel(ROOT), "--previous", rel(PREVIOUS), "--bootstrap", str(bootstrap)]
    with (ROOT / "logs/analysis.log").open("a") as log:
        print(now(), *command, file=log, flush=True)
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=dict(environment(), CUDA_VISIBLE_DEVICES=""),
                                stdout=log, stderr=subprocess.STDOUT)
    status["analysis"] = {"bootstrap": bootstrap, "returncode": result.returncode, "updated_utc": now()}
    save(status)


def run():
    path = prepare()
    preflight(path)
    status = {"state": "running", "started_utc": now(), "pid": os.getpid(),
              "gpu": GPU3_UUID, "manifest_sha256": _dataset_sha256(path), "images": COUNTS,
              "stages": {f"{phase}/{model}": {"state": "pending", "test_rows": EXPECTED[phase],
                         "log": rel(ROOT / f"logs/{phase}_{model}.log"),
                         "command": cmd(phase, model, path)} for phase in PHASES for model in ORDER}}
    save(status)
    for phase in PHASES:
        for model in ORDER:
            try:
                stage(phase, model, status)
            except Exception as error:
                status["stages"][f"{phase}/{model}"].update(state="failed", error=repr(error))
                print(now(), phase, model, repr(error), flush=True)
                save(status)
        report(status, 2000 if phase == PHASES[-1] else 0)
    ok = all(r["state"] == "complete" for r in status["stages"].values())
    status["state"] = "complete" if ok and status["analysis"]["returncode"] == 0 else "incomplete"
    status["finished_utc"] = now()
    save(status)
    write_report(ROOT / "report.json", status)
    print(now(), status["state"], flush=True)
    return int(status["state"] != "complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    if parser.parse_args().preflight_only:
        preflight(prepare())
    else:
        (ROOT / "logs").mkdir(parents=True, exist_ok=True)
        with (ROOT / ".pipeline.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            raise SystemExit(run())
