"""Supervise the full S1/S2 replay on physical GPU 3, one model at a time.

From VL, run python -u scripts/reproduce/run_s1s2_wide.py. The same command
resumes interrupted score journals. First probe each model, then replay both
answer modes for all models that passed. Use --probe-only to stop after probes.
The worker limits its torch allocator. This parent also checks free memory
before launch and samples GPU usage while each worker runs. On pressure it
stops only its own child and releases the GPU before retrying.

See results/s1s2_wide_9175/status.json for a live heartbeat, worker PIDs and
progress. Each stage appends to a separate log in logs/. An exclusive file
lock inherited by each child prevents concurrent launches even on parent loss.
Reports run on CPU between models and after the last verified completion.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from false_premise_natural import GPU3_UUID
from sweep_caption import MODELS, PROJECT_ROOT
from sweep_pope import write_report

ROOT = PROJECT_ROOT / "results" / "s1s2_wide_9175"
SCRIPTS = PROJECT_ROOT / "scripts" / "reproduce"
WORKER = SCRIPTS / "s1s2_worker.py"
REPORT = SCRIPTS / "s1s2_report.py"
LAUNCH_FREE_MIB = 22 * 1024
MIN_FREE_MIB = 1536
MAX_WORKER_MIB = 20 * 1024
UNSAFE, DEFER = 70, 75


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def environment(gpu):
    env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID",
               CUDA_VISIBLE_DEVICES=GPU3_UUID if gpu else "",
               HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_MODULES_CACHE="/tmp/inslen-onevision-reviewed-modules",
               PYTHONDONTWRITEBYTECODE="1", TOKENIZERS_PARALLELISM="false",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="3")
    if gpu:
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        env["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
    return env


def gpu_snapshot(pid=None):
    """Measure all memory on GPU 3 but attribute usage only to our own PID."""
    def query(fields):
        # Avoid losing a multi-hour run to a single transient NVML error.
        for attempt in range(3):
            try:
                return subprocess.check_output(
                    ["nvidia-smi", "-i", "3", fields, "--format=csv,noheader,nounits"],
                    timeout=5, text=True).strip()
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(1)

    uuid, free, total = map(str.strip, query("--query-gpu=uuid,memory.free,memory.total").split(","))
    if uuid != GPU3_UUID:
        raise RuntimeError(f"Physical GPU 3 has unexpected UUID {uuid}")
    used = 0
    if pid is not None:
        for line in query("--query-compute-apps=pid,used_gpu_memory").splitlines():
            process, memory = map(str.strip, line.split(","))
            if process == str(pid):
                used += int(memory)
    return dict(utc=now(), free_mib=int(free), total_mib=int(total), worker_mib=used)


def marker(model, probe):
    path = ROOT / "scores" / model / ("probe.json" if probe else "complete.json")
    if not path.exists():
        return None
    meta = json.loads(path.read_text())
    if not isinstance(meta, dict) or meta.get("model") != model or meta.get("probe") != probe:
        raise ValueError(f"Unexpected completion record {path}")
    expected = 24 * len(meta["probe_paths"]) if probe else 92112
    if not meta.get("success") or expected <= 0 or meta.get("rows") != expected:
        return None
    if not probe:
        journal = path.with_name("scores.jsonl")
        if not journal.is_file():
            return None
        with journal.open("rb") as stream:
            if sum(chunk.count(b"\n") for chunk in iter(lambda: stream.read(1 << 20), b"")) != expected:
                return None
    return meta


def save(status):
    status["updated_utc"] = now()
    write_report(ROOT / "status.json", status)


def wait_for_memory(status, job):
    """No GPU process exists during this wait."""
    while True:
        sample = status["memory"] = gpu_snapshot()
        if sample["free_mib"] >= LAUNCH_FREE_MIB:
            return
        job.update(state="waiting_for_memory", required_free_mib=LAUNCH_FREE_MIB)
        save(status)
        time.sleep(30)


def stop_child(child):
    if child.poll() is None:
        child.terminate()
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def execute(status, job, command, lock, model=None):
    log = ROOT / "logs" / job["log"]
    job.update(state="running", started_utc=now(), command=command)
    save(status)
    print(now(), *command, flush=True)
    with log.open("a") as out:
        print(now(), *command, file=out, flush=True)
        child = subprocess.Popen(command, cwd=PROJECT_ROOT, env=environment(model is not None),
                                 pass_fds=(lock.fileno(),), stdout=out, stderr=subprocess.STDOUT)
        try:
            job.update(pid=child.pid)
            save(status)
            while child.poll() is None:
                try:
                    child.wait(timeout=5 if model else 15)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if model:
                    sample = status["memory"] = gpu_snapshot(child.pid)
                    job["peak_observed_mib"] = max(job.get("peak_observed_mib", 0), sample["worker_mib"])
                    if sample["worker_mib"] > MAX_WORKER_MIB or sample["free_mib"] < MIN_FREE_MIB:
                        code = UNSAFE if sample["worker_mib"] > MAX_WORKER_MIB else DEFER
                        print(now(), "memory guard", code, sample, file=out, flush=True)
                        job["last_guard"] = sample
                        return code
                    progress = ROOT / "scores" / model / "progress.json"
                    if progress.exists():
                        job["progress"] = json.loads(progress.read_text())
                save(status)
            return child.returncode
        finally:
            stop_child(child)
            job.update(returncode=child.returncode, finished_utc=now())
            save(status)


def stage(status, lock, model, probe):
    kind = "probe" if probe else "replay"
    key = f"{kind}/{model}"
    status["active"] = key
    job = status["jobs"][key] = dict(log=f"{kind}_{model}.log", state="pending")
    lean = status["jobs"][f"probe/{model}"].get("lean", model != MODELS[0])
    retries = 0
    while True:
        done = marker(model, probe)
        if done is not None:
            job.update(state="complete", lean=lean or done.get("lean", False), finished_utc=now())
            job["progress"] = done
            print(now(), key, "complete", flush=True)
            save(status)
            return True
        wait_for_memory(status, job)
        cmd = [sys.executable, "-B", "-u", str(WORKER), "--model", model]
        if probe:
            cmd.append("--probe")
        if lean:
            cmd.append("--lean")
        job.update(lean=lean, attempt=job.get("attempt", 0) + 1)
        code = execute(status, job, cmd, lock, model)
        job["exit_code"] = code
        if code == 0 and marker(model, probe) is not None:
            continue
        if code == DEFER:
            job["state"] = "deferred"
            save(status)
            time.sleep(60)
            continue
        if retries or (code == UNSAFE and lean):
            job["state"] = "failed"
            job["reason"] = f"Exit {code}" if code else "Missing completion record"
            print(now(), key, job["reason"], flush=True)
            save(status)
            return False
        retries += 1
        lean = True
        job["state"] = "retrying"
        save(status)
        time.sleep(12)


def report(status, lock, partial):
    key = "partial_report" if partial else "final_report"
    status["active"] = key
    job = status["jobs"][key] = dict(log=f"{key}.log", state="pending")
    if not REPORT.is_file() and partial:
        job["state"] = "pending_script"
        save(status)
        return False
    command = [sys.executable, "-B", "-u", str(REPORT), "--root", str(ROOT)]
    if partial:
        command.append("--partial")
    code = execute(status, job, command, lock)
    job["state"] = "complete" if code == 0 else "failed"
    save(status)
    return code == 0


def supervise(lock, probe_only):
    status = dict(state="running", pid=os.getpid(), started_utc=now(), gpu=GPU3_UUID,
                  probe_only=probe_only, jobs={})
    (ROOT / "runner.pid").write_text(str(os.getpid()) + "\n")
    save(status)
    try:
        passed = [model for model in MODELS if stage(status, lock, model, True)]
        ok = len(passed) == len(MODELS)
        if not probe_only:
            for model in passed:
                success = stage(status, lock, model, False)
                ok = success and ok
                if not ok or model != MODELS[-1]:
                    report(status, lock, True)
            if ok:
                ok = report(status, lock, False)
        status.update(active=None, state="complete" if ok else "failed")
    except BaseException as error:
        status.update(state="interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                      error=repr(error))
        raise
    finally:
        status["finished_utc"] = now()
        save(status)
        print(now(), status["state"], flush=True)
    if not ok:
        raise SystemExit(1)


def interrupt(signum, frame):
    raise KeyboardInterrupt(f"Received signal {signum}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-only", action="store_true")
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    (ROOT / "logs").mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, interrupt)
    with (ROOT / ".runner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(handle, args.probe_only)
