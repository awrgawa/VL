"""Queue 9175 follow-up checks after the full natural-response runner exits.

Pass --deadline with a timezone-aware ISO timestamp for time-limited runs.
The queue waits for the main experiment's file locks and verifies its manifest.
It never interrupts the primary experiment or uses another GPU. First produce
CPU-only coverage checks, then run each image-control job sequentially on GPU 3
and summarize, within the remaining time. Re-running resumes control journals.
Monitor results/false_premise_final_9175/controls/status.json and logs/.
"""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
import subprocess
import sys
import time

from false_premise_generic_controls import ROOT, OUT, prepare
from false_premise_common import _dataset_sha256
from false_premise_natural import GPU3_UUID
from run_false_premise_scale import environment, lines
from sweep_caption import MODELS, PROJECT_ROOT
from sweep_pope import write_report

SCRIPTS = PROJECT_ROOT / "scripts/reproduce"


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def run(deadline):
    files, offsets, _ = prepare()
    digest = _dataset_sha256(ROOT/"manifest.json")
    state = dict(started_utc=now(), pid=os.getpid(), gpu=GPU3_UUID, state="waiting",
                 deadline=deadline.isoformat() if deadline else None, jobs={}, manifest_sha256=digest,
                 images=len(files), permutations=len(offsets))

    def save():
        state["updated_utc"] = now()
        write_report(OUT/"status.json",state)

    def remaining():
        if deadline is None:
            return float("inf")
        return deadline.timestamp()-time.time()

    def wait_for_primary(handle):
        while remaining()>0:
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                return
            except BlockingIOError:
                state["waiting_for"]=handle.name
                primary = json.loads((ROOT/"status.json").read_text())
                state["primary_state"]=primary["state"]
                state["primary_job"]=[k for k,v in primary["stages"].items() if v["state"]=="running"]
                save()
                time.sleep(min(30,max(0,remaining())))
        raise TimeoutError("Primary run still holds the lock at deadline")

    def execute(name, script, *flags, model=None):
        command=[sys.executable,"-B","-u",str(SCRIPTS/script),*flags]
        gpu=bool(model)
        env=environment()
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"]=""
        job = state["jobs"][name] = dict(state="pending",started_utc=now(),command=command)
        state["state"]=name
        save()
        if remaining()<60:
            job.update(state="skipped",reason="deadline")
            save()
            return False
        print(now(),name,flush=True)
        for attempt in range(2):
            if remaining()<30:
                break
            with (OUT/"logs"/(name+".log")).open("a") as stream:
                print(now(),*command,file=stream,flush=True)
                with subprocess.Popen(command,cwd=PROJECT_ROOT,env=env,stdout=stream,
                                      stderr=subprocess.STDOUT) as proc:
                    job.update(state="running",attempt=attempt+1,pid=proc.pid)
                    while proc.poll() is None:
                        if gpu:
                            job["images"]=lines(OUT/(model+".sources.jsonl"))
                        save()
                        if remaining()<=0:
                            proc.terminate()
                            try:
                                proc.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                proc.kill()
                            break
                        try:
                            proc.wait(timeout=min(30,max(0,remaining())))
                        except subprocess.TimeoutExpired:
                            pass
                    job["returncode"]=proc.wait()
            if job["returncode"]==0:
                if not gpu or lines(OUT/(model+".jsonl"))==len(files):
                    if gpu:
                        job["images"]=len(files)
                    job["state"]="complete"
                    break
        if job["state"]!="complete":
            job["state"]="deadline" if remaining()<30 else "failed"
        job["finished_utc"]=now()
        print(now(),name,job["state"],flush=True)
        save()
        return job["state"]=="complete"

    save()
    print(now(),"Waiting for complete 9175 score journals",flush=True)
    try:
        with (ROOT/".runner.lock").open("a") as runner, (ROOT/".worker.lock").open("a") as worker:
            wait_for_primary(runner)
            wait_for_primary(worker)
            main=json.loads((ROOT/"status.json").read_text())
            state.update(waiting_for=None,primary_state=main["state"],primary_job=[])
            if main["manifest_sha256"]!=digest:
                raise ValueError("Manifest changed while waiting")
            if not all(v["state"]=="complete" for v in main["stages"].values()):
                raise RuntimeError("Primary evaluation did not finish all stages")
            if main["state"]!="complete":
                execute("primary_report","false_premise_final_report.py")
            ok=execute("checks","false_premise_final_checks.py")
            gpu=subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=uuid","--format=csv,noheader"],
                                        text=True).strip()
            if gpu!=GPU3_UUID:
                raise RuntimeError("Physical GPU 3 changed")
            completed=[]
            for model in MODELS:
                if execute(model,"false_premise_generic_controls.py","--model",model,model=model):
                    completed.append(model)
            if len(completed)==len(MODELS):
                ok=execute("report","false_premise_control_report.py") and ok
            else:
                ok=False
            state["state"]="complete" if ok else ("deadline" if remaining()<60 else "failed")
    except Exception as error:
        state.update(state="deadline" if isinstance(error,TimeoutError) else "failed",error=repr(error))
        raise
    finally:
        state["finished_utc"]=now()
        save()
        print(now(),state["state"],flush=True)
    if state["state"]!="complete":
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--deadline",type=datetime.fromisoformat)
    args=parser.parse_args()
    if args.deadline and args.deadline.tzinfo is None:
        parser.error("Specify --deadline including UTC offset")
    os.chdir(PROJECT_ROOT)
    (OUT/"logs").mkdir(exist_ok=True,parents=True)
    with (OUT/".queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(args.deadline)

