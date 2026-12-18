"""Run the frozen 9175 experiment on physical GPU 3, with resumable CPU reports.

From VL use the VL Python interpreter with -u. The parent never loads a model.
It passes only GPU 3's UUID to one worker at a time, runs fixed responses
before free generation, and retries each interrupted stage once. The final
report resamples images 2,000 times and always separates fresh MSCOCO from
previously inspected images. See status.json and logs/ under the run root.
A repeat invocation checks the frozen protocol, resumes the score journal
and generated token banks, and skips verified complete work. No earlier
experiment output is changed. Use --preflight-only for CPU validation.
"""
import argparse
from datetime import datetime, timezone
import fcntl
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from false_premise_common import _dataset_sha256, GENERIC_PROMPT
from false_premise_final_manifest import ROOT, COUNTS, prepare
from false_premise_final_scores import CONDITIONS, score
from false_premise_natural import GPU3_UUID
from false_premise_settings import extension_settings
from run_false_premise_scale import environment, lines
from sweep_caption import MODELS, PROJECT_ROOT, default_model_path, build_model
from sweep_pope import write_report

ORDER = (MODELS[1], MODELS[0], MODELS[2])
PHASES = ("fixed", "natural")
SCRIPTS = Path("scripts/reproduce")
STATUS = ROOT / "status.json"
BATCH = 12


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def protocol():
    path = prepare()
    ds = json.loads(path.read_text())["datasets"]
    pairs = [r for part in ds.values() for r in part["test"]]
    expected = 2 * sum(sum(v.values()) for v in COUNTS.values())
    if len(pairs) != expected:
        raise ValueError("Unexpected test population")
    for model in ORDER:
        if not (default_model_path(model)/"config.json").is_file():
            raise FileNotFoundError(default_model_path(model))
    config = dict(version=1, manifest_sha256=_dataset_sha256(path), gpu=GPU3_UUID,
                  cohorts=COUNTS, prompts=list(CONDITIONS), generic=GENERIC_PROMPT,
                  settings={m:extension_settings(m) for m in ORDER},
                  modes=list(PHASES), batch=BATCH, expected_per_mode=len(pairs)*len(CONDITIONS),
                  V1="w*LSS*generic_CAFe + (1-w)*context_consistency*generic_mean",
                  V2="LSS*generic_CAFe", target="first target token, actual lexical ID per response",
                  comparison="Six prompt AUROCs, minimum and neutral. Fresh MSCOCO reported separately.",
                  tuning=False, bootstrap=2000)
    cfg_path = ROOT/"protocol.json"
    if cfg_path.exists():
        if json.loads(cfg_path.read_text()) != config:
            raise ValueError("Frozen experiment settings changed")
    else:
        write_report(cfg_path, config)
    return pairs, config


def worker(model, phase, replay_batch):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3_UUID:
        raise RuntimeError("Worker must be isolated to GPU 3 by UUID")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected one visible GPU")
    prop = torch.cuda.get_device_properties(0)
    if str(prop.uuid).lower().removeprefix("gpu-") != GPU3_UUID.lower().removeprefix("gpu-"):
        raise RuntimeError(f"CUDA device is not GPU 3: {prop.uuid}")
    print(now(), model, phase, prop.name, prop.uuid, flush=True)
    pairs, config = protocol()

    @cache
    def get_model():
        return build_model(argparse.Namespace(lvlm=model, model_path=default_model_path(model)))

    if phase == "natural":
        from false_premise_final_natural import run
        run(ROOT, model, pairs, get_model, BATCH, replay_batch)
    score(ROOT, model, pairs, phase, get_model)
    out = ROOT/"scores"/model
    write_report(out/(phase+"_complete.json"), dict(model=model, phase=phase, finished=now(),
                 manifest_sha256=config["manifest_sha256"], total=config["expected_per_mode"]))


def is_complete(model, phase, config):
    folder = ROOT/"scores"/model
    marker = folder/(phase+"_complete.json")
    if not marker.exists():
        return False
    meta = json.loads(marker.read_text())
    if meta["manifest_sha256"] != config["manifest_sha256"]:
        raise ValueError("Unexpected manifest in completion marker")
    return (meta["total"]==config["expected_per_mode"] and
            lines(folder/"scores.jsonl") >= config["expected_per_mode"])


def save(status):
    status["updated_utc"] = now()
    write_report(STATUS, status)


def stage(status, model, phase, config):
    name = f"{phase}/{model}"
    job = status["stages"][name]
    out = ROOT/"scores"/model
    answers = ROOT/"natural"/model
    log = ROOT/"logs"/f"{phase}_{model}.log"
    job.update(state="running", started_utc=now(), log=str(log.relative_to(PROJECT_ROOT)))
    print(now(), name, flush=True)
    save(status)

    def heartbeat():
        stats = out/(phase+"_progress.json")
        if stats.exists():
            job["progress"] = json.loads(stats.read_text())
        if phase == "natural":
            job["generated"] = lines(answers/"generated_tokens.jsonl")
            job["natural_records"] = lines(answers/"responses.jsonl")
        save(status)

    for attempt in range(2):
        if is_complete(model,phase,config):
            break
        if attempt:
            time.sleep(12)
        cmd = [sys.executable,"-u",str(Path(__file__).resolve()),"--worker",model,phase,
               "--replay-batch",str(4 if not attempt else 1)]
        with log.open("a") as stream:
            print(now(),*cmd,file=stream,flush=True)
            with subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=environment(),
                                  stdout=stream, stderr=subprocess.STDOUT) as child:
                job.update(worker=child.pid,attempt=attempt+1)
                while child.poll() is None:
                    heartbeat()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        pass
                job["returncode"] = child.returncode
        heartbeat()
    job.update(state="complete" if is_complete(model,phase,config) else "failed", finished_utc=now())
    heartbeat()
    print(now(), name, job["state"], flush=True)


def report(status, final):
    cmd = [sys.executable, "-u", str(SCRIPTS/"false_premise_final_report.py"),
           "--root", str(ROOT), "--bootstrap", "2000" if final else "0"]
    if not final:
        cmd.append("--partial")
    with (ROOT/"logs/report.log").open("a") as stream:
        print(now(),*cmd,file=stream,flush=True)
        p = subprocess.run(cmd, cwd=PROJECT_ROOT, env=dict(environment(),CUDA_VISIBLE_DEVICES=""),
                           stdout=stream,stderr=subprocess.STDOUT)
    status["analysis"] = dict(final=final,returncode=p.returncode,updated_utc=now())
    save(status)
    return p.returncode==0


def supervise(preflight):
    pairs, config = protocol()
    print(now(),len(pairs),"image-target pairs",config["expected_per_mode"],"rows/model/mode")
    if preflight:
        return
    uuid = subprocess.check_output(["nvidia-smi","-i","3","--query-gpu=uuid","--format=csv,noheader"],
                                   text=True).strip()
    if uuid != GPU3_UUID:
        raise RuntimeError(f"GPU 3 UUID changed: {uuid}")
    (ROOT/"logs").mkdir(exist_ok=True)
    status = dict(state="running", pid=os.getpid(), started_utc=now(), gpu=uuid,
                  manifest_sha256=config["manifest_sha256"],expected_per_mode=config["expected_per_mode"],
                  stages={f"{phase}/{model}":{"state":"pending"} for phase in PHASES for model in ORDER})
    (ROOT/"runner.pid").write_text(str(os.getpid())+"\n")
    save(status)
    for phase in PHASES:
        for model in ORDER:
            try:
                stage(status,model,phase,config)
            except Exception as exc:
                status["stages"][f"{phase}/{model}"].update(state="failed",error=repr(exc))
                print(now(),phase,model,repr(exc),flush=True)
                save(status)
            report(status,False)
    ok = all(job["state"]=="complete" for job in status["stages"].values())
    if ok:
        status["state"] = "reporting"
        save(status)
        ok = report(status,True)
    status.update(state="complete" if ok else "failed",finished_utc=now())
    save(status)
    print(now(),status["state"])
    if not ok:
        raise SystemExit(1)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--worker", nargs=2, metavar=("MODEL","MODE"))
    parser.add_argument("--replay-batch", type=int, default=4)
    args = parser.parse_args()
    os.chdir(PROJECT_ROOT)
    ROOT.mkdir(exist_ok=True,parents=True)
    if args.worker:
        model, phase = args.worker
        if model not in ORDER or phase not in PHASES:
            parser.error("Unknown model or mode")
        with (ROOT/".worker.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            worker(model,phase,args.replay_batch)
    else:
        with (ROOT/".runner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervise(args.preflight_only)

