"""Complete six-prompt generation on a shared subset under a tighter time budget.

Keep all fixed results in the original 9175 folder. For natural answers retain
all eligible 9173 images (all six prompts already available) and the first
256 images in the frozen random fresh COCO sample, before looking at scores.
The same image/target pairs are used on all models. Reuse generic factors
only at the exact same image and token ID. Run the original scoring code and
unchanged decoding on physical GPU 3. Resume with the same command if needed.
"""
import argparse
import fcntl
import json
import os
import sys
import subprocess
from functools import cache
from datetime import datetime, timezone
from pathlib import Path
from collections import Counter

from sweep_caption import PROJECT_ROOT, MODELS, default_model_path, build_model
from sweep_pope import write_report
from false_premise_common import _dataset_sha256
from false_premise_final_manifest import ROOT as ORIGINAL
from false_premise_final_scores import CONDITIONS, score, rows, verify
from false_premise_final_natural import run, _check
from run_false_premise_scale import environment, lines, GPU3_UUID

ROOT = PROJECT_ROOT / "results/false_premise_hour_9175"
ORDER = MODELS[2], MODELS[0], MODELS[1]
SIZE = 256


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def freeze(path, data):
    if path.exists():
        if json.loads(path.read_text()) != data:
            raise ValueError(f"Configuration changed in {path}")
    else:
        write_report(path, data)


def prepare():
    path = ORIGINAL / "manifest.json"
    protocol = json.loads((ORIGINAL / "protocol.json").read_text())
    if _dataset_sha256(path) != protocol["manifest_sha256"]:
        raise ValueError("Changed parent experiment")
    data = json.loads(path.read_text())
    cohorts = {}
    pairs = {}
    fresh = list(dict.fromkeys(r["image"] for r in data["datasets"]["mscoco"]["test"]
                              if r["cohort"] == "fresh"))[:SIZE]
    for ds, part in data["datasets"].items():
        keep = [r for r in part["test"] if r["cohort"] == "9173" or r["image"] in fresh]
        part["test"] = keep
        pairs.update({r["pair_id"]:r for r in keep})
        counts = Counter(r["cohort"] for r in keep)
        cohorts[ds] = {k:v//2 for k,v in counts.items()}
    if len(pairs) != 2*(690+SIZE) or len(fresh)!=SIZE:
        raise ValueError(f"Wrong cohort sizes {cohorts}")
    data.update(cohort_images=cohorts, test_images={k:sum(g.values()) for k,g in cohorts.items()},
                parent_sha256=protocol["manifest_sha256"],
                sampling="All retained 9173 plus first 256 complete images in fresh seed 9175 permutation")
    freeze(ROOT/"manifest.json",data)
    protocol.update(parent_sha256=protocol["manifest_sha256"], manifest_sha256=_dataset_sha256(ROOT/"manifest.json"),
                    cohorts=cohorts, expected_per_mode=len(pairs)*len(CONDITIONS),
                    fixed_primary="Full 9175 fixed run reported separately. Subset copies only cache generic scores.")
    freeze(ROOT/"protocol.json",protocol)
    for model in ORDER:
        copy_subset(model, pairs, False)
    copy_subset(MODELS[1], pairs, True)
    return len(pairs)*len(CONDITIONS)


def copy_subset(model, pairs, natural):
    """Copy immutable completed rows, never truncate another experiment."""
    rel = Path("natural" if natural else "scores") / model / ("responses.jsonl" if natural else "scores.jsonl")
    dst = ROOT / rel
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    tmp = dst.with_suffix(".tmp")
    with tmp.open("w") as out:
        for r in rows(ORIGINAL/rel):
            key,c = r["pair_id"],r["condition"]
            if key not in pairs or (not natural and r["mode"]!="fixed"):
                continue
            p = pairs[key]
            if (key,c) in seen or c not in CONDITIONS or p["cohort"]!=r["cohort"]:
                raise ValueError(f"Unexpected row {key}/{c}")
            if natural:
                _check(r, (p,c,p["natural_questions"][c]))
            else:
                verify(r,p)
            seen.add((key,c))
            out.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
    if len(seen)!=len(pairs)*len(CONDITIONS):
        raise ValueError(f"Partial source {rel}: {len(seen)}")
    tmp.replace(dst)
    print(now(),"retained",len(seen),rel)


def worker(model, replay_batch):
    import torch
    if (os.environ["CUDA_VISIBLE_DEVICES"]!=GPU3_UUID or torch.cuda.device_count()!=1
            or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")!=GPU3_UUID.lower().removeprefix("gpu-")):
        raise RuntimeError("Not isolated to physical GPU 3")
    print(now(),model,GPU3_UUID,flush=True)
    data = json.loads((ROOT/"manifest.json").read_text())
    pairs = [r for d in data["datasets"].values() for r in d["test"]]

    @cache
    def get_model():
        return build_model(argparse.Namespace(lvlm=model,model_path=default_model_path(model)))

    if model!=MODELS[1]:
        run(ROOT,model,pairs,get_model,12,replay_batch)
    score(ROOT,model,pairs,"natural",get_model)


def supervise():
    count = prepare()
    status = dict(state="running",pid=os.getpid(),started=now(),gpu=GPU3_UUID,
                  rows_per_model=count,stages={m:dict(state="pending") for m in ORDER})

    def save():
        status["updated_utc"] = now()
        write_report(ROOT/"status.json",status)

    for model in ORDER:
        job = status["stages"][model]
        job.update(state="running",started=now())
        print(now(),model,"starting")
        save()
        for i in range(2):
            cmd = [sys.executable,"-u",str(Path(__file__).resolve()),"--worker",model,"--replay-batch",str(4 if not i else 1)]
            with (ROOT/"logs"/(model+".log")).open("a") as log:
                with subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=environment()) as proc:
                    job.update(pid=proc.pid,attempt=i+1)
                    while True:
                        job.update(responses=lines(ROOT/"natural"/model/"responses.jsonl"),
                                   generated=lines(ROOT/"natural"/model/"generated_tokens.jsonl"),
                                   scored=lines(ROOT/"scores"/model/"scores.jsonl")-count)
                        save()
                        if proc.poll() is not None:
                            break
                        try:
                            proc.wait(timeout=20)
                        except subprocess.TimeoutExpired:
                            pass
                    job["returncode"]=proc.returncode
            if not job["returncode"] and job["scored"]==count:
                break
        job["state"]="complete" if not job["returncode"] and job["scored"]==count else "failed"
        job["finished"]=now()
        print(now(),model,job["state"])
        save()
    ok = all(j["state"]=="complete" for j in status["stages"].values())
    status["state"]="reporting"
    save()
    cmd=[sys.executable,"-u","scripts/reproduce/false_premise_hour_report.py","--bootstrap","2000"]
    if not ok:
        cmd.append("--partial")
    result=subprocess.run(cmd,env=dict(environment(),CUDA_VISIBLE_DEVICES=""))
    status.update(state="complete" if ok and not result.returncode else "failed",finished=now(),
                  report_returncode=result.returncode)
    save()
    print(now(),status["state"])
    if status["state"]!="complete":
        raise SystemExit(1)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",choices=MODELS)
    parser.add_argument("--replay-batch",type=int,default=4)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    os.chdir(PROJECT_ROOT)
    (ROOT/"logs").mkdir(parents=True,exist_ok=True)
    with (ROOT/(".worker.lock" if args.worker else ".runner.lock")).open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if args.worker:
            worker(args.worker,args.replay_batch)
        elif args.prepare_only:
            prepare()
        else:
            supervise()

