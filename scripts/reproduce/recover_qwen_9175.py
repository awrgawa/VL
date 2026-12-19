"""One-time recovery of the interrupted 9175 Qwen run, using GPUs 0, 1 and 2.

Run from VL with python -B -u scripts/reproduce/recover_qwen_9175.py.
Only images absent from the 1,373-image original journal are assigned. The
three workers append to separate resumable journals and exit before a CPU
process checks and merges the results. Device UUIDs and the original journal
digest are pinned. This launcher does not change the default GPU-3 runner.
"""
import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from run_s1s2_wide import environment, ROOT, now, PROJECT_ROOT, write_report
import s1s2_worker as w

MODEL = "QwenVL3"
GPUS = ("GPU-74100bf7-4828-f593-b6a3-900a26ce7024",
        "GPU-3c9cbe04-10ef-752a-e796-76b5e2fa8e7d",
        "GPU-283407fc-11ec-5e60-96aa-57d1a258eb70")
REC = ROOT/"recovery"
BASE = ROOT/"scores"/MODEL
JOURNAL = BASE/"scores.jsonl"
FAIL = "objects365_3de4f07bc1e3093d"
FINAL = Path(__file__).resolve().with_name("s1s2_recovery_finalize.py")
CAP_GIB = 24
SIZES = (822,822,821)


def mem(i):
    line=subprocess.check_output(["nvidia-smi","-i",str(i),"--query-gpu=uuid,memory.free",
                                  "--format=csv,noheader,nounits"],text=True,timeout=10)
    uid,free=line.strip().split(",")
    if uid.strip()!=GPUS[i]:
        raise RuntimeError("Physical GPU assignment changed")
    return int(free)


def plan():
    """Interleave datasets across devices. Validate the old journal read-only."""
    images={}
    done=Counter()
    for row in w.rows(JOURNAL):
        done[row["image"]]+=1
    if len(done)!=1373 or set(done.values())!={24}:
        raise ValueError("Expected exactly the original 1,373 complete images")
    for ds in json.loads((w.SOURCE/"manifest.json").read_text())["datasets"].values():
        for p in ds["test"]:
            if p["pair_id"]==FAIL:
                first=p["image"]
            if p["image"] not in done:
                images[p["image"]]=p["dataset"]
    if len(images)!=2465 or first not in images:
        raise ValueError("Unexpected recovery scope")
    work=sorted(images,key=lambda p:(p!=first,images[p]!="objects365",images[p],p))
    spec={"model":MODEL,"original_sha256":w._dataset_sha256(JOURNAL),
          "manifest_sha256":w._dataset_sha256(w.SOURCE/"manifest.json"),"gpu_uuids":GPUS,
          "attention":"native eager, no head grouping","first_failure":first,
          "shards":[work[i::3] for i in range(3)]}
    dest=REC/"plan.json"
    if dest.exists() and json.loads(dest.read_text())!=json.loads(json.dumps(spec)):
        raise RuntimeError("Saved plan differs from original input")
    write_report(dest,spec)
    return spec


def worker(i):
    if os.environ["CUDA_VISIBLE_DEVICES"]!=GPUS[i]:
        raise RuntimeError("Invalid GPU visibility")
    out=REC/f"shard{i}"
    spec=json.loads((REC/"plan.json").read_text())
    paths=spec["shards"][i]
    if len(paths)!=SIZES[i] or w._dataset_sha256(JOURNAL)!=spec["original_sha256"]:
        raise RuntimeError("Unexpected plan or base journal")
    print(now(),"validating",i,len(paths),flush=True)
    cfg,images,bank,digest=w.load(MODEL)
    w.checkpoint_config(BASE,MODEL,digest,cfg)
    old=set()
    for r in w.rows(JOURNAL):
        w.validate(r,bank[w.key(r)])
        old.add(w.key(r))
    todo={w.key(r) for p in paths for r in images[p]}
    if digest!=spec["manifest_sha256"] or len(old)!=32952 or old & todo or len(todo)!=24*len(paths):
        raise ValueError("Unexpected or overlapping records")
    journal=out/"scores.jsonl"
    done=w.existing(journal,bank)
    if not done<=todo:
        raise ValueError("Foreign row in shard")
    resumed=len(done)
    remaining=[p for p in paths if not all(w.key(r) in done for r in images[p])]
    if mem(i)<26*1024:
        raise RuntimeError("Device is no longer free")
    import torch
    from PIL import Image
    from false_premise_replay import ImagePrefixReplay
    dev=torch.cuda.get_device_properties(0)
    if torch.cuda.device_count()!=1 or str(dev.uuid).lower().removeprefix("gpu-")!=GPUS[i].lower()[4:]:
        raise RuntimeError("Unexpected CUDA device")
    torch.cuda.set_per_process_memory_fraction(CAP_GIB*w.GIB/dev.total_memory,0)
    print(now(),"loading",i,dev.name,"native attention",flush=True)
    model=w.build_model(argparse.Namespace(lvlm=MODEL,model_path=w.default_model_path(MODEL)))
    replay=ImagePrefixReplay(model)
    # The same image is queried about 40 times. Decode its JPEG just once.
    # The replay still receives the filename and checks pixel equality.
    native=model._build_inputs
    def inputs(path,question):
        if path!=active:
            raise ValueError("Unexpected image path")
        return native(rgb,question)
    model._build_inputs=inputs
    stats=Counter()
    stats["max_generic_relative_error"]=0
    start=time.monotonic()
    def snapshot():
        return dict(model=MODEL,device_index=i,uuid=GPUS[i],pid=os.getpid(),updated_utc=now(),
                    images_processed=len(done)//24,images_expected=len(paths),
                    rows=len(done),expected_rows=len(todo),resumed_rows=resumed,
                    inference_s=round(time.monotonic()-start,3),
                    peak_allocated_gib=round(torch.cuda.max_memory_allocated()/w.GIB,4),
                    peak_reserved_gib=round(torch.cuda.max_memory_reserved()/w.GIB,4),
                    prefix_runs=replay.prefix_runs,hits=replay.cache_hits,fallbacks=replay.fallbacks,
                    **dict(stats))
    print(now(),"starting",i,len(remaining),flush=True)
    with torch.inference_mode(), journal.open("a") as stream:
        for j,p in enumerate(remaining,1):
            active=str(PROJECT_ROOT/p)
            with Image.open(active) as im:
                rgb=im.convert("RGB")
            batch=[r for r in images[p] if w.key(r) not in done]
            result=w.run_image(model,replay,cfg,p,batch,stats)
            stream.write("".join(json.dumps(r,allow_nan=False)+"\n" for r in result))
            stream.flush()
            done.update(map(w.key,result))
            stats["scored_new"]+=sum(r["scores"] is not None for r in result)
            if j<=2 or j%5==0 or j==len(remaining):
                record=snapshot()
                record["last_image"]=p
                print(now(),record,flush=True)
                write_report(out/"progress.json",record)
                if torch.cuda.mem_get_info()[0]<1536*(1<<20):
                    raise RuntimeError("Low free memory")
    if done!=todo:
        raise ValueError("Incomplete shard")
    write_report(out/"complete.json",dict(snapshot(),success=True))


def supervise(lock):
    spec=plan()
    jobs={}
    state=dict(pid=os.getpid(),state="running",started_utc=now(),jobs=jobs,original_rows=32952,
               model=MODEL,remaining_at_start=59160)
    def save():
        state["updated_utc"]=now()
        write_report(REC/"status.json",state)
    children={}
    try:
        for i in range(3):
            out=REC/f"shard{i}"
            out.mkdir(exist_ok=True)
            jobs[i]=dict(expected=SIZES[i],gpu=GPUS[i])
            if (out/"complete.json").exists():
                complete=json.loads((out/"complete.json").read_text())
                if complete["success"] and complete["rows"]==24*SIZES[i]:
                    jobs[i].update(state="complete",progress=complete)
                    continue
            if mem(i)<26*1024:
                raise RuntimeError(f"GPU {i} is occupied")
            env=environment(True)
            env["CUDA_VISIBLE_DEVICES"]=GPUS[i]
            with (out/"worker.log").open("a") as log:
                child=subprocess.Popen([sys.executable,"-B","-u",__file__,"--worker",str(i)],
                                       stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(lock.fileno(),))
            children[i]=child
            jobs[i].update(state="running",pid=child.pid)
            save()
        while children:
            for i,child in list(children.items()):
                out=REC/f"shard{i}"
                if (out/"progress.json").exists():
                    jobs[i]["progress"]=json.loads((out/"progress.json").read_text())
                code=child.poll()
                if code is not None:
                    ok=code==0 and (out/"complete.json").exists()
                    jobs[i].update(state="complete" if ok else "failed",exit_code=code,finished_utc=now())
                    print(now(),"GPU",i,jobs[i]["state"],flush=True)
                    del children[i]
            save()
            if children:
                time.sleep(4)
        if not all(j["state"]=="complete" for j in jobs.values()):
            raise RuntimeError("Shards incomplete, inspect worker logs")
        state.update(state="finalizing",gpu_finished_utc=now())
        save()
        print(now(),"GPUs released, starting CPU validation and report",flush=True)
        subprocess.run([sys.executable,"-B","-u",str(FINAL)],env=environment(False),
                       pass_fds=(lock.fileno(),),check=True)
        state.update(state="complete",finished_utc=now())
        save()
    except BaseException as exc:
        state.update(state="failed",error=repr(exc),finished_utc=now())
        save()
        raise


if __name__=="__main__":
    os.chdir(PROJECT_ROOT)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--worker",type=int,choices=range(3))
    args=ap.parse_args()
    REC.mkdir(parents=True,exist_ok=True)
    if args.worker is not None:
        worker(args.worker)
    else:
        with (ROOT/".runner.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            supervise(lock)

