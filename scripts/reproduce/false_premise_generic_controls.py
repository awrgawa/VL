"""Check image evidence and wording sensitivity of the auxiliary confidence.

Run with run_false_premise_followup.py after the primary evaluation. Only the
1,000 held-out MSCOCO images are used. For a given response we hold its exact
token, label, original LSS and prompt fixed. Change the generic text alone or
borrow generic confidence from an unrelated image for the very same token.
The mapping is identical across models, target types, and modes. No scores
are used to construct the mapping or select an alternative wording.

Project many candidate token IDs from each generic prompt in one pass.
Journal each source image before converting to recipient-oriented control
rows. Timing uses independent calls with ONE target ID, excluding generation,
weight loading and the extra control projections. It measures one original
InsLen replay and an extra generic pass, with or without decoder-prefix reuse.
"""
import argparse
from collections import defaultdict
import json
import math
import os
import random
import time

from false_premise_common import GENERIC_PROMPT, _dataset_sha256
from false_premise_final_manifest import ROOT
from false_premise_final_scores import CONDITIONS, generic_factors, rows, verify
from false_premise_natural import GPU3_UUID
from false_premise_settings import extension_settings
from sweep_caption import MODELS, PROJECT_ROOT, build_model, default_model_path
from sweep_pope import write_report

PROMPTS = {"own": GENERIC_PROMPT,
           "list": "List the objects visible in this image.",
           "question": "What objects can you see in this image?"}
SEED = 9176
N_PERM = 32
WARMUP = 10
TIMED = 100
OUT = ROOT / "controls"


def prepare():
    """Save the assignments independently of response availability or scores."""
    OUT.mkdir(exist_ok=True)
    manifest = ROOT / "manifest.json"
    data = json.loads(manifest.read_text())
    pairs = {r["pair_id"]: r for r in data["datasets"]["mscoco"]["test"] if r["cohort"]=="fresh"}
    files = sorted({r["image"] for r in pairs.values()})
    if len(files) != 1000 or len(pairs) != 2000:
        raise ValueError("Need the complete fresh cohort")
    rng = random.Random(SEED)
    rng.shuffle(files)
    # In this randomly ordered cycle each nonzero shift yields a bijective
    # derangement. Each target has 32 distinct other images and never itself.
    offsets = rng.sample(range(1,len(files)),N_PERM)
    cfg = dict(seed=SEED, prompts=PROMPTS, images=files, shifts=offsets,
               mapping="recipient i uses image (i + shift) mod N for the same vocabulary token",
               manifest_sha256=_dataset_sha256(manifest), protocol_sha256=_dataset_sha256(ROOT/"protocol.json"),
               warmup=WARMUP, timed=TIMED, gpu=GPU3_UUID)
    path = OUT / "design.json"
    if path.exists():
        if json.loads(path.read_text()) != cfg:
            raise ValueError("Control design differs from saved assignment")
    else:
        write_report(path,cfg)
    return files, offsets, pairs


def inputs(model, pairs, source):
    """Read actual response token IDs and one deterministic timing case per image."""
    ids = defaultdict(set)
    examples = {}
    observed = set()
    for row in rows(source):
        if row["cohort"] != "fresh":
            continue
        key = row["pair_id"]
        verify(row,pairs[key])
        identity = (key,row["condition"],row["mode"])
        if identity in observed or row["mode"] not in ("fixed","natural"):
            raise ValueError(f"Duplicate or invalid row {identity}")
        observed.add(identity)
        if row["scores"] is None:
            if row["mode"]!="natural":
                raise ValueError("Missing fixed score")
            continue
        image = row["image"]
        token = row["target_token_id"]
        if not isinstance(token,int):
            raise ValueError("A scored target lacks a token")
        ids[image].add(token)
        if row["mode"]=="fixed" and row["condition"]=="conditional":
            if image not in examples or key < examples[image]["pair_id"]:
                examples[image] = row
    if len(observed)!=len(pairs)*2*len(CONDITIONS) or set(examples)!=set(ids):
        raise ValueError(f"Incomplete score journal for {model}")
    return ids, examples


def other_tokens(i, files, offsets, ids):
    """All token columns needed from source i, including its own checks."""
    return sorted(set().union(*(ids[files[(i-d) % len(files)]] for d in [0,*offsets])))


def publish(path, files, offsets, ids, cache):
    """Regroup the cached projections by recipient to avoid more GPU passes."""
    tmp = path.with_suffix(".new")
    with tmp.open("w") as f:
        for i, image in enumerate(files):
            record = cache[image]
            columns = [str(x) for x in sorted(ids[image])]
            donor_records = [cache[files[(i+d)%len(files)]] for d in offsets]
            row = {"image":image, "timings_ms":record["timings_ms"],
                   "permuted":{t:[r["own"][t] for r in donor_records] for t in columns}}
            for q in PROMPTS:
                row[q] = {t:record[q][t] for t in columns}
            f.write(json.dumps(row,allow_nan=False)+"\n")
    tmp.replace(path)


def collect(model, wrapper, replay, config, image, tokens, example, slot):
    import torch
    from sweep_common import score_candidates

    filename = str(PROJECT_ROOT/image)
    token = example["target_token_id"]

    def generic(prompt, columns, check=False):
        # The suffix has fixed length one. Only causal prompt positions enter
        # the generic probability projection (as in the full 9175 experiment).
        state = replay(filename,prompt,[token])
        values = generic_factors(wrapper,state,config,columns,check)
        return {str(k):v[0] for k,v in values.items()}

    def inslen():
        state = replay(filename,example["question"],example["response_token_ids"])
        return score_candidates(wrapper,state,[(example["target_token_index"],token)],
                                {"InsLen":config})["InsLen"][0]

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return (time.perf_counter()-t)*1000, result

    times = None
    if slot < WARMUP+TIMED:
        replay.prefix = None
        base_ms, value = timed(inslen)
        if not math.isfinite(value):
            raise ValueError("Non-finite timing reference")
        hits = replay.cache_hits
        shared_ms, shared = timed(lambda:generic(PROMPTS["own"],[token]))
        if replay.cache_hits != hits+1:
            raise ValueError("Decoder prefix was not reused in cached timing")
        replay.prefix = None
        cold_ms, cold = timed(lambda:generic(PROMPTS["own"],[token]))
        if not math.isclose(shared[str(token)],cold[str(token)],rel_tol=5e-5,abs_tol=1e-9):
            raise ValueError(f"Cached and cold generic scores differ for {model} {image}")
        if slot >= WARMUP:
            times = dict(original=base_ms,cached_generic=shared_ms,uncached_generic=cold_ms)
    result = dict(image=image,timings_ms=times)
    for q,prompt in PROMPTS.items():
        columns = tokens if q=="own" else sorted(example["actual_ids"])
        result[q] = generic(prompt,columns,slot==0)
    return result


def run(model):
    import torch
    from false_premise_replay import ImagePrefixReplay
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != GPU3_UUID or torch.cuda.device_count()!=1
            or str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-") !=
            GPU3_UUID.lower().removeprefix("gpu-")):
        raise RuntimeError("Only physical GPU 3 is allowed")
    files, offsets, pairs = prepare()
    source = ROOT/"scores"/model/"scores.jsonl"
    config = extension_settings(model)["InsLen"]
    ids, examples = inputs(model,pairs,source)
    config_file = OUT/(model+".config.json")
    setup = dict(model=model,score_sha256=_dataset_sha256(source),design_sha256=_dataset_sha256(OUT/"design.json"),
                 inslen=config)
    if config_file.exists() and json.loads(config_file.read_text())!=setup:
        raise ValueError("Control source changed")
    write_report(config_file,setup)
    journal = OUT/(model+".sources.jsonl")
    cache = {}
    if journal.is_file():
        for r in rows(journal,repair=True):
            if files[len(cache)]!=r["image"]:
                raise ValueError("Invalid cache order")
            cache[r["image"]]=r
    print(model, "resume",len(cache),"of",len(files),flush=True)
    if len(cache)<len(files):
        wrapper = build_model(argparse.Namespace(lvlm=model,model_path=default_model_path(model)))
        replay = ImagePrefixReplay(wrapper)
        with torch.inference_mode(), journal.open("a") as stream:
            for i in range(len(cache),len(files)):
                name = files[i]
                example = dict(examples[name],actual_ids=ids[name])
                item = collect(model,wrapper,replay,config,name,other_tokens(i,files,offsets,ids),example,i)
                stream.write(json.dumps(item,allow_nan=False)+"\n")
                stream.flush()
                cache[name]=item
                if i==0 or (i+1)%50==0:
                    print(model, i+1, "of",len(files),flush=True)
    publish(OUT/(model+".jsonl"),files,offsets,ids,cache)
    print(model,"controls complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",choices=MODELS)
    parser.add_argument("--prepare-only",action="store_true")
    args=parser.parse_args()
    if args.prepare_only:
        files,offsets,pairs=prepare()
        print(len(files),"images",len(offsets),"matched image permutations")
    elif args.model:
        run(args.model)
    else:
        parser.error("Choose --prepare-only or --model")

