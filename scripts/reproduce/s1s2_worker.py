"""Rescore one model’s saved answers while keeping target tokens fixed."""

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
from datetime import datetime, timezone
import fcntl
import json
import math
import os
import re
import subprocess
import time

from false_premise_common import GENERIC_PROMPT, NATURAL_CONDITIONS, _dataset_sha256
from false_premise_final_scores import rows, verify
from device import gpu_uuid
from false_premise_settings import extension_settings
from false_premise_teacher import exclusion_positions
from sweep_caption import PROJECT_ROOT, MODELS, build_model, default_model_path
from report_io import write_report

ROOT = PROJECT_ROOT / "results/s1s2_wide_9175"
SOURCE = PROJECT_ROOT / "results/false_premise_final_9175"
INVENTORY = (
    "Identify every distinct object visible in the image. "
    "Include small and partially visible objects. List only what you can see."
)
FIELDS = (
    "dataset",
    "image",
    "pair_id",
    "label",
    "target",
    "cohort",
    "mode",
    "condition",
    "target_token_id",
)
CONTEXTS = ("Generic", "Inventory", "MC_object", "MC_item", "Prefix")
BASE = ("InsLen", "LSS", "CLS", "GLSIM", "SVAR", "GenericCAFe")
SCORES = {
    *BASE,
    "Blend_CLS",
    "Routed_CLS",
    *(c + "_" + rule for c in CONTEXTS for rule in ("CLS", "Conf", "Full")),
}
CAP_GIB = 18.5
GIB = 1 << 30


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def key(row):
    return row["pair_id"], row["condition"], row["mode"]


def wording(question, target):
    """Replace every whole target occurrence, retaining the surrounding wording."""
    pattern = re.compile(r"(?<!\w)" + re.escape(target) + r"(?!\w)", re.I)
    first = pattern.search(question)
    if not first:
        raise ValueError((question, target))
    return (
        len(question[: first.start()].split()),
        {
            name: pattern.sub(word, question)
            for name, word in (("MC_object", "object"), ("MC_item", "item"))
        },
    )


def load(model):
    """Require the archived natural, fixed, score and protocol records to agree."""
    protocol = json.loads((SOURCE / "protocol.json").read_text())
    digest = _dataset_sha256(SOURCE / "manifest.json")
    if digest != protocol["manifest_sha256"] or protocol["settings"][model] != extension_settings(model):
        raise ValueError("Source protocol changed")
    data = json.loads((SOURCE / "manifest.json").read_text())
    pairs = {p["pair_id"]: p for d in data["datasets"].values() for p in d["test"]}
    assert len(pairs) == 7676 and protocol["generic"] == GENERIC_PROMPT
    natural = {}
    for r in rows(SOURCE / "natural" / model / "responses.jsonl"):
        pair = pairs[r["pair_id"]]
        verify(r, pair)
        k = r["pair_id"], r["condition"]
        assert k not in natural and pair["cohort"] == r["cohort"]
        natural[k] = (r["generated_token_ids"], r["token_index"], r["lexical_token_id"])
    by_key = {}
    images = defaultdict(list)
    fixed = {}
    for r in rows(SOURCE / "scores" / model / "scores.jsonl"):
        k = key(r)
        pair = pairs[k[0]]
        verify(r, pair)
        assert k not in by_key and pair["cohort"] == r["cohort"]
        if k[2] == "natural":
            ids, idx, token = natural.pop(k[:2])
            assert token == r["target_token_id"]
            r.update(response_token_ids=ids, target_token_index=idx)
        else:
            assert k[2] == "fixed" and r["scores"] is not None
            ids, idx = r["response_token_ids"], r["target_token_index"]
            assert fixed.setdefault(k[0], (ids, idx)) == (ids, idx)
        if r["scores"] is None:
            assert idx is None and r["target_token_id"] is None
        else:
            assert 0 <= idx < len(ids) and ids[idx] == r["target_token_id"]
        r["word_count"], r["mc"] = wording(r["question"], r["target"])
        by_key[k] = r
        images[r["image"]].append(r)
    assert not natural and len(by_key) == 92112 and len(images) == 3838
    for path, group in images.items():
        assert (PROJECT_ROOT / path).is_file() and len(group) == 24
        assert len({r["cohort"] for r in group}) == 1
        assert Counter((r["condition"], r["mode"], r["label"]) for r in group) == Counter(
            (c, m, y) for c in NATURAL_CONDITIONS for m in ("fixed", "natural") for y in (0, 1)
        )
    return protocol["settings"][model]["InsLen"], images, by_key, digest


def validate(row, old):
    if any(row[k] != old[k] for k in FIELDS) or (row["scores"] is None) != (old["scores"] is None):
        raise ValueError("Misaligned row " + str(key(row)))
    s = row["scores"]
    if s is not None:
        assert set(s) == SCORES and all(math.isfinite(v) for v in s.values())
        assert all(s[k] == old["scores"][k] for k in BASE)
        assert s["Generic_CLS"] == old["scores"]["V2"] and s["Generic_Conf"] == old["scores"]["V1"]


def existing(path, bank):
    done = set()
    if path.exists():
        for r in rows(path, repair=True):
            k = key(r)
            if k in done:
                raise ValueError("Duplicate saved record")
            validate(r, bank[k])
            done.add(k)
    return done


def probe_images(images, model):
    """Stress the real image and answer lengths without changing evaluation rows."""
    from PIL import Image
    from math import floor, sqrt

    factor = 32 if model == "QwenVL3" else 28

    def size(path):
        with Image.open(PROJECT_ROOT / path) as im:
            w, h = im.size
        a, b = max(1, round(w / factor)), max(1, round(h / factor))
        if a * b > 1280:
            shrink = sqrt(1280 * factor**2 / (w * h))
            a, b = floor(w * shrink / factor), floor(h * shrink / factor)
        return (a * b, w * h)

    def length(path):
        return max(len(r["response_token_ids"]) for r in images[path] if r["scores"])

    paths = {p: size(p) for p in images}
    return list(
        dict.fromkeys(
            [
                max((p for p in images if images[p][0]["cohort"] == "fresh"), key=paths.get),
                max(paths, key=paths.get),
                max(paths, key=length),
            ]
        )
    )


def gpu_check():
    """Inspect the physical device outside the PyTorch allocator."""
    line = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            gpu_uuid(),
            "--query-gpu=uuid,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, free = (x.strip() for x in line.split(","))
    if uuid.lower() != gpu_uuid().lower():
        raise RuntimeError("Unexpected GPU UUID")
    return int(free)


def checkpoint_config(out, model, digest, cfg):
    spec = dict(
        version=1,
        model=model,
        protocol_sha256=_dataset_sha256(SOURCE / "protocol.json"),
        manifest_sha256=digest,
        original_scores_sha256=_dataset_sha256(SOURCE / "scores" / model / "scores.jsonl"),
        responses_sha256=_dataset_sha256(SOURCE / "natural" / model / "responses.jsonl"),
        detector=cfg,
        generic=GENERIC_PROMPT,
        inventory=INVENTORY,
        scoring_suffix_tokens=1,
        MC="Whole-word, case-insensitive replacement of every target with object or item",
        Prefix="Post-image positions through first predictor inclusive, original reply replay",
        Conf="Original archived H and L",
        Full="Original L, replayed response and new context mean",
        Blend_CLS="L * sqrt(Generic maximum * Prefix maximum)",
        Routed_CLS="Generic CLS for <3 words before first name, else Prefix CLS",
        exploratory=["Blend_CLS", "Routed_CLS"],
        scores=sorted(SCORES),
        gpu=gpu_uuid(),
        cohorts={"fresh": 1000, "9173": 690, "9174": 2148},
        expected=92112,
    )
    path = out / "config.json"
    if path.exists() and json.loads(path.read_text()) != spec:
        raise ValueError("Configuration mismatch on resume")
    if not path.exists():
        write_report(path, spec)


def time_contexts(wrapper, replay, cfg, src, r):
    """Time one target with a warm image prefix on the shared GPU.

    Use the same first fixed Conditional target as the archived timing study.
    Both sides start with the original response states already available.
    Prefix needs no additional forward, whereas other contexts include the
    forward with one suffix token. Exclude original generation and LSS.
    """
    import torch
    from s1s2_math import factors

    token = r["target_token_id"]
    original = replay(src, r["question"], r["response_token_ids"])
    start_hits = replay.cache_hits
    values = {}
    for name in CONTEXTS:
        torch.cuda.synchronize()
        start = time.perf_counter()
        if name == "Prefix":
            _, pred = exclusion_positions(
                wrapper.processor.tokenizer,
                original.prompt_ids,
                original.image_end,
                r["question"],
                r["target"],
            )
            factors(wrapper, original, cfg, [token], stop=min(pred) - original.image_end)
        else:
            donor = replay(src, r["prompts"][name], [token])
            factors(wrapper, donor, cfg, [token])
            del donor
        torch.cuda.synchronize()
        values[name] = (time.perf_counter() - start) * 1000
    return values if replay.cache_hits == start_hits + 4 else None


def run_image(wrapper, replay, cfg, path, group, stats, timing_slot=None):
    """Use one donor forward per unique name-free prompt, shared across targets."""
    import torch
    from s1s2_math import combine, factors, response_state

    src = str(PROJECT_ROOT / path)
    replay.prefix = None
    contexts = {}
    for r in group:
        if r["scores"] is None:
            continue
        r["prompts"] = {"Generic": GENERIC_PROMPT, "Inventory": INVENTORY, **r["mc"]}
        for text in r["prompts"].values():
            contexts.setdefault(text, set()).add(r["target_token_id"])
    # Match the original one-token suffix convention. All reports use archived V1/V2.
    donors = {}
    for text, ids in contexts.items():
        tokens = sorted(ids)
        g = replay(src, text, tokens[:1])
        donors[text] = factors(wrapper, g, cfg, tokens)
        del g
    result = []
    for r in group:
        item = {k: r[k] for k in FIELDS}
        item.update(scores=None)
        if r["scores"] is not None:
            s = r["scores"]
            token = r["target_token_id"]
            g = replay(src, r["question"], r["response_token_ids"])
            _, before = exclusion_positions(
                wrapper.processor.tokenizer, g.prompt_ids, g.image_end, r["question"], r["target"]
            )
            stop = min(before) - g.image_end
            bank = {name: donors[text] for name, text in r["prompts"].items()}
            bank["Prefix"] = factors(wrapper, g, cfg, [token], stop=stop)
            response = response_state(g, cfg, r["target_token_index"])
            del g
            local = s["LSS"]
            h = r["components"]["CCS"] / r["components"]["InstructionConfidence"]
            a1 = s["GenericCAFe"]
            a2 = bank["Prefix"][token][0]
            recalc, p, z = bank["Generic"][token]
            err = abs(recalc - a1) / a1
            stats["max_generic_relative_error"] = max(stats["max_generic_relative_error"], err)
            if err > 1e-5 or abs(p - r["generic_mean"]) > 1e-5 * r["generic_mean"]:
                raise ValueError(
                    f"Generic replay drift {key(r)} {recalc} vs {a1}, {p} vs {r['generic_mean']}"
                )
            bank["Generic"] = {token: (a1, r["generic_mean"], z)}
            scores = combine(cfg, response, local, h, bank, token)
            scores.update({k: s[k] for k in BASE})
            scores.update(
                Generic_CLS=s["V2"],
                Generic_Conf=s["V1"],
                Blend_CLS=local * math.sqrt(a1 * a2),
                Routed_CLS=s["V2"] if r["word_count"] < 3 else scores["Prefix_CLS"],
            )
            item.update(
                scores=scores,
                prefix_positions=stop,
                words_before_name=r["word_count"],
                prefix_max=a2,
                prefix_mean=bank["Prefix"][token][1],
                generic_rel_error=err,
            )
        validate(item, r)
        result.append(item)
    if timing_slot is not None:
        candidates = [
            i for i, r in enumerate(group) if r["condition"] == "conditional" and r["mode"] == "fixed"
        ]
        if candidates:
            idx = min(candidates, key=lambda i: group[i]["pair_id"])
            times = time_contexts(wrapper, replay, cfg, src, group[idx])
            if timing_slot >= 10 and times is not None:
                result[idx]["context_ms"] = times
    torch.cuda.synchronize()
    stats["donor_forwards"] += len(contexts)
    replay.prefix = None
    return result


def run(args):
    model = args.model
    out = ROOT / "scores" / model
    started = time.monotonic()
    print(now(), "validating", model, flush=True)
    cfg, images, bank, digest = load(model)
    print(now(), "verified", len(images), "images", len(bank), "rows", flush=True)
    if args.check_data:
        return 0
    if os.environ.get("CUDA_VISIBLE_DEVICES") != gpu_uuid():
        raise RuntimeError("Launch with run_s1s2_wide.py")
    out.mkdir(exist_ok=True, parents=True)
    checkpoint_config(out, model, digest, cfg)
    journal = out / "scores.jsonl"
    timing = json.loads((SOURCE / "controls" / "design.json").read_text())
    assert timing["warmup"] == 10 and timing["timed"] == 100
    slots = {p: i for i, p in enumerate(timing["images"][:110])}
    fresh = [p for p in images if images[p][0]["cohort"] == "fresh"]
    assert len(fresh) == 1000 and set(timing["images"]) == set(fresh)
    done = set() if args.probe else existing(journal, bank)
    paths = (
        probe_images(images, model)
        if args.probe
        else sorted(
            images,
            key=lambda p: (
                {"fresh": 0, "9173": 1, "9174": 2}[images[p][0]["cohort"]],
                images[p][0]["dataset"],
                p,
            ),
        )
    )
    if not args.probe:
        paths = list(slots) + [p for p in paths if p not in slots]
    paths = [p for p in paths if any(key(r) not in done for r in images[p])]
    if gpu_check() < 22 * 1024:
        return 75
    import torch
    from false_premise_replay import ImagePrefixReplay
    from s1s2_math import low_memory_vision

    device = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or str(device.uuid).lower().removeprefix(
        "gpu-"
    ) != gpu_uuid().lower().removeprefix("gpu-"):
        raise RuntimeError("Unexpected physical GPU")
    torch.cuda.set_per_process_memory_fraction(CAP_GIB * GIB / device.total_memory, 0)
    print(now(), "loading", model, device.name, "lean", args.lean, "cap", CAP_GIB, flush=True)
    wrapper = build_model(argparse.Namespace(lvlm=model, model_path=default_model_path(model)))
    replay = ImagePrefixReplay(wrapper)
    stats = Counter()
    start = time.monotonic()
    resumed = len(done)

    def snapshot():
        return dict(
            model=model,
            lean=args.lean,
            probe=args.probe,
            updated_utc=now(),
            pid=os.getpid(),
            elapsed_s=round(time.monotonic() - started, 2),
            inference_s=round(time.monotonic() - start, 2),
            resumed_rows=resumed,
            rows=len(done),
            expected_rows=24 * len(paths) if args.probe else len(bank),
            peak_allocated_gib=round(torch.cuda.max_memory_allocated() / GIB, 4),
            peak_reserved_gib=round(torch.cuda.max_memory_reserved() / GIB, 4),
            prefix_runs=replay.prefix_runs,
            hits=replay.cache_hits,
            fallbacks=replay.fallbacks,
            **dict(stats),
        )

    mode = low_memory_vision(wrapper) if args.lean else nullcontext()
    with torch.inference_mode(), mode, nullcontext() if args.probe else journal.open("a") as stream:
        for i, path in enumerate(paths, 1):
            group = [r for r in images[path] if key(r) not in done]
            result = run_image(
                wrapper, replay, cfg, path, group, stats, 0 if args.probe else slots.get(path)
            )
            if not args.probe:
                stream.write("".join(json.dumps(x, allow_nan=False) + "\n" for x in result))
                stream.flush()
            done.update(key(r) for r in result)
            stats["images_processed"] += 1
            stats["scored_new"] += sum(r["scores"] is not None for r in result)
            if args.probe or i == 1 or i % 10 == 0 or i == len(paths):
                event = snapshot()
                print(now(), path, event, flush=True)
                if not args.probe:
                    write_report(out / "progress.json", event)
                if torch.cuda.mem_get_info()[0] < 1536 * (1 << 20):
                    return 75
    if args.probe:
        assert len(done) == 24 * len(paths)
    elif len(done) != len(bank):
        raise RuntimeError("Incomplete journal")
    else:
        write_report(out / "progress.json", snapshot())
    write_report(
        out / ("probe.json" if args.probe else "complete.json"),
        dict(snapshot(), success=True, probe_paths=paths if args.probe else []),
    )
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--lean", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if args.check_data:
        return run(args)
    ROOT.mkdir(exist_ok=True, parents=True)
    with (ROOT / ".worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            return run(args)
        except RuntimeError as e:
            if "out of memory" not in str(e).lower():
                raise
            print(now(), "GPU memory cap reached", e, flush=True)
            return 70


if __name__ == "__main__":
    raise SystemExit(main())
