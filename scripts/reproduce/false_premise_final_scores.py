"""Evaluate frozen InsLen variants on the six original question templates.

The runner calls score() once for fixed replies and once for generated replies.
Existing answers and scores are reused only for matching (image, target, prompt,
token, configuration) records. New fixed responses share a decoder image prefix.
A generic prompt is projected once per image to score the actual target token
IDs, even when they differ across generated and fixed answers. Its post-image
prompt states are causal and do not depend on response labels or wording.

V1 keeps both similarities and substitutes generic CAFe and generic mean
instruction confidence. V2 is the original local visual similarity multiplied
by generic CAFe. These rules and all detector settings are constant across
cohorts. No weights are selected using final test scores. The append-only
score journal keeps one row for every pair, question and response mode, even
when no mention is scorable. The worker can resume between any two rows.
"""
import json
import math
import time
from collections import Counter, defaultdict
from functools import cache
from itertools import groupby

from false_premise_common import GENERIC_PROMPT, NATURAL_CONDITIONS, _dataset_sha256
from false_premise_settings import extension_settings
from false_premise_teacher import fixed_answer_ids
from sweep_caption import PROJECT_ROOT
from sweep_pope import write_report

SOURCE = PROJECT_ROOT / "results"
KEYS = ("dataset", "image", "target", "label")
BASE = ("InsLen", "CLS", "LSS", "GLSIM", "SVAR")
CONDITIONS = tuple(NATURAL_CONDITIONS)


def rows(path, repair=False):
    """Only repair an incomplete trailing line in this experiment's own file."""
    with path.open("rb+" if repair else "rb") as stream:
        while line := stream.readline():
            if not line.endswith(b"\n"):
                if not repair:
                    raise ValueError(f"Incomplete input {path}")
                stream.truncate(stream.tell() - len(line))
                break
            yield json.loads(line)


def verify(r, pair):
    if any(r[k] != pair[k] for k in KEYS) or r["question"] != pair["natural_questions"][r["condition"]]:
        raise ValueError(f"Unexpected target or wording for {r['pair_id']} {r['condition']}")


def fixed_archive(model, pairs, settings):
    """Read completed controlled runs without modifying either archive."""
    result = {}
    files = (("9173", "false_premise_9173", "teacher"),
             ("9174", "false_premise_scale_9174", "extra_teacher"))
    for cohort, folder, stage in files:
        root = SOURCE / folder
        path = root / stage / model
        cfg = json.loads((path / "config.json").read_text())
        if (cfg["manifest_sha256"] != _dataset_sha256(root / "manifest.json")
                or cfg["model"] != model or cfg["settings"] != settings):
            raise ValueError(f"Unexpected teacher config in {path}")
        for r in rows(path / "test_scores.jsonl"):
            key, c = r["pair_id"], r["condition"]
            pair = pairs.get(key)
            if pair is None or c not in CONDITIONS or pair["cohort"] != cohort:
                continue
            verify(r, pair)
            if r["fixed_answer"] != pair["fixed_answer"] or (key, c) in result:
                raise ValueError(f"Unexpected answer or duplicate {key}/{c}")
            result[key, c] = (r["response_token_ids"], r["target_token_index"],
                              r["target_token_id"], r["scores"])
    return result


def natural_archive(path, pairs):
    result = {}
    for r in rows(path):
        key, c = r["pair_id"], r["condition"]
        verify(r, pairs[key])
        if (key,c) in result or c not in CONDITIONS:
            raise ValueError(f"Duplicate or unknown natural condition {key}/{c}")
        token = r.get("lexical_token_id")
        if r["scores"] is not None and (token is None or r["generated_token_ids"][r["token_index"]] != token):
            raise ValueError(f"Token alignment mismatch {key}/{c}")
        result[key,c] = (token, r["scores"], r.get("status"))
    if len(result) != len(pairs) * len(CONDITIONS):
        raise ValueError("Incomplete natural responses")
    return result


def combine(s, generic, weight):
    """Use the recipient context vector, including its top positions, in V1."""
    cafe, confidence = generic
    if min(cafe, confidence, s["InstructionConfidence"]) <= 0:
        raise ValueError("Invalid donor or recipient confidence")
    original = weight * s["LSS"] * s["CAFe"] + (1-weight) * s["CCS"]
    if not math.isclose(original, s["InsLen"], rel_tol=5e-5, abs_tol=1e-8):
        raise ValueError("Cannot reconstruct original detector score")
    local = s["LSS"] * cafe
    context = s["CCS"] / s["InstructionConfidence"]
    hybrid = weight * local + (1-weight) * context * confidence
    return {**{k: s[k] for k in BASE}, "GenericCAFe": cafe, "V1": hybrid, "V2": local}


def generic_factors(wrapper, generated, config, ids, check):
    """Compute top-1 and top-m prompt probabilities for multiple vocabulary IDs.

    Cross-check against the unmodified InsLen scorer on the first image.
    Use one actual token as the placeholder response for the generic prompt.
    Only prompt positions are projected; no answer states enter the result.
    """
    import torch
    from sweep_common import _final_norm, score_candidates

    span = (generated.instruction_text if config.get("instruction_text_only")
            else slice(generated.image_end + 1, None))
    if span is None:
        raise ValueError("No aligned generic instruction")
    layer = config["instruction_layer"]
    states = generated.prompt[layer][span]
    if (config.get("lens_norm", config.get("norm", False))
            and layer % len(generated.prompt) != len(generated.prompt)-1):
        states = _final_norm(wrapper)(states)
    head = wrapper.model.get_output_embeddings()
    logits = head(states.to(head.weight.dtype)).float() * config.get("instruction_scale", config["scale"])
    probs = logits.softmax(-1).index_select(-1, torch.tensor(ids, device=logits.device)).T
    top = probs.topk(min(config["context_num"], len(states)), dim=1).values
    out = torch.stack([top[:, 0], top.mean(1)], dim=1).tolist()
    if check:
        refs = {k: dict(config, diagnostic_component=k) for k in ("CAFe", "confidence")}
        expected = score_candidates(wrapper, generated, [(0, i) for i in ids], refs)
        for value, ref in zip(out, zip(expected["CAFe"], expected["confidence"]), strict=True):
            if not all(math.isclose(a, b, rel_tol=2e-5, abs_tol=1e-10) for a,b in zip(value,ref)):
                raise ValueError(f"Generic projection mismatch {value} vs {ref}")
        print("Generic confidence matches reference scorer for", len(ids), "token IDs", flush=True)
    return dict(zip(ids, out, strict=True))


def progress(path, index):
    """Recover completed keys and generic scores for exact same-image token IDs."""
    seen, donors = set(), {}
    if path.exists():
        for r in rows(path, repair=True):
            i, m, c = r["pair_id"], r["mode"], r["condition"]
            if (i,m,c) in seen or m not in ("fixed","natural") or c not in CONDITIONS:
                raise ValueError(f"Unexpected score key {i}/{m}/{c}")
            verify(r, index[i])
            if r["cohort"] != index[i]["cohort"] or (r["scores"] is None and m=="fixed"):
                raise ValueError(f"Mismatched score cohort {i}")
            seen.add((i,m,c))
            if r["scores"] is not None:
                donors[r["image"], r["target_token_id"]] = (r["scores"]["GenericCAFe"],
                                                              r["generic_mean"])
    return seen, donors


def score(root, model, pairs, mode, get_model):
    import torch
    from false_premise_replay import ImagePrefixReplay
    from sweep_common import score_candidates

    out = root / "scores" / model
    out.mkdir(parents=True, exist_ok=True)
    path = out / "scores.jsonl"
    index = {p["pair_id"]: p for p in pairs}
    settings = extension_settings(model)
    ins = settings["InsLen"]
    seen, donors = progress(path, index)
    expected = len(pairs) * len(CONDITIONS)
    start = sum(m==mode for _,m,_ in seen)
    if start == expected:
        print(mode, model, "already complete", start)
        return
    fixed = mode=="fixed"
    archive = (fixed_archive(model, index, settings) if fixed else
               natural_archive(root / "natural" / model / "responses.jsonl", index))
    print(mode, model, "available source rows", len(archive), "resume at", start, "/", expected, flush=True)
    replay = None
    stats = Counter()
    begin = time.monotonic()

    @cache
    def answer(text, target):
        return fixed_answer_ids(get_model().processor.tokenizer, text, target)

    def record():
        entry = dict(mode=mode, model=model, complete=start+stats["written"], expected=expected,
                     elapsed_s=round(time.monotonic()-begin,2), resumed=start, counters=dict(stats))
        write_report(out / (mode + "_progress.json"), entry)
        print(entry, flush=True)

    order = sorted(pairs, key=lambda p: (p["cohort"] == "fresh", p["dataset"], p["image"], p["pair_id"]))
    with path.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for image, group in groupby(order, key=lambda p: p["image"]):
            work = []
            for p in group:
                key = p["pair_id"]
                for c in CONDITIONS:
                    if (key,mode,c) in seen:
                        continue
                    question = p["natural_questions"][c]
                    row = {k:p[k] for k in (*KEYS, "pair_id", "cohort")}
                    row.update(condition=c, mode=mode, question=question)
                    s = None
                    if fixed:
                        ids, loc = answer(p["fixed_answer"], p["target"])
                        token = ids[loc]
                        if (key,c) in archive:
                            saved_ids, pos, saved_token, s = archive[key,c]
                            if (ids,loc,token)!=(saved_ids,pos,saved_token):
                                raise ValueError(f"Changed answer tokenization {key}/{c}")
                        row.update(response_token_ids=ids, target_token_index=loc,
                                   source="cached" if s is not None else "replay")
                    else:
                        token, s, status = archive[key,c]
                        row.update(source="natural", mention_status=status)
                    row["target_token_id"] = token
                    work.append((row,s))
            if not work:
                continue
            ids_needed = sorted({r["target_token_id"] for r,s in work if (s is not None or fixed)
                                 and (image,r["target_token_id"]) not in donors})
            if replay is None and (fixed or ids_needed):
                replay = ImagePrefixReplay(get_model())
            filename = str(PROJECT_ROOT / image)
            if ids_needed:
                generic = replay(filename, GENERIC_PROMPT, ids_needed[:1])
                factors = generic_factors(get_model(), generic, ins, ids_needed, not stats["generic_images"])
                del generic
                donors.update({(image,k):v for k,v in factors.items()})
                stats["generic_images"] += 1
                stats["generic_ids"] += len(factors)
            for row,s in work:
                token = row["target_token_id"]
                if fixed and s is None:
                    generated = replay(filename, row["question"], row["response_token_ids"])
                    values = score_candidates(get_model(), generated, [(row["target_token_index"],token)], settings)
                    s = {k:v[0] for k,v in values.items()}
                    del generated
                stats[row["source"]] += 1
                if s is None:
                    stats["unscored"] += 1
                    row["scores"] = None
                else:
                    donor = donors[image,token]
                    row["scores"] = combine(s,donor,ins["weight"])
                    row["generic_mean"] = donor[1]
                    row["components"] = {k:s[k] for k in ("CCS","CAFe","InstructionConfidence")}
                stream.write(json.dumps(row, allow_nan=False, ensure_ascii=False)+"\n")
                stats["written"] += 1
            stream.flush()
            if stats["written"] <= 12 or stats["written"]//300 != (stats["written"]-len(work))//300:
                record()
    record()
    if start+stats["written"] != expected:
        raise ValueError(f"Incomplete scores for {model}/{mode}")

