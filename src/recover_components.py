"""Recover the InsLen score components of saved LLaVA answers."""

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from evaluate_presence import ROOT, PresenceLLaVA, inspect_instruction, read_results, write_json
from detector.detector import _lm_head_probs, _lm_head_raw, _top_k_cos


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(viewer_path):
    # The viewer identifies the final reviewed records, including name corrections.
    text = viewer_path.read_text()
    viewer = json.loads(text.removeprefix("window.PRESENCE_DATA = ").strip().removesuffix(";"))
    wanted = {}
    for pair in viewer["pairs"]:
        for condition in viewer["meta"]["conditions"]:
            record = pair[condition]
            key = (pair["id"], condition)
            assert key not in wanted and record["scores"] is not None, key
            wanted[key] = (pair, record)
    sources, configs, records = {}, {}, []
    folders = sorted({r["source_run"] for _, r in wanted.values()})
    for name in folders:
        folder = ROOT / name
        config = json.loads((folder / "config.json").read_text())
        configs[name] = config
        sources[name] = {file: digest(folder / file) for file in ("config.json", "responses.jsonl")}
        seen = set()
        with (folder / "responses.jsonl").open() as stream:
            for line in stream:
                record = json.loads(line)
                key = (record["pair_id"], record["condition"])
                assert key not in seen, (name, key)
                seen.add(key)
                if key not in wanted or wanted[key][1]["source_run"] != name:
                    continue
                pair, shown = wanted[key]
                assert all(
                    record[k] == pair[k] for k in ("dataset", "image", "target", "object", "label")
                ), key
                assert all(
                    record.get(k) == shown.get(k)
                    for k in (
                        "question",
                        "answer",
                        "span",
                        "status",
                        "token_index",
                        "lexical_token_id",
                        "scores",
                    )
                ), key
                record["source_run"] = name
                records.append(record)
    assert len(records) == len(wanted)
    reference = configs[folders[0]]
    for config in configs.values():
        assert all(config[k] == reference[k] for k in ("model", "model_path", "detector_params"))
    records.sort(key=lambda r: (r["dataset"], r["pair_id"], r["condition"]))
    return records, reference, sources


def pilot_records(records, count):
    # Cover both labels, both benchmarks, all prompts, and reviewed/extreme positions.
    groups = defaultdict(list)
    for record in records:
        groups[(record["dataset"], record["condition"], record["label"])].append(record)
    rng = random.Random(0)
    for group in groups.values():
        rng.shuffle(group)
    selected = [max(records, key=lambda r: r["token_index"])]
    selected += [r for r in records if r.get("review")][:10]
    selected = list({(r["pair_id"], r["condition"]): r for r in selected}.values())
    seen = {(r["pair_id"], r["condition"]) for r in selected}
    while len(selected) < min(count, len(records)):
        for group in groups.values():
            if not group or len(selected) >= count:
                continue
            record = group.pop()
            key = (record["pair_id"], record["condition"])
            if key not in seen:
                selected.append(record)
                seen.add(key)
    return selected[:count]


@torch.inference_mode()
def recover(model, record, params):
    index, token = record["token_index"], record["lexical_token_id"]
    assert 0 <= index < len(record["generated_token_ids"])
    inputs = model._build_inputs(str(ROOT / record["image"]), record["question"])
    assert inputs["input_ids"][0].tolist() == record["prompt_token_ids"], "Prompt tokenization changed"
    image_start, image_end = model._image_token_span(inputs["input_ids"][0])
    step = model.model(
        **inputs, use_cache=True, output_hidden_states=True, output_attentions=False, return_dict=True
    )
    prompt_hidden = torch.stack(step.hidden_states)
    cache = step.past_key_values
    prompt_length = inputs["input_ids"].shape[1]
    for j in range(index):
        step = model.model(
            input_ids=torch.tensor(
                [[record["generated_token_ids"][j]]], device=inputs["input_ids"].device
            ),
            past_key_values=cache,
            attention_mask=torch.ones(
                (1, prompt_length + j + 1), device=inputs["input_ids"].device, dtype=torch.long
            ),
            use_cache=True,
            output_hidden_states=True,
            output_attentions=False,
            return_dict=True,
        )
        cache = step.past_key_values
    ii, it, iq = params["ils_image_layer"], params["ils_text_layer"], params["ils_instruction_layer"]
    probabilities = _lm_head_probs(model, prompt_hidden[iq, 0, image_end + 1 :], params["scale"])
    cafe = probabilities[:, token].max(dim=-1).values
    confidence = torch.topk(probabilities[:, token], dim=0, k=params["context_num"]).values.mean().item()
    image_probabilities = _lm_head_raw(model, prompt_hidden[ii], params["scale"], image_start, image_end)
    local = _top_k_cos(
        token,
        F.normalize(step.hidden_states[it][0, -1], p=2, dim=-1),
        prompt_hidden[ii, 0, image_start : image_end + 1].unsqueeze(0),
        image_probabilities,
        params["k"],
        1,
    )
    cls = (cafe.reshape(1, 1).to(local.device) * local).item()
    old = record["scores"]
    # Fail on a mismatch instead of replacing or silently changing original scores.
    for name, actual in (("CLS", cls), ("MeanProb", confidence)):
        if not math.isclose(actual, old[name], rel_tol=1e-5, abs_tol=1e-10):
            raise ValueError(
                f"Replay mismatch: {record['pair_id']} {record['condition']} {name}: {actual} vs {old[name]}"
            )
    assert old["MeanProb"] > 0
    consistency = old["CCS"] / old["MeanProb"]
    values = dict(
        S_cafe=cafe.item(),
        LocalVisualSimilarity=local.item(),
        InstructionConfidence=old["MeanProb"],
        ContextConsistency=consistency,
        ContextDistance=params["bias"] - consistency,
    )
    assert all(math.isfinite(v) for v in values.values())
    return dict(
        pair_id=record["pair_id"],
        dataset=record["dataset"],
        condition=record["condition"],
        target=record["target"],
        label=record["label"],
        source_run=record["source_run"],
        token_index=index,
        lexical_token_id=token,
        components=values,
        replay_CLS=cls,
        original_CLS=old["CLS"],
        replay_MeanProb=confidence,
        original_CCS=old["CCS"],
    )


@torch.inference_mode()
def recover_instruction(model, record, params):
    # Both confidence terms depend only on the image-conditioned prompt states.
    inputs = model._build_inputs(str(ROOT / record["image"]), record["question"])
    assert inputs["input_ids"][0].tolist() == record["prompt_token_ids"], "Prompt tokenization changed"
    _, image_end = model._image_token_span(inputs["input_ids"][0])
    step = model.model(
        **inputs, use_cache=True, output_hidden_states=True, output_attentions=False, return_dict=True
    )
    trace = inspect_instruction(
        model,
        torch.stack(step.hidden_states),
        record["prompt_token_ids"],
        record["lexical_token_id"],
        image_end,
        params,
    )
    confidence, original = trace["InstructionConfidence"], record["scores"]["MeanProb"]
    if not math.isclose(confidence, original, rel_tol=1e-5, abs_tol=1e-10):
        raise ValueError(
            f"Replay mismatch: {record['pair_id']} {record['condition']} MeanProb: {confidence} vs {original}"
        )
    return dict(
        pair_id=record["pair_id"],
        dataset=record["dataset"],
        condition=record["condition"],
        image=record["image"],
        question=record["question"],
        target=record["target"],
        label=record["label"],
        source=record["source"],
        source_run=record["source_run"],
        token_index=record["token_index"],
        lexical_token_id=record["lexical_token_id"],
        instruction_trace=trace,
        original_MeanProb=original,
        replay_MeanProb=confidence,
        MeanProb_absolute_error=abs(confidence - original),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--viewer-data", type=Path, default=ROOT / "vis/data.js")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--pilot", type=int, default=0, help="Replay a representative subset; 0 means all"
    )
    parser.add_argument(
        "--instruction-only",
        action="store_true",
        help="Save selected prompt positions and vocabulary probabilities without replaying the answer",
    )
    parser.add_argument(
        "--pair-ids-file",
        type=Path,
        help="One pair ID per line; retain every condition for each selected pair",
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--log-every", type=int, default=25)
    args = parser.parse_args()
    assert args.pilot >= 0 and args.log_every > 0 and 0 <= args.shard_index < args.num_shards
    if args.pair_ids_file and args.pilot:
        parser.error("Use --pair-ids-file or --pilot, not both; --pilot selects individual answers")
    torch.set_num_threads(4)
    records, original_config, sources = load_inputs(args.viewer_data)
    total = len(records)
    if args.pair_ids_file:
        pair_ids = [line.strip() for line in args.pair_ids_file.read_text().splitlines() if line.strip()]
        if not pair_ids or len(set(pair_ids)) != len(pair_ids):
            parser.error("Pair ID file must contain distinct, nonempty pair IDs")
        pair_ids = set(pair_ids)
        unknown = pair_ids - {r["pair_id"] for r in records}
        if unknown:
            parser.error(f"Unknown pair IDs: {', '.join(sorted(unknown))}")
        records = [r for r in records if r["pair_id"] in pair_ids]
    if args.pilot:
        records = pilot_records(records, args.pilot)
    records = records[args.shard_index :: args.num_shards]
    run = args.output_dir.resolve()
    run.mkdir(parents=True, exist_ok=True)
    config = dict(
        model=original_config["model"],
        model_path=original_config["model_path"],
        detector_params=original_config["detector_params"],
        sources=sources,
        total_records=total,
        expected_records=len(records),
        pilot=args.pilot,
        shard_index=args.shard_index,
        num_shards=args.num_shards,
        script_sha256=digest(Path(__file__)),
        selection_sha256=hashlib.sha256(
            json.dumps([(r["pair_id"], r["condition"]) for r in records]).encode()
        ).hexdigest(),
        context_consistency="CCS / MeanProb from original saved scores; subject to stored precision",
        replay="eager fp16, cached one-token steps, saved prompt and response prefix, no attention outputs",
    )
    if args.pair_ids_file:
        config.update(
            pair_ids_file=str(args.pair_ids_file.resolve()), pair_ids_sha256=digest(args.pair_ids_file)
        )
    if args.instruction_only:
        config.update(
            instruction_only=True,
            instruction_helper_sha256=digest(Path(inspect_instruction.__code__.co_filename)),
            replay="eager fp16, saved image and prompt only, no answer replay or attention outputs",
        )
        config.pop("context_consistency")
    output_path = run / ("instruction_traces.jsonl" if args.instruction_only else "components.jsonl")
    config_path = run / "config.json"
    if config_path.exists():
        assert json.loads(config_path.read_text()) == config, "Resume settings or source data changed"
    else:
        write_json(config_path, config)
    completed = read_results(output_path)
    expected = {(r["pair_id"], r["condition"]) for r in records}
    assert completed.keys() <= expected
    pending = [r for r in records if (r["pair_id"], r["condition"]) not in completed]
    print(
        f"Selected {len(records):,}/{total:,} records; {len(completed):,} completed; {len(pending):,} pending.",
        flush=True,
    )
    if not pending:
        return
    load_start = time.perf_counter()
    model = PresenceLLaVA(SimpleNamespace(lvlm=config["model"], model_path=config["model_path"]))
    model.model.config.output_attentions = False
    model.model.config.text_config.output_attentions = False
    model.model.eval()
    operation = "Inspecting saved prompts" if args.instruction_only else "Replaying saved prefixes"
    print(f"Model loaded in {time.perf_counter() - load_start:.1f}s. {operation}.", flush=True)
    timings = []
    started = time.perf_counter()
    initial_done = len(completed)
    status = {}
    recover_record = recover_instruction if args.instruction_only else recover
    try:
        with output_path.open("a") as stream:
            for i, record in enumerate(pending, 1):
                tick = time.perf_counter()
                result = recover_record(model, record, config["detector_params"])
                torch.cuda.synchronize()
                duration = time.perf_counter() - tick
                timings.append(duration)
                result["seconds"] = duration
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                done = initial_done + i
                if i == 1 or i % args.log_every == 0 or i == len(pending):
                    measured = timings[1:] if len(timings) > 1 else timings
                    average = sum(measured) / len(measured)
                    recent = timings[-100:]
                    status = dict(
                        state="complete" if done == len(records) else "running",
                        completed=done,
                        expected=len(records),
                        elapsed_seconds=time.perf_counter() - started,
                        mean_seconds_per_record=average,
                        recent_seconds_per_record=sum(recent) / len(recent),
                        remaining_seconds=(len(records) - done) * average,
                        projected_full_one_gpu_seconds=total * average,
                        updated_utc=datetime.now(timezone.utc).isoformat(),
                    )
                    write_json(run / "status.json", status)
                    print(
                        f"{done:,}/{len(records):,} | {average:.3f} s/record | remaining {status['remaining_seconds'] / 3600:.2f} h",
                        flush=True,
                    )
    except Exception as error:
        status.update(
            state="failed", error=str(error), updated_utc=datetime.now(timezone.utc).isoformat()
        )
        write_json(run / "status.json", status)
        raise
    print(f"Results saved to {output_path}", flush=True)


if __name__ == "__main__":
    main()
