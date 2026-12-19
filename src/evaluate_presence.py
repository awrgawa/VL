"""Generate LLaVA answers and align target mentions for the midterm study."""

import csv
import hashlib
import json
import random
import re
import sys
from argparse import ArgumentParser
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external/InsLen"))
from detector.detector import (
    _build_word_state,
    _lm_head_probs,
    _lm_head_raw,
    calibrated_local_score,
    context_consistency_score,
    score_global,
    score_mean_prob,
    score_svar,
    score_top_k,
)
from lvlm.LLaVA import LLaVA
from util import param_dict

MODEL = "llava-1.5-7b-hf"
CONDITIONS = ("conditional", "presupposing")
METHODS = ("InsLen", "GLSIM", "SVAR", "CLS", "CCS", "LSS", "Global", "MeanProb")
PRONOUNS = re.compile(
    r"\b(it|its|they|them|their|one|ones|that|this|those|these|he|she|him|her)\b", re.I
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def read_results(path):
    records = {}
    if path.exists():
        lines = path.read_bytes().splitlines(keepends=True)
        offset = 0
        for i, line in enumerate(lines):
            try:
                record = json.loads(line)
            except (ValueError, UnicodeDecodeError):
                if i != len(lines) - 1 or line.endswith(b"\n"):
                    raise ValueError(f"Invalid result JSON at {path}:{i + 1}")
                # An interrupted write can leave only the last record incomplete.
                with path.open("r+b") as stream:
                    stream.truncate(offset)
                print("Removed an incomplete final result line; it will be generated again.")
                break
            key = (record["pair_id"], record["condition"])
            if key in records:
                raise ValueError(f"Duplicate saved result: {key}")
            records[key] = record
            offset += len(line)
        if records and path.stat().st_size and not path.read_bytes().endswith(b"\n"):
            with path.open("ab") as stream:
                stream.write(b"\n")
    return records


def merge_results(sources, pairs, config):
    # Combine response records first; never average AUROC/AUPR across parts.
    settings = (
        "dataset",
        "model_path",
        "temperature",
        "max_tokens",
        "seed",
        "model",
        "data_sha256",
        "dataset_metadata_sha256",
        "detector_params",
        "inslen_weights",
        "glsim_weights",
        "script_sha256",
    )
    conditions = config.get("conditions", list(CONDITIONS))
    merged = {}
    for source in sources:
        saved = json.loads((source / "config.json").read_text())
        if any(saved.get(key) != config[key] for key in settings):
            raise ValueError(f"Incompatible data, model, settings or code in {source}")
        if saved.get("save_instruction_trace", False) != config.get("save_instruction_trace", False):
            raise ValueError(f"Incompatible instruction trace setting in {source}")
        if saved.get("conditions", list(CONDITIONS)) != conditions:
            raise ValueError(f"Incompatible prompt conditions in {source}")
        selected = pairs[saved.get("offset", 0) :]
        if saved["limit"]:
            selected = selected[: saved["limit"]]
        expected = {(p["pair_id"], c) for p in selected for c in conditions}
        records = read_results(source / "responses.jsonl")
        if not expected or records.keys() != expected:
            raise ValueError(f"Incomplete or unexpected responses in {source}")
        if merged.keys() & records.keys():
            raise ValueError(f"Overlapping response records in {source}")
        merged.update(records)
    expected = {(p["pair_id"], c) for p in pairs for c in conditions}
    if merged.keys() != expected:
        raise ValueError("Merged responses do not cover the complete dataset")
    return {(p["pair_id"], c): merged[(p["pair_id"], c)] for p in pairs for c in conditions}


def find_mention(answer, target_class, vocabulary, pattern):
    # Match all classes longest-first: 'hot dog' must not count as 'dog'.
    mentions, ambiguous_can = [], False
    for match in pattern.finditer(answer):
        word = re.sub(r"\s+", " ", match[0].lower())
        if vocabulary[word] != target_class:
            continue
        # Bare 'can' may be a modal; require a clear noun determiner.
        if target_class == "Canned" and word == "can":
            if not re.search(
                r"\b(a|an|the|any|no|each|every|another)\s+$", answer[: match.start()], re.I
            ):
                ambiguous_can = True
                continue
        mentions.append(match)
    if mentions:
        first = mentions[0]
        return "explicit", [first.start(), first.end()], len(mentions)
    return ("review_needed" if ambiguous_can or PRONOUNS.search(answer) else "no_span"), None, 0


def token_at_span(tokenizer, ids, answer, span):
    start, end = span
    if not (0 <= start < end <= len(answer)) or not answer[start:end].strip():
        raise ValueError(f"Invalid character span {span} in {answer!r}")
    start += len(answer[start:end]) - len(answer[start:end].lstrip())
    # Prefix matching tolerates incomplete Unicode bytes; prefix lengths do not.
    prefix = answer[: start + 1]
    for index in range(len(ids)):
        decoded = tokenizer.decode(
            ids[: index + 1], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        if decoded.startswith(prefix):
            return index
    raise ValueError(f"Cannot align selected span {span} with generated tokens")


class PresenceLLaVA(LLaVA):
    def build_model(self, args):
        self.model = (
            LlavaForConditionalGeneration.from_pretrained(
                args.model_path,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                attn_implementation="eager",
                output_hidden_states=True,
                output_attentions=True,
            )
            .to(0)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(args.model_path)
        self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<image>")


@torch.inference_mode()
def inspect_instruction(
    model, prompt_hidden, prompt_token_ids, lexical_token, image_end, params, question_probs=None
):
    """Inspect the exact post-image positions used by InsLen, including delimiters."""
    tokenizer = model.processor.tokenizer
    ids = list(prompt_token_ids)
    start = image_end + 1
    layer, scale, count = params["ils_instruction_layer"], params["scale"], params["context_num"]
    logits = model.model.lm_head(prompt_hidden[layer, 0, start:]).detach().cpu().float()
    if question_probs is None:
        question_probs = (scale * logits).softmax(dim=-1)
    if logits.shape != question_probs.shape or logits.shape[0] != len(ids) - start:
        raise ValueError("Instruction trace positions do not match the saved prompt tokens")
    probabilities, positions = torch.topk(question_probs[:, lexical_token], k=count, dim=0)

    def token_info(token):
        token = int(token)
        return dict(
            token_id=token,
            piece=tokenizer.convert_ids_to_tokens(token),
            text=tokenizer.decode(
                [token], skip_special_tokens=False, clean_up_tokenization_spaces=False
            ),
        )

    def distribution(row):
        values, tokens = torch.topk(row, k=min(10, row.numel()))
        target_probability = row[lexical_token].item()
        return dict(
            target_probability=target_probability,
            target_probability_percent=100 * target_probability,
            target_rank=1 + int((row > row[lexical_token]).sum()),
            top10=[
                dict(
                    **token_info(token), probability=value.item(), probability_percent=100 * value.item()
                )
                for token, value in zip(tokens.tolist(), values)
            ],
        )

    selected = []
    for selection_rank, relative in enumerate(positions.tolist(), 1):
        absolute = start + relative
        selected.append(
            dict(
                selection_rank=selection_rank,
                instruction_position=relative,
                prompt_position=absolute,
                input_token=token_info(ids[absolute]),
                next_prompt_token=token_info(ids[absolute + 1]) if absolute + 1 < len(ids) else None,
                prefix_text=tokenizer.decode(
                    ids[max(start, absolute - 12) : absolute + 1],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                ),
                inslen=distribution(question_probs[relative]),
                unscaled=distribution(logits[relative].softmax(dim=-1)),
            )
        )
    cafe, cafe_position = question_probs[:, lexical_token].max(dim=0)
    return dict(
        instruction_layer=layer,
        scale=scale,
        context_num=count,
        positions_are_zero_based=True,
        instruction_start_position=start,
        probability_note="Full-vocabulary softmax of image-conditioned intermediate-layer lm_head logits. "
        "inslen uses scale * logits; unscaled uses logits. Neither is the final-layer generation distribution.",
        target_token=token_info(lexical_token),
        S_cafe=cafe.item(),
        S_cafe_prompt_position=start + cafe_position.item(),
        InstructionConfidence=probabilities.mean().item(),
        selected_positions=selected,
    )


@torch.inference_mode()
def score_position(
    model,
    prompt_hidden,
    hidden,
    attention,
    lexical_token,
    image_start,
    image_end,
    params,
    *,
    details=None,
    prompt_token_ids=None,
):
    gi, gt = params["glsim_image_layer"], params["glsim_text_layer"]
    ii, it, iq = params["ils_image_layer"], params["ils_text_layer"], params["ils_instruction_layer"]
    gl_probs = _lm_head_raw(model, prompt_hidden[gi], params["scale"], image_start, image_end)
    ils_probs = (
        gl_probs
        if ii == gi
        else _lm_head_raw(model, prompt_hidden[ii], params["scale"], image_start, image_end)
    )
    question_probs = _lm_head_probs(model, prompt_hidden[iq, 0, image_end + 1 :], params["scale"])
    # Supply exactly the selected state; the helper's first-occurrence lookup
    # must not accidentally choose another occurrence or wrap to the last state.
    state = _build_word_state(
        token=lexical_token,
        softmax_probs_question=question_probs,
        glsim_softmax_probs_raw=gl_probs,
        ils_softmax_probs_raw=ils_probs,
        output_ids_rs=torch.tensor([lexical_token], device=hidden.device),
        answer_hidden_states=hidden.unsqueeze(0),
        glsim_image_embeddings=prompt_hidden[gi, 0, image_start : image_end + 1].unsqueeze(0),
        ils_image_embeddings=prompt_hidden[ii, 0, image_start : image_end + 1].unsqueeze(0),
        glsim_question_final_embeddings=prompt_hidden[gt, 0, -1].unsqueeze(0),
        ils_question_embeddings=prompt_hidden[iq, 0, image_end + 1 :].unsqueeze(0),
        glsim_image_layer=gi,
        glsim_text_layer=gt,
        ils_image_layer=ii,
        ils_text_layer=it,
        answer_attention=[attention],
        image_start=image_start,
        image_end=image_end,
        layer_list=params["layer_list"],
        k=params["k"],
        context_num=params["context_num"],
    )
    scores = dict(
        Global=score_global(state).item(),
        LSS=score_top_k(state).item(),
        CLS=calibrated_local_score(state).item(),
        CCS=context_consistency_score(state, params["bias"]).item(),
        MeanProb=score_mean_prob(state).item(),
        SVAR=score_svar(state).item(),
    )
    # Released code's weights, shared by both prompt conditions.
    scores["GLSIM"] = 0.5 * scores["Global"] + 0.5 * scores["LSS"]
    scores["InsLen"] = 0.6 * scores["CLS"] + 0.4 * scores["CCS"]
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError(f"Non-finite scores: {scores}")
    if details is not None:
        if prompt_token_ids is None:
            raise ValueError("Prompt token IDs are required to save instruction traces")
        distance = state.weighed_diff.mean().cpu()
        details["components"] = dict(
            S_cafe=state.w.item(),
            LocalVisualSimilarity=state.ils_top_k_cos_matrix.item(),
            InstructionConfidence=state.mean_context_prob.item(),
            ContextConsistency=(params["bias"] - distance).item(),
            ContextDistance=distance.item(),
        )
        details["instruction_trace"] = inspect_instruction(
            model, prompt_hidden, prompt_token_ids, lexical_token, image_end, params, question_probs
        )
    return scores


def selected_state(hidden_states, attentions):
    return (
        torch.stack([layer[0, -1] for layer in hidden_states]),
        torch.cat([layer[:, :, -1:, :] for layer in attentions]),
    )


@torch.inference_mode()
def generate_record(model, pair, condition, config, vocabulary, pattern):
    # Stable across resume/order; both conditions reset to the same pair seed.
    seed = (config["seed"] + int(hashlib.sha256(pair["pair_id"].encode()).hexdigest()[:8], 16)) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    question = pair["questions"][condition]
    inputs = model._build_inputs(str(ROOT / pair["image"]), question)
    image_start, image_end = model._image_token_span(inputs["input_ids"][0])
    output = model.model.generate(
        **inputs,
        do_sample=True,
        temperature=config["temperature"],
        max_new_tokens=config["max_tokens"],
        return_dict_in_generate=True,
        output_hidden_states=True,
        output_attentions=True,
    )
    ids = output.sequences[0, inputs["input_ids"].shape[1] :].tolist()
    tokenizer = model.processor.tokenizer
    answer = tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    status, span, count = find_mention(answer, pair["object"], vocabulary, pattern)
    record = dict(
        pair_id=pair["pair_id"],
        dataset=pair["dataset"],
        image=pair["image"],
        object=pair["object"],
        target=pair["target"],
        label=pair["label"],
        source=pair["source"],
        condition=condition,
        question=question,
        generation_seed=seed,
        answer=answer,
        generated_token_ids=ids,
        prompt_token_ids=inputs["input_ids"][0].tolist(),
        status=status,
        span=span,
        mention_count=count,
        token_index=None,
        lexical_token_id=None,
        scores=None,
        hit_token_limit=len(ids) >= config["max_tokens"],
    )
    if span is not None:
        index = token_at_span(tokenizer, ids, answer, span)
        # Generation step j predicts response token j, including j=0 at prompt end.
        hidden, attention = selected_state(output.hidden_states[index], output.attentions[index])
        details = {} if config.get("save_instruction_trace", False) else None
        record.update(
            token_index=index,
            lexical_token_id=ids[index],
            scores=score_position(
                model,
                torch.stack(output.hidden_states[0]),
                hidden,
                attention,
                ids[index],
                image_start,
                image_end,
                config["detector_params"],
                details=details,
                prompt_token_ids=record["prompt_token_ids"],
            ),
        )
        if details is not None:
            record.update(details)
    return record


@torch.inference_mode()
def rescore_record(model, record, span, action, config):
    tokenizer = model.processor.tokenizer
    index = token_at_span(tokenizer, record["generated_token_ids"], record["answer"], span)
    inputs = model._build_inputs(str(ROOT / record["image"]), record["question"])
    if inputs["input_ids"][0].tolist() != record["prompt_token_ids"]:
        raise ValueError("Prompt tokenization changed; cannot replay this saved answer")
    image_start, image_end = model._image_token_span(inputs["input_ids"][0])
    lexical_token = record["generated_token_ids"][index]
    if action == "proxy":
        # The reviewed pronoun supplies the position, the question object the
        # probability token. This is our explicitly documented proxy extension.
        prompt_ids = record["prompt_token_ids"]
        prompt_text = tokenizer.decode(
            prompt_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        match = re.search(r"(?<!\w)" + re.escape(record["target"]) + r"(?!\w)", prompt_text, re.I)
        if match is None:
            raise ValueError("Cannot locate question object for proxy probabilities")
        lexical_token = prompt_ids[token_at_span(tokenizer, prompt_ids, prompt_text, match.span())]
    # Replay the actual generated prefix, never generate a replacement answer.
    step = model.model(
        **inputs, use_cache=True, output_hidden_states=True, output_attentions=True, return_dict=True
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
            output_attentions=True,
            return_dict=True,
        )
        cache = step.past_key_values
    hidden, attention = selected_state(step.hidden_states, step.attentions)
    details = {} if config.get("save_instruction_trace", False) else None
    record.update(
        status="manual_" + action,
        span=list(span),
        token_index=index,
        lexical_token_id=lexical_token,
        scores=score_position(
            model,
            prompt_hidden,
            hidden,
            attention,
            lexical_token,
            image_start,
            image_end,
            config["detector_params"],
            details=details,
            prompt_token_ids=record["prompt_token_ids"],
        ),
    )
    if details is not None:
        record.update(details)


def summarize(records, expected_pairs, conditions=CONDITIONS):
    values = list(records)
    sets = [
        {r["pair_id"] for r in values if r["condition"] == condition and r["scores"] is not None}
        for condition in conditions
    ]
    common = set.intersection(*sets)
    result = {"expected_pairs": expected_pairs, "paired_scored": len(common), "conditions": {}}
    for condition in conditions:
        rows = [r for r in values if r["condition"] == condition]
        scored = [r for r in rows if r["pair_id"] in common]
        labels = [r["label"] for r in scored]
        metrics = {}
        for method in METHODS:
            scores = [r["scores"][method] for r in scored]
            metrics[method] = (
                {
                    "AUROC": float(roc_auc_score(labels, scores)),
                    "AUPR": float(average_precision_score(labels, scores)),
                }
                if len(set(labels)) == 2
                else {"AUROC": None, "AUPR": None}
            )
        coverage = {}
        for label in (0, 1):
            group = [r for r in rows if r["label"] == label]
            n = sum(r["scores"] is not None for r in group)
            coverage[str(label)] = dict(
                generated=len(group),
                scored=n,
                rate=n / len(group) if group else None,
                statuses=dict(Counter(r["status"] for r in group)),
            )
        result["conditions"][condition] = dict(
            generated=len(rows),
            coverage_by_label=coverage,
            token_limit_hits=sum(r["hit_token_limit"] for r in rows),
            metrics=metrics,
        )
    drops = {}
    for condition in conditions[1:]:
        drops[condition] = {}
        for method in METHODS:
            drops[condition][method] = {}
            for metric in ("AUROC", "AUPR"):
                a = result["conditions"][conditions[0]]["metrics"][method][metric]
                b = result["conditions"][condition]["metrics"][method][metric]
                drops[condition][method][metric] = a - b if a is not None and b is not None else None
    # Preserve the original two-condition summary format.
    result["drop"] = drops[conditions[1]] if len(conditions) == 2 else drops
    return result


def save_summary(run, pairs, records, conditions=CONDITIONS):
    comparison = conditions[1] if len(conditions) == 2 else "each named condition"
    summary = {
        "units": f"0 to 1; drop = {conditions[0]} minus {comparison}",
        "overall": summarize(records.values(), len(pairs), conditions),
    }
    if pairs[0]["dataset"] == "pope":
        categories = {}
        for category in ("random", "popular", "adversarial"):
            ids = {p["pair_id"] for p in pairs if any(s["category"] == category for s in p["source"])}
            categories[category] = summarize(
                [r for r in records.values() if r["pair_id"] in ids], len(ids), conditions
            )
        summary["categories"] = categories
        summary["category_mean"] = {}
        for condition in conditions:
            summary["category_mean"][condition] = {}
            for method in METHODS:
                summary["category_mean"][condition][method] = {}
                for metric in ("AUROC", "AUPR"):
                    numbers = [
                        s["conditions"][condition]["metrics"][method][metric]
                        for s in categories.values()
                    ]
                    summary["category_mean"][condition][method][metric] = (
                        float(np.mean(numbers)) if all(n is not None for n in numbers) else None
                    )
        mean_drops = {}
        for condition in conditions[1:]:
            mean_drops[condition] = {}
            for method in METHODS:
                mean_drops[condition][method] = {}
                for metric in ("AUROC", "AUPR"):
                    numbers = [
                        (s["drop"] if len(conditions) == 2 else s["drop"][condition])[method][metric]
                        for s in categories.values()
                    ]
                    mean_drops[condition][method][metric] = (
                        float(np.mean(numbers)) if all(n is not None for n in numbers) else None
                    )
        summary["category_mean"]["drop"] = (
            mean_drops[conditions[1]] if len(conditions) == 2 else mean_drops
        )
    write_json(run / "summary.json", summary)
    print(json.dumps(summary.get("category_mean", summary["overall"]["drop"]), indent=2))


def write_review(run, records):
    # No presence labels or detector scores in the human review sheet.
    path = run / "review.csv"
    fields = [
        "pair_id",
        "image",
        "condition",
        "question",
        "answer",
        "target",
        "status",
        "action",
        "span_start",
        "span_end",
        "review_note",
    ]
    existing = []
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            existing = list(csv.DictReader(stream))
    for row in existing:
        record = records[(row["pair_id"], row["condition"])]
        row.update(image=record["image"], status=record["status"])
    known = {(row["pair_id"], row["condition"]) for row in existing}
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(existing)
        for record in records.values():
            if record["scores"] is None and (record["pair_id"], record["condition"]) not in known:
                writer.writerow({key: record.get(key, "") for key in fields})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("pope", "objects365"))
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--model-path")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--save-instruction-trace",
        action="store_true",
        default=None,
        help="Save InsLen components, selected instruction positions, and their top-10 distributions",
    )
    parser.add_argument("--offset", type=int, help="Skip N image-object pairs; default 0")
    parser.add_argument("--limit", type=int, help="Take N pairs after offset; 0 means all remaining")
    parser.add_argument(
        "--only-pair-ids",
        nargs="+",
        help="Run only these pairs this time; omit on resume to process the remaining pairs",
    )
    parser.add_argument("--run-dir", type=Path, help="Existing run to resume, or a new output directory")
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument(
        "--merge-from", nargs="+", type=Path, help="Completed part directories to combine"
    )
    args = parser.parse_args()
    only_pair_ids = set(args.only_pair_ids) if args.only_pair_ids else None
    if only_pair_ids is not None:
        if len(only_pair_ids) != len(args.only_pair_ids):
            parser.error("--only-pair-ids contains duplicate IDs")
        if args.review_csv or args.summarize_only or args.merge_from:
            parser.error("--only-pair-ids cannot be combined with review, summary, or merge")
    run = args.run_dir or ROOT / "results/extension" / datetime.now(timezone.utc).strftime(
        "llava_%Y%m%d_%H%M%S_UTC"
    )
    old = json.loads((run / "config.json").read_text()) if (run / "config.json").exists() else None
    if (args.review_csv or args.summarize_only) and old is None:
        parser.error("--review-csv/--summarize-only requires --run-dir pointing to an existing run")
    if args.merge_from and (
        args.review_csv or args.summarize_only or (run / "responses.jsonl").exists()
    ):
        parser.error(
            "Merge requires a destination without responses and cannot be combined with review/summary"
        )
    defaults = dict(
        dataset="pope",
        data_dir=str(ROOT / "data/extension"),
        model_path=str(ROOT / "models" / MODEL),
        temperature=0.1,
        max_tokens=512,
        seed=0,
        offset=0,
        limit=0,
        save_instruction_trace=False,
    )
    config = {}
    for key, default in defaults.items():
        supplied = getattr(args, key)
        if isinstance(supplied, Path):
            supplied = str(supplied.resolve())
        if old and supplied is not None and supplied != old.get(key, default):
            parser.error(f"{key} differs from the saved run; use a new run directory")
        config[key] = supplied if supplied is not None else (old.get(key, default) if old else default)
    if (
        config["temperature"] <= 0
        or config["max_tokens"] < 1
        or config["limit"] < 0
        or config["offset"] < 0
    ):
        parser.error("temperature/max-tokens must be positive and offset/limit nonnegative")
    if args.merge_from and (config["offset"] or config["limit"]):
        parser.error("Merge uses the full dataset; offset and limit must both be 0")
    data_dir = Path(config["data_dir"])
    metadata = json.loads((data_dir / "metadata.json").read_text())
    if metadata["schema_version"] != 1:
        raise ValueError("Unsupported extension dataset schema")
    conditions = metadata.get("conditions", list(CONDITIONS))
    if (
        not isinstance(conditions, list)
        or len(conditions) < 1
        or any(not isinstance(c, str) or not c for c in conditions)
        or len(set(conditions)) != len(conditions)
    ):
        raise ValueError("Metadata must specify at least one distinct prompt condition")
    dataset = metadata["datasets"][config["dataset"]]
    path = data_dir / dataset["file"]
    if digest(path) != dataset["sha256"]:
        raise ValueError("Dataset changed without updating metadata; rebuild with modify_dataset.py")
    dataset_metadata_hash = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
    config.update(
        model=MODEL,
        conditions=conditions,
        data_sha256=digest(path),
        dataset_metadata_sha256=dataset_metadata_hash,
        detector_params=param_dict[MODEL],
        inslen_weights=[0.6, 0.4],
        glsim_weights=[0.5, 0.5],
    )
    if old and any(
        old.get(key, list(CONDITIONS) if key == "conditions" else defaults.get(key)) != value
        for key, value in config.items()
    ):
        raise ValueError("Dataset or detector settings changed; use a new run directory")
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    pairs = pairs[config["offset"] :]
    if config["limit"]:
        pairs = pairs[: config["limit"]]
    if not pairs or len({p["pair_id"] for p in pairs}) != len(pairs):
        raise ValueError("Empty dataset or duplicate pair IDs")
    if only_pair_ids is not None:
        unknown = only_pair_ids - {p["pair_id"] for p in pairs}
        if unknown:
            parser.error(f"Unknown pair IDs in this dataset selection: {', '.join(sorted(unknown))}")
    if any(
        set(p["questions"]) != set(conditions)
        or any(
            not isinstance(p["questions"][c], str) or not p["questions"][c].strip() for c in conditions
        )
        for p in pairs
    ):
        raise ValueError("Each pair must provide a nonempty question for every metadata condition")
    vocabulary = dataset["vocabulary"]
    alternatives = [
        r"\s+".join(re.escape(word) for word in phrase.split())
        for phrase in sorted(vocabulary, key=lambda s: (-len(s), s))
    ]
    pattern = re.compile(r"(?<!\w)(?:" + "|".join(alternatives) + r")(?!\w)", re.I)
    run.mkdir(parents=True, exist_ok=True)
    if old is None:
        config["script_sha256"] = digest(Path(__file__))
        config["created_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run / "config.json", config)
    else:
        config["script_sha256"] = old["script_sha256"]
    records = read_results(run / "responses.jsonl")
    if args.merge_from:
        records = merge_results(args.merge_from, pairs, config)
    by_id = {p["pair_id"]: p for p in pairs}
    for record in records.values():
        pair = by_id.get(record["pair_id"])
        if pair is None or record["condition"] not in conditions:
            raise ValueError("Saved result does not belong to this dataset selection")
        if (
            any(record[key] != pair[key] for key in ("dataset", "image", "target", "label", "object"))
            or record["question"] != pair["questions"][record["condition"]]
        ):
            raise ValueError("Saved presence label/object/question disagrees with the dataset")
        if config["save_instruction_trace"] and record["scores"] is not None:
            if "instruction_trace" not in record or "components" not in record:
                raise ValueError("A scored response is missing the requested instruction trace")
    model = None
    if args.merge_from:
        temporary = run / "responses.jsonl.tmp"
        temporary.write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records.values())
        )
        temporary.replace(run / "responses.jsonl")
        config["merge_sources"] = [str(source.resolve()) for source in args.merge_from]
        write_json(run / "config.json", config)
    elif args.review_csv:
        with args.review_csv.open(encoding="utf-8-sig", newline="") as stream:
            for edit in csv.DictReader(stream):
                action = edit["action"].strip()
                if not action:
                    continue
                if action not in ("explicit", "proxy", "no_span"):
                    raise ValueError(f"Unknown review action: {action}")
                record = records[(edit["pair_id"], edit["condition"])]
                original_status = record.get("review", {}).get("original_status", record["status"])
                if edit["answer"] != record["answer"] or edit["question"] != record["question"]:
                    raise ValueError("Review must preserve the original question and answer")
                if action == "no_span":
                    record.update(
                        status="manual_no_span",
                        span=None,
                        token_index=None,
                        lexical_token_id=None,
                        scores=None,
                    )
                    record.pop("components", None)
                    record.pop("instruction_trace", None)
                else:
                    if model is None:
                        model = PresenceLLaVA(
                            SimpleNamespace(lvlm=MODEL, model_path=config["model_path"])
                        )
                    rescore_record(
                        model, record, (int(edit["span_start"]), int(edit["span_end"])), action, config
                    )
                record["review"] = dict(
                    action=action,
                    original_status=original_status,
                    note=edit.get("review_note", "").strip(),
                    script_sha256=digest(Path(__file__)),
                )
        temporary = run / "responses.jsonl.tmp"
        temporary.write_text(
            "".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in records.values())
        )
        temporary.replace(run / "responses.jsonl")
    elif not args.summarize_only:
        pending = [
            (p, c)
            for p in pairs
            for c in conditions
            if (only_pair_ids is None or p["pair_id"] in only_pair_ids)
            and (p["pair_id"], c) not in records
        ]
        if pending:
            model = PresenceLLaVA(SimpleNamespace(lvlm=MODEL, model_path=config["model_path"]))
            with (run / "responses.jsonl").open("a") as stream:
                for pair, condition in tqdm(pending, desc="Generate and score"):
                    record = generate_record(model, pair, condition, config, vocabulary, pattern)
                    stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                    stream.flush()
                    records[(pair["pair_id"], condition)] = record
    save_summary(run, pairs, records, conditions)
    write_review(run, records)
    print(f"Results: {run}")


if __name__ == "__main__":
    main()
