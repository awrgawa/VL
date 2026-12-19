"""Evaluate the first Yes or No token in a POPE answer."""

# Author confirms Yes/No scoring; token selection and state rules below are our choices.
# https://github.com/Fraserlairh/Instruction-Lens-Score/issues/1#issuecomment-4761794024

import json
import random
import re
import sys
from argparse import ArgumentParser
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "external" / "InsLen"))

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
from util.measuring import get_measures
from evaluate_qwen import QWEN_KEY, QwenVL3, register_qwen

register_qwen()

CATEGORIES = ("random", "popular", "adversarial")
DETECTORS = ("Global", "LSS", "CLS", "CCS", "MeanProb", "SVAR", "GLSIM", "InsLen")


def parse_answer(answer):
    # InsLen Appendix C: Yes present -> yes; otherwise no.
    # Match a whole word, ignoring case and surrounding punctuation.
    return "yes" if re.search(r"\byes\b", answer, re.IGNORECASE) else "no"


def find_answer_token(tokenizer, output_ids, answer, prediction):
    # Local choice: first Yes/No matching the parsed answer in the response;
    # use its first subtoken. Ground truth is not used for selection.
    match = re.search(rf"\b{prediction}\b", answer, re.IGNORECASE)
    if match is None:
        return None
    for index in range(len(output_ids)):
        prefix = tokenizer.decode(output_ids[: index + 1], skip_special_tokens=True)
        # Incomplete UTF-8 tokens can temporarily inflate the decoded length.
        if prefix.startswith(answer[: match.start() + 1]):
            return index
    return None


class POPELLaVA(LLaVA):
    def build_model(self, args):
        model_path = args.model_path or f"llava-hf/{self.version}"
        self.model = (
            LlavaForConditionalGeneration.from_pretrained(
                model_path,
                torch_dtype=torch.float16,
                low_cpu_mem_usage=True,
                output_attentions=True,
                output_hidden_states=True,
                attn_implementation="eager",
                trust_remote_code=True,
            )
            .to(0)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.image_token_id = self.processor.tokenizer.convert_tokens_to_ids("<image>")


POPE_MODELS = {
    "llava-1.5-7b-hf": POPELLaVA,
    "llava-1.5-13b-hf": POPELLaVA,
    QWEN_KEY: QwenVL3,
}


@torch.no_grad()
def evaluate_question(model, image, question, args):
    inputs = model._build_inputs(image, f"Q: {question}\nA:")
    image_start, image_end = model._image_token_span(inputs["input_ids"][0])
    # Use the released LLaVA decoding settings; Qwen falls back to the paper.
    generation_kwargs = (
        {"do_sample": False, "num_beams": 1}
        if args.lvlm == QWEN_KEY
        else {"do_sample": True, "temperature": args.inference_temp}
    )
    output = model.model.generate(
        **inputs,
        max_new_tokens=args.max_tokens,
        **generation_kwargs,
        return_dict_in_generate=True,
        output_hidden_states=True,
        output_attentions=True,
    )
    output_ids = output.sequences[0, inputs["input_ids"].shape[1] :]
    tokenizer = model.processor.tokenizer
    answer = tokenizer.decode(output_ids, skip_special_tokens=True)
    prediction = parse_answer(answer)
    index = find_answer_token(tokenizer, output_ids, answer, prediction)
    result = {
        "answer": answer,
        "prediction": prediction,
        "answer_token": None,
        "scores": None,
        "skip_reason": "no_explicit_matching_yes_no" if index is None else None,
    }
    if index is not None:
        token = output_ids[index].item()
        # Local choice: use the predicting state/attention, following the score code.
        # For the first generated token, this is the last prompt position.
        hidden = torch.stack([layer[0, -1] for layer in output.hidden_states[index]])
        attention = torch.cat([layer[:, :, -1:, :] for layer in output.attentions[index]])
        result["answer_token"] = {
            "index": index,
            "id": token,
            "text": tokenizer.decode([token], skip_special_tokens=True),
        }
        result["scores"] = score_answer_token(
            model,
            torch.stack(output.hidden_states[0]),
            hidden,
            attention,
            token,
            image_start,
            image_end,
            param_dict[args.lvlm],
            args.w,
        )
    return result


@torch.no_grad()
def score_answer_token(
    model, prompt_hidden, hidden, attention, token, image_start, image_end, params, global_weight
):
    gl_image = params["glsim_image_layer"]
    gl_text = params["glsim_text_layer"]
    ils_image = params["ils_image_layer"]
    ils_text = params["ils_text_layer"]
    ils_instruction = params["ils_instruction_layer"]
    gl_probs = _lm_head_raw(
        model,
        prompt_hidden[gl_image],
        params["scale"],
        image_start,
        image_end,
    )
    ils_probs = (
        gl_probs
        if ils_image == gl_image
        else _lm_head_raw(
            model,
            prompt_hidden[ils_image],
            params["scale"],
            image_start,
            image_end,
        )
    )
    question_probs = _lm_head_probs(
        model,
        prompt_hidden[ils_instruction, 0, image_end + 1 :],
        params["scale"],
    )
    # A one-token window supplies the selected predictive state to the existing helper.
    state = _build_word_state(
        token=token,
        softmax_probs_question=question_probs,
        glsim_softmax_probs_raw=gl_probs,
        ils_softmax_probs_raw=ils_probs,
        output_ids_rs=torch.tensor([token], device=hidden.device),
        answer_hidden_states=hidden.unsqueeze(0),
        glsim_image_embeddings=prompt_hidden[gl_image, 0, image_start : image_end + 1].unsqueeze(0),
        ils_image_embeddings=prompt_hidden[ils_image, 0, image_start : image_end + 1].unsqueeze(0),
        glsim_question_final_embeddings=prompt_hidden[gl_text, 0, -1].unsqueeze(0),
        ils_question_embeddings=prompt_hidden[ils_instruction, 0, image_end + 1 :].unsqueeze(0),
        glsim_image_layer=gl_image,
        glsim_text_layer=gl_text,
        ils_image_layer=ils_image,
        ils_text_layer=ils_text,
        answer_attention=[attention],
        image_start=image_start,
        image_end=image_end,
        layer_list=params["layer_list"],
        k=params["k"],
        context_num=params["context_num"],
    )
    scores = {
        "Global": score_global(state).item(),
        "LSS": score_top_k(state).item(),
        "CLS": calibrated_local_score(state).item(),
        "CCS": context_consistency_score(state, params["bias"]).item(),
        "MeanProb": score_mean_prob(state).item(),
        "SVAR": score_svar(state).item(),
    }
    scores["GLSIM"] = global_weight * scores["Global"] + (1 - global_weight) * scores["LSS"]
    scores["InsLen"] = 0.6 * scores["CLS"] + 0.4 * scores["CCS"]
    if not all(np.isfinite(value) for value in scores.values()):
        raise ValueError(f"Non-finite detector score: {scores}")
    return scores


def load_questions(data_root, category, num_data):
    with open(data_root / f"coco_pope_{category}.json", encoding="utf-8") as f:
        questions = [json.loads(line) for line in f if line.strip()]
    if num_data:
        questions = questions[:num_data]
    if not questions:
        raise ValueError(f"No questions in {category}")
    seen = set()
    for question in questions:
        if question["label"] not in ("yes", "no") or question["question_id"] in seen:
            raise ValueError(f"Invalid label or duplicate question_id: {question}")
        seen.add(question["question_id"])
        image = data_root / "images" / question["image"]
        if not image.is_file():
            raise FileNotFoundError(image)
    return questions


def summarize(records):
    # Local choice: missing Yes/No tokens count in accuracy, but not detection metrics.
    # Correct answers (including correct No) are positive; report scored coverage.
    scored = [record for record in records if record["scores"] is not None]
    correct = [record for record in scored if record["correct"]]
    incorrect = [record for record in scored if not record["correct"]]
    metrics = {}
    for detector in DETECTORS:
        # Leave metrics undefined when correct or incorrect scored answers are absent.
        values = (
            get_measures(
                [record["scores"][detector] for record in correct],
                [record["scores"][detector] for record in incorrect],
            )
            if correct and incorrect
            else (None, None, None)
        )
        metrics[detector] = dict(zip(("AUROC", "AUPR", "FPR95"), values))
    return {
        "questions": len(records),
        "scored": len(scored),
        "scored_correct": len(correct),
        "scored_incorrect": len(incorrect),
        "coverage": len(scored) / len(records),
        "accuracy": sum(record["correct"] for record in records) / len(records),
        "metrics": metrics,
    }


def category_mean(summaries):
    if set(summaries) != set(CATEGORIES):
        return None
    result = {}
    for detector in DETECTORS:
        result[detector] = {}
        for metric in ("AUROC", "AUPR", "FPR95"):
            values = [summaries[category]["metrics"][detector][metric] for category in CATEGORIES]
            result[detector][metric] = (
                float(np.mean(values)) if all(value is not None for value in values) else None
            )
    return result


def parse_args():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--lvlm", default="llava-1.5-7b-hf", choices=tuple(POPE_MODELS))
    parser.add_argument(
        "--model_path", help="Local checkpoint or Hugging Face model ID; defaults to the selected model"
    )
    parser.add_argument("--data_root", type=Path, default=PROJECT_ROOT / "data" / "pope")
    parser.add_argument("--category", choices=("all", *CATEGORIES), default="all")
    parser.add_argument(
        "--num_data", type=int, default=0, help="First N questions per category; 0 uses all"
    )
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--inference_temp", type=float, default=0.1, help="LLaVA sampling temperature")
    parser.add_argument("--w", type=float, default=0.5, help="GLSIM global weight")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=PROJECT_ROOT / "results",
        help="Root directory for evaluation results",
    )
    args = parser.parse_args()
    if args.num_data < 0 or args.max_tokens < 1 or not 0 <= args.w <= 1:
        parser.error("Require num_data >= 0, max_tokens >= 1, and 0 <= w <= 1")
    return args


def main():
    args = parse_args()
    categories = CATEGORIES if args.category == "all" else (args.category,)
    questions = {name: load_questions(args.data_root, name, args.num_data) for name in categories}
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model = POPE_MODELS[args.lvlm](args)

    run_dir = args.output_dir / args.lvlm / "POPE" / f"seed{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "args": {
            key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
        },
        "detector_config": param_dict[args.lvlm],
        "prompt": "Q: {question}\nA:",
        "positive_label": "correct answer (including correct No)",
        "answer_rule": "case-insensitive whole-word Yes -> yes; otherwise no",
        "token_rule": "first explicit Yes/No matching the parsed answer; first subtoken",
        "state_rule": "hidden state and attention predicting the selected token",
        "categories": {},
        "category_mean": None,
    }
    print(f"Results: {run_dir}", flush=True)
    for category in categories:
        records = []
        with open(run_dir / f"{category}.jsonl", "w", encoding="utf-8") as f:
            for question in tqdm(questions[category], desc=category):
                result = evaluate_question(
                    model,
                    str(args.data_root / "images" / question["image"]),
                    question["text"],
                    args,
                )
                record = {
                    **question,
                    **result,
                    "category": category,
                    "correct": result["prediction"] == question["label"],
                }
                f.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                f.flush()
                records.append(record)
        report["categories"][category] = summarize(records)
        report["category_mean"] = category_mean(report["categories"])
        with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2, allow_nan=False)
        print(json.dumps({category: report["categories"][category]}, indent=2), flush=True)
    print("Category mean:", json.dumps(report["category_mean"], indent=2))


if __name__ == "__main__":
    main()
